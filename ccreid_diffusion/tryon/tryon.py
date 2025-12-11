import copy
import torch
import torch.nn as nn

from einops import rearrange

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.models.diffusion.ddpm import LatentDiffusion
from ldm.modules.diffusionmodules.openaimodel import UNetModel, TimestepEmbedSequential, ResBlock, AttentionBlock, Downsample, Upsample
from ldm.modules.diffusionmodules.util import timestep_embedding
from ldm.util import instantiate_from_config, default
from torch.optim.lr_scheduler import LambdaLR
from tryon.encoders import AttentionPool1d

from ldm.modules.diffusionmodules.util import (
    checkpoint,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)
from ldm.modules.attention import SpatialTransformer
from ldm.util import exists


class TryonCrossUnetModel(UNetModel):
    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=-1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        use_spatial_transformer=False,    # custom transformer support
        transformer_depth=1,              # custom transformer support
        context_dim=None,                 # custom transformer support
        n_embed=None,                     # custom support for prediction of discrete ids into codebook of first stage vq model
        legacy=True,
        disable_self_attentions=None,
        num_attention_blocks=None,
        disable_middle_self_attn=False,
        use_linear_in_transformer=False,
    ):
        super(UNetModel, self).__init__()
        # if use_spatial_transformer:
        #     assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        # if context_dim is not None:
        #     assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
        #     from omegaconf.listconfig import ListConfig
        #     if type(context_dim) == ListConfig:
        #         context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        if num_heads == -1:
            assert num_head_channels != -1, 'Either num_heads or num_head_channels has to be set'

        if num_head_channels == -1:
            assert num_heads != -1, 'Either num_heads or num_head_channels has to be set'

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        if isinstance(num_res_blocks, int):
            self.num_res_blocks = len(channel_mult) * [num_res_blocks]
        else:
            if len(num_res_blocks) != len(channel_mult):
                raise ValueError("provide num_res_blocks either as an int (globally constant) or "
                                 "as a list/tuple (per-level) with the same length as channel_mult")
            self.num_res_blocks = num_res_blocks
        if disable_self_attentions is not None:
            # should be a list of booleans, indicating whether to disable self-attention in TransformerBlocks or not
            assert len(disable_self_attentions) == len(channel_mult)
        if num_attention_blocks is not None:
            assert len(num_attention_blocks) == len(self.num_res_blocks)
            assert all(map(lambda i: self.num_res_blocks[i] >= num_attention_blocks[i], range(len(num_attention_blocks))))
            print(f"Constructor of UNetModel received num_attention_blocks={num_attention_blocks}. "
                  f"This option has LESS priority than attention_resolutions {attention_resolutions}, "
                  f"i.e., in cases where num_attention_blocks[i] > 0 but 2**i not in attention_resolutions, "
                  f"attention will still not be set.")

        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )
        self.pose_embed_src = nn.Sequential(
            linear(2, time_embed_dim),
            nn.SiLU(),
            # linear(time_embed_dim, time_embed_dim) if diffusion_warp else zero_module(linear(time_embed_dim, time_embed_dim)),
            AttentionPool1d(18, time_embed_dim, num_heads, time_embed_dim)
        )
        self.pose_embed_tgt = nn.Sequential(
            linear(2, time_embed_dim),
            nn.SiLU(),
            # linear(time_embed_dim, time_embed_dim) if diffusion_warp else zero_module(linear(time_embed_dim, time_embed_dim)),
            AttentionPool1d(18, time_embed_dim, num_heads, time_embed_dim)
        )


        if self.num_classes is not None:
            if isinstance(self.num_classes, int):
                self.label_emb = nn.Embedding(num_classes, time_embed_dim)
            elif self.num_classes == "continuous":
                print("setting up linear c_adm embedding layer")
                self.label_emb = nn.Linear(1, time_embed_dim)
            else:
                raise ValueError()

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self.input_levels = [0]
        self.input_context_dim = [320, 640, 640, 640, 1280]
        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for nr in range(self.num_res_blocks[level]):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        #num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    if exists(disable_self_attentions):
                        disabled_sa = disable_self_attentions[level]
                    else:
                        disabled_sa = False

                    if not exists(num_attention_blocks) or nr < num_attention_blocks[level]:
                        layers.append(
                            AttentionBlock(
                                ch,
                                use_checkpoint=use_checkpoint,
                                num_heads=num_heads,
                                num_head_channels=dim_head,
                                use_new_attention_order=use_new_attention_order,
                            ) if (not use_spatial_transformer or (use_spatial_transformer and not level)) else SpatialTransformer(
                                ch, num_heads, dim_head, depth=transformer_depth, context_dim=ch, #self.input_context_dim[len(self.input_blocks)-4],
                                disable_self_attn=disabled_sa, use_linear=use_linear_in_transformer,
                                use_checkpoint=use_checkpoint
                            )
                        )

                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self.input_levels.append(level)
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                self.input_levels.append(level)
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        if num_head_channels == -1:
            dim_head = ch // num_heads
        else:
            num_heads = ch // num_head_channels
            dim_head = num_head_channels
        if legacy:
            #num_heads = 1
            dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
        # print('middle', ch, num_heads, dim_head, transformer_depth)
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else SpatialTransformer(  # always uses a self-attn
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=ch, #context_dim,
                            disable_self_attn=disable_middle_self_attn, use_linear=use_linear_in_transformer,
                            use_checkpoint=use_checkpoint
                        ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        self.output_levels = []
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(self.num_res_blocks[level] + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=model_channels * mult,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        #num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    if exists(disable_self_attentions):
                        disabled_sa = disable_self_attentions[level]
                    else:
                        disabled_sa = False

                    if not exists(num_attention_blocks) or i < num_attention_blocks[level]:
                        layers.append(
                            AttentionBlock(
                                ch,
                                use_checkpoint=use_checkpoint,
                                num_heads=num_heads_upsample,
                                num_head_channels=dim_head,
                                use_new_attention_order=use_new_attention_order,
                            ) if (not use_spatial_transformer) or (use_spatial_transformer and not level) else SpatialTransformer(
                                ch, num_heads, dim_head, depth=transformer_depth, context_dim=ch, #self.output_context_dim[len(self.output_blocks)],
                                disable_self_attn=disabled_sa, use_linear=use_linear_in_transformer,
                                use_checkpoint=use_checkpoint
                            )
                        )

                        # print('output%d'%len(self.output_blocks), ch, num_heads, dim_head, transformer_depth)
                        # layers.append(
                        #     AttentionBlock(
                        #         ch,
                        #         use_checkpoint=use_checkpoint,
                        #         num_heads=num_heads_upsample,
                        #         num_head_channels=dim_head,
                        #         use_new_attention_order=use_new_attention_order,
                        #     ) if (not use_spatial_transformer) or (use_spatial_transformer and len(self.output_blocks) > 5) else SpatialTransformer(
                        #         ch, num_heads, dim_head, depth=transformer_depth, context_dim=self.output_context_dim[len(self.output_blocks)],
                        #         disable_self_attn=disabled_sa, use_linear=use_linear_in_transformer,
                        #         use_checkpoint=use_checkpoint
                        #     )
                        # )
                if level and i == self.num_res_blocks[level]:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self.output_levels.append(level)
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)),
        )
        if self.predict_codebook_ids:
            self.id_predictor = nn.Sequential(
            normalization(ch),
            conv_nd(dims, model_channels, n_embed, 1),
            #nn.LogSoftmax(dim=1)  # change to cross_entropy and produce non-normalized logits
        )

    def forward(self, x, timesteps=None, poses=None, control=None, **kwargs):
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        t_emb = self.time_embed(t_emb)

        pose_src, pose_tgt = poses
        pose_emb_src = self.pose_embed_src(pose_src)
        pose_emb_tgt = self.pose_embed_tgt(pose_tgt)
        emb = t_emb + pose_emb_src + pose_emb_tgt
        # emb = torch.cat([t_emb, pose_emb_src, pose_emb_tgt], dim=-1)


        h = x.type(self.dtype)
        for k, module in enumerate(self.input_blocks):
            # print('input%d'%k, module)
            if self.input_levels[k] > 0:
                cond = control.pop(0)
                # print('input_%d'%k, h.shape, cond.shape)
                h = module(h, emb, cond)
            else:
                # print('input_%d'%k, h.shape)
                h = module(h, emb)
            hs.append(h)
    
        cond = control.pop(0)
        h = self.middle_block(h, emb, cond)
        # print('middle', h.shape, cond.shape)
        # print(h.shape, control.shape)
        # h += control.pop()

        for k, module in enumerate(self.output_blocks):
            h = torch.cat([h, hs.pop()], dim=1)
            # h = module(h, emb, cond)
            # print('output%d'%i, module)
            if self.output_levels[k] > 0:
                cond = control.pop(0)
                # print('output_%d'%i, h.shape, cond.shape)
                h = module(h, emb, cond)
            else:
                # print('output_%d'%i, h.shape)
                h = module(h, emb)

        h = h.type(x.dtype)
        return self.out(h)


class LatentTryOnControlDiffusion(LatentDiffusion):
    def __init__(
        self,
        warp_stage_config,
        masked_image_key="masked_img",
        masked_pose_key="masked_pose",
        cloth_image_key='cloth_img',
        cloth_pose_key='cloth_pose',
        background_key=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.masked_image_key = masked_image_key
        self.masked_pose_key = masked_pose_key
        self.cloth_image_key = cloth_image_key
        self.cloth_pose_key = cloth_pose_key
        self.background_key = background_key

        self.warp_model = instantiate_from_config(warp_stage_config)
        # self.pose_model = copy.deepcopy(self.cond_stage_model)

    @torch.no_grad()
    def get_input_by_key(self, batch, k, bs=None):
        x = batch[k]
        # if len(x.shape) == 3:
        #     x = x[..., None]
        #     x = rearrange(x, 'b h w c -> b c h w')
        x = x.to(memory_format=torch.contiguous_format).float()
        if bs is not None:
            x = x[:bs]
        x = x.to(self.device)
        return x

    @torch.no_grad()
    def get_input(
            self, batch, k, cond_key=None, bs=None, return_first_stage_outputs=False):
        # note: restricted to non-trainable encoders currently
        x = self.get_input_by_key(batch, k, bs)
        encoder_posterior = self.encode_first_stage(x)
        z = self.get_first_stage_encoding(encoder_posterior).detach()

        masked_image = self.get_input_by_key(batch, self.masked_image_key, bs)
        masked_image_encoder_posterior = self.encode_first_stage(masked_image)
        masked_image_z = self.get_first_stage_encoding(masked_image_encoder_posterior).detach()

        cloth_image = self.get_input_by_key(batch, self.cloth_image_key, bs)
        cloth_image_encoder_posterior = self.encode_first_stage(cloth_image)
        cloth_image_z = self.get_first_stage_encoding(cloth_image_encoder_posterior).detach()

        if not self.background_key is None:
            bg_image = self.get_input_by_key(batch, self.background_key, bs)
            bg_encoder_posterior = self.encode_first_stage(bg_image)
            bg_image_z = self.get_first_stage_encoding(bg_encoder_posterior).detach()


        if 'masked_pose' in batch:
            masked_pose_points = self.get_input_by_key(batch, self.masked_pose_key, bs)
            masked_pose_points_encoder_posterior = self.encode_first_stage(masked_pose_points)
            masked_pose_points = self.get_first_stage_encoding(masked_pose_points_encoder_posterior).detach()

            cloth_pose_points = self.get_input_by_key(batch, self.cloth_pose_key, bs)
            cloth_pose_points_encoder_posterior = self.encode_first_stage(cloth_pose_points)
            cloth_pose_points = self.get_first_stage_encoding(cloth_pose_points_encoder_posterior).detach()
            all_conds = {
                "masked_image_z": masked_image_z,
                'masked_pose_points': masked_pose_points,
                'cloth_image_z': cloth_image_z,
                'cloth_pose_points': cloth_pose_points,
                'bg_image_z': bg_image_z if self.background_key else None,
            }

        elif 'masked_seg' in batch:
            masked_u_map = self.get_input_by_key(batch, "masked_u", bs)
            masked_v_map = self.get_input_by_key(batch, "masked_v", bs)
            masked_seg_map = self.get_input_by_key(batch, "masked_seg", bs)
            cloth_u_map = self.get_input_by_key(batch, "cloth_u", bs)
            cloth_v_map = self.get_input_by_key(batch, "cloth_v", bs)
            cloth_seg_map = self.get_input_by_key(batch, "cloth_seg", bs)
            all_conds = {
                "masked_image_z": masked_image_z,
                'cloth_image_z': cloth_image_z,
                'masked_pose_u': masked_u_map,
                'cloth_pose_u': cloth_u_map,
                'masked_pose_v': masked_v_map,
                'cloth_pose_v': cloth_v_map,
                'masked_pose_seg': masked_seg_map,
                'cloth_pose_seg': cloth_seg_map
            }


        if return_first_stage_outputs:
            xrec = self.decode_first_stage(z)
            srec = self.decode_first_stage(cloth_image_z)
            rec_obj = {
                'rec_person': xrec,
                "rec_sku": srec
            }
            return z, all_conds, x, rec_obj
        return z, all_conds

    def forward(self, x, c, *args, **kwargs):
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        return self.p_losses(x, c, t, *args, **kwargs)

    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model

        masked_image_z = cond['masked_image_z']
        cloth_image_z = cond['cloth_image_z']
        if self.cond_stage_key == "iuv_map":
            masked_u = cond['masked_pose_u']
            masked_v = cond['masked_pose_v']
            masked_seg = cond['masked_pose_seg']

            cloth_u = cond['cloth_pose_u']
            cloth_v = cond['cloth_pose_v']
            cloth_seg = cond['cloth_pose_seg']

            masked_pose_points = torch.cat([masked_u, masked_v, masked_seg], dim=1)
            cloth_pose_points = torch.cat([cloth_u, cloth_v, cloth_seg], dim=1)
        else:
            masked_pose_points = cond['masked_pose_points']
            cloth_pose_points = cond['cloth_pose_points']

        c_masked_pose = self.cond_stage_model(masked_pose_points)
        c_cloth_pose = self.cond_stage_model(cloth_pose_points)
        cloth_image_f = cloth_image_z
        # if self.diffusion_sku:
        #     cloth_image_f = self.q_sample(cloth_image_z, t=t)
        # else:
        #     cloth_image_f = cloth_image_z
        cloth_c = self.warp_model(cloth_image_f,
                                  c_cloth_pose,
                                  c_masked_pose,
                                  timesteps=t)

        # c_concat = torch.cat([x_noisy, masked_image_z, c_masked_pose], axis=1)
        x_concat = torch.cat([x_noisy, masked_image_z, c_masked_pose], axis=1)

        eps = diffusion_model(x=x_concat, timesteps=t, context=None, control=cloth_c)

        return eps


    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=4, sample=True, ddim_steps=50, ddim_eta=1., return_keys=None,
                   quantize_denoised=True, inpaint=True, plot_denoise_rows=False, plot_progressive_rows=True,
                   plot_diffusion_rows=True, cross_sample=True, **kwargs):

        use_ddim = ddim_steps is not None

        log = dict()
        z, c, x, rec_obj = self.get_input(batch, self.first_stage_key,
                                           return_first_stage_outputs=True,
                                           bs=N)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        # log["inputs"] = x
        log = dict()
        for k, v in rec_obj.items():
            log[k] = v
        if self.model.conditioning_key is not None:
            if self.cond_stage_key == 'iuv_map':
                log["masked_image"] = self.get_input_by_key(batch, self.masked_image_key, N)
                log["cloth_image"] = self.get_input_by_key(batch, self.cloth_image_key, N)
                log["masked_u"] = self.get_input_by_key(batch, "masked_u", N)
                log["masked_v"] = self.get_input_by_key(batch, "masked_v", N)
                log["masked_seg"] = self.get_input_by_key(batch, "masked_seg", N)
                log["cloth_u"] = self.get_input_by_key(batch, "cloth_u", N)
                log["cloth_v"] = self.get_input_by_key(batch, "cloth_v", N)
                log["cloth_seg"] = self.get_input_by_key(batch, "cloth_seg", N)
            else:
                log["masked_image"] = self.get_input_by_key(batch, self.masked_image_key, N)
                # log["masked_pose"] = self.get_input_by_key(batch, self.masked_pose_key, N)
                log["cloth_image"] = self.get_input_by_key(batch, self.cloth_image_key, N)
                # log["cloth_points"] = self.get_input_by_key(batch, self.cloth_pose_key, N)
        if not self.background_key is None:
            log["bg_image"] = self.get_input_by_key(batch, "bg_img", N)

        if sample:
            # get denoise row
            with self.ema_scope("Plotting"):
                shape = z.shape[1:]
                samples, z_denoise_row = self.sample_log(cond=c, batch_size=N, ddim=use_ddim,
                                                         ddim_steps=ddim_steps, eta=ddim_eta,
                                                         shape=shape
                                                         )
                # samples, z_denoise_row = self.sample(cond=c, batch_size=N, return_intermediates=True)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples
            # log["z_denoise_row"] = [self.decode_first_stage(z) for z in z_denoise_row["x_inter"]]

            # cross cloth
            if cross_sample:
                shape = z.shape[1:]
                for t in range(4):
                    if t >= c["cloth_image_z"].shape[0]:
                        break
                    new_c = copy.deepcopy(c)
                    new_c["cloth_image_z"] = c["cloth_image_z"][t].unsqueeze(0).repeat(N,1,1,1)
                    new_c["cloth_pose_points"] = c["cloth_pose_points"][t].unsqueeze(0).repeat(N,1,1,1)
                    samples, z_denoise_row = self.sample_log(cond=new_c, batch_size=N, ddim=use_ddim,
                                                                ddim_steps=ddim_steps, eta=ddim_eta,
                                                                shape=shape
                                                                )
                    log["cross_samples%d"%t] = self.decode_first_stage(samples)

        return log

    @torch.no_grad()
    def sample_log(self, cond, batch_size, ddim, ddim_steps, shape, **kwargs):

        if ddim:
            ddim_sampler = DDIMSampler(self)
            samples, intermediates = ddim_sampler.sample(ddim_steps, batch_size,
                                                         shape, cond, verbose=False, **kwargs)

        else:
            samples, intermediates = self.sample(cond=cond, batch_size=batch_size,
                                                 return_intermediates=True, **kwargs)

        return samples, intermediates
    
    
class LatentTryOnDiffusion(LatentTryOnControlDiffusion):
    def __init__(
        self,
        warp_stage_config,
        masked_image_key="masked_img",
        masked_pose_key="masked_pose",
        cloth_image_key='cloth_img',
        cloth_pose_key='cloth_pose',
        diffusion_sku=False,
        warp_using_body_points=False,
        *args,
        **kwargs,
    ):
        super().__init__(warp_stage_config,
                        masked_image_key,
                        masked_pose_key,
                        cloth_image_key,
                        cloth_pose_key,
                         *args, **kwargs)
        self.diffusion_sku = diffusion_sku
        self.warp_using_body_points = warp_using_body_points

    def p_losses(self, x_start, cond, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_output = self.apply_model(x_noisy, t, cond)

        loss_dict = {}
        prefix = 'train' if self.training else 'val'

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        elif self.parameterization == "v":
            target = self.get_v(x_start, noise, t)
        else:
            raise NotImplementedError()

        loss_simple = self.get_loss(model_output, target, mean=False).mean([1, 2, 3])
        loss_dict.update({f'{prefix}/loss_simple': loss_simple.mean()})

        logvar_t = self.logvar[t].to(self.device)
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        # loss = loss_simple / torch.exp(self.logvar) + self.logvar
        if self.learn_logvar:
            loss_dict.update({f'{prefix}/loss_gamma': loss.mean()})
            loss_dict.update({'logvar': self.logvar.data.mean()})

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = self.get_loss(model_output, target, mean=False).mean(dim=(1, 2, 3))
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f'{prefix}/loss_vlb': loss_vlb})
        loss += (self.original_elbo_weight * loss_vlb)
        loss_dict.update({f'{prefix}/loss': loss})

        return loss, loss_dict
    
    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model

        masked_image_z = cond['masked_image_z']
        cloth_image_z = cond['cloth_image_z']
        if self.background_key:
            bg_image_z = cond['bg_image_z']
        if self.cond_stage_key == "iuv_map":
            masked_u = cond['masked_pose_u']
            masked_v = cond['masked_pose_v']
            masked_seg = cond['masked_pose_seg']

            cloth_u = cond['cloth_pose_u']
            cloth_v = cond['cloth_pose_v']
            cloth_seg = cond['cloth_pose_seg']

            masked_pose_points = torch.cat([masked_u, masked_v, masked_seg], dim=1)
            cloth_pose_points = torch.cat([cloth_u, cloth_v, cloth_seg], dim=1)
        else:
            masked_pose_points = cond['masked_pose_points']
            cloth_pose_points = cond['cloth_pose_points']

        c_masked_pose = self.cond_stage_model(masked_pose_points)
        c_cloth_pose = self.cond_stage_model(cloth_pose_points)
        cloth_context = self.cond_stage_model(cloth_image_z)
        bg_image_c = self.cond_stage_model(bg_image_z)
        masked_image_c = self.cond_stage_model(masked_image_z)

        #noise_level_sku = torch.randint(0, 350, (cloth_image_z.shape[0],), device=cloth_image_z.device).long()
        #cloth_image_f = self.q_sample(cloth_image_z, noise_level_sku)
        if self.diffusion_sku:
            cloth_image_f = self.q_sample(cloth_image_z, t=t)
        else:
            cloth_image_f = cloth_image_z
        cloth_c = self.warp_model(cloth_image_f,
                                c_cloth_pose,
                                c_masked_pose,
                                timesteps=t)
        
        if self.background_key:
            c_concat = torch.cat([x_noisy, cloth_c, bg_image_z, masked_image_z, masked_pose_points], axis=1)
        else:
            c_concat = torch.cat([x_noisy, cloth_c, bg_image_z, masked_image_z, masked_pose_points], axis=1)

        #context = torch.cat([cloth_context, bg_image_c, masked_image_c, c_masked_pose, c_cloth_pose], axis=1)

        eps = diffusion_model(x=c_concat, timesteps=t)

        return eps


    # @torch.no_grad()
    # def log_images(self, *args, **kwargs):
    #     log = super().log_images(*args, **kwargs)
    #     warped_sku = self.decode_first_stage(self.sku_image_c)
    #     log["warped_sku"] = warped_sku
    #     #print(self.warp_model.middle_block[2].out_layers[-1].weight[0,0,0,0], self.warp_model.middle_block[2].out_layers[-1].bias[0], self.cond_stage_model.steam[14].weight[0, 0, 0,0])
    #     return log

    def configure_optimizers(self):
        lr = self.learning_rate
        params = list(self.model.parameters())
        params += list(self.cond_stage_model.parameters())
        params += list(self.warp_model.parameters())
        if self.learn_logvar:
            params = params + [self.logvar]
        opt = torch.optim.AdamW(params, lr=lr)
        if self.use_scheduler:
            assert 'target' in self.scheduler_config
            scheduler = instantiate_from_config(self.scheduler_config)
            print("Setting up LambdaLR scheduler...")
            scheduler = [
                {
                    'scheduler': LambdaLR(opt, lr_lambda=scheduler.schedule),
                    'interval': 'step',
                    'frequency': 1
                }]
            return [opt], scheduler
        return opt  


class LatentTryOnCrossDiffusion(LatentTryOnControlDiffusion):
    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model

        masked_image_z = cond['masked_image_z']
        cloth_image_z = cond['cloth_image_z']
        if self.cond_stage_key == "iuv_map":
            masked_u = cond['masked_pose_u']
            masked_v = cond['masked_pose_v']
            masked_seg = cond['masked_pose_seg']

            cloth_u = cond['cloth_pose_u']
            cloth_v = cond['cloth_pose_v']
            cloth_seg = cond['cloth_pose_seg']

            masked_pose_points = torch.cat([masked_u, masked_v, masked_seg], dim=1)
            cloth_pose_points = torch.cat([cloth_u, cloth_v, cloth_seg], dim=1)
        else:
            masked_pose_points = cond['masked_pose_points']
            cloth_pose_points = cond['cloth_pose_points']

        # c_masked_pose = masked_pose_points
        # c_cloth_pose = cloth_pose_points
        cloth_image_f = cloth_image_z
        cloth_c = self.warp_model(cloth_image_f,
                                  pose=[masked_pose_points, cloth_pose_points],
                                  timesteps=t)

        x_concat = torch.cat([x_noisy, masked_image_z], axis=1)

        eps = diffusion_model(x=x_concat, timesteps=t, poses=[masked_pose_points, cloth_pose_points], control=cloth_c)

        return eps
