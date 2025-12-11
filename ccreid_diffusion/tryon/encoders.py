import torch as th
import torch.nn as nn
import torch.nn.functional as F

from ldm.modules.diffusionmodules.util import (
    checkpoint,
    conv_nd,
    linear,
    zero_module,
    normalization,
)
from ldm.modules.attention import SpatialTransformer
from ldm.modules.diffusionmodules.openaimodel import Downsample, TimestepEmbedSequential, ResBlock, Upsample, AttentionBlock
from ldm.modules.diffusionmodules.util import timestep_embedding

class SpatialConditionEmbedder(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels):
        super().__init__()
        self.steam = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, padding=1, stride=2),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 96, 3, padding=1, stride=2),
            nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(96, 256, 3, padding=1, stride=2),
            nn.SiLU(),
            nn.Conv2d(256, out_channels, 3, padding=1)
        )

    def forward(self, x):
        return self.steam(x)

    def encode(self, x):
        return self(x)


class WarpNet(nn.Module):
    def __init__(
            self,
            in_channels,
            model_channels,
            hint_channels,
            num_res_blocks,
            attention_resolutions,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            num_heads=8,
            use_checkpoint=False,
            use_fp16=False,
            use_spatial_transformer=False,  # custom transformer support
            transformer_depth=1,  # custom transformer support
            context_dim=None,  # custom transformer support
            n_embed=None,  # custom support for prediction of discrete ids into codebook of first stage vq model
            disable_self_attentions=None,
            num_attention_blocks=None,
            with_decoder=False,
            use_zero_conv=False,
            use_body_points=False,
            diffusion_warp=True
    ):
        super().__init__()
        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        self.dims = dims
        self.in_channels = in_channels
        self.model_channels = model_channels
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
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self. predict_codebook_ids = n_embed is not None
        self.use_zero_conv = use_zero_conv
        self.with_decoder = with_decoder
        self.use_body_points = use_body_points

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim) if diffusion_warp else zero_module(linear(time_embed_dim, time_embed_dim)),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self.zero_convs = nn.ModuleList([self.make_zero_conv(model_channels)])

        # self.input_hint_block = TimestepEmbedSequential(
        #     conv_nd(dims, hint_channels, 16, 3, padding=1),
        #     nn.SiLU(),
        #     conv_nd(dims, 16, 16, 3, padding=1),
        #     nn.SiLU(),
        #     conv_nd(dims, 16, 32, 3, padding=1, stride=2),
        #     nn.SiLU(),
        #     conv_nd(dims, 32, 32, 3, padding=1),
        #     nn.SiLU(),
        #     conv_nd(dims, 32, 96, 3, padding=1, stride=2),
        #     nn.SiLU(),
        #     conv_nd(dims, 96, 96, 3, padding=1),
        #     nn.SiLU(),
        #     conv_nd(dims, 96, 256, 3, padding=1, stride=2),
        #     nn.SiLU(),
        #     zero_module(conv_nd(dims, 256, model_channels, 3, padding=1)) if use_zero_conv else conv_nd(dims, 256, model_channels, 3, padding=1)
        # )

        if self.use_body_points:
            # self.body_blocks = conv_nd(dims, in_channels, model_channels, 3, padding=1)
            dim_head = model_channels // num_heads

            self.body_blocks = TimestepEmbedSequential(
                conv_nd(dims, in_channels, model_channels, 3, padding=1)
            )

            self.warp_blocks = TimestepEmbedSequential(
                conv_nd(dims, in_channels, model_channels, 3, padding=1),
                SpatialTransformer(
                    model_channels, num_heads, dim_head, depth=transformer_depth, context_dim=model_channels,
                    use_checkpoint=use_checkpoint
                )
            )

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
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    dim_head = ch // num_heads
                    layers.append(
                        SpatialTransformer(
                            ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                            use_checkpoint=use_checkpoint
                        )
                    )

                self.input_blocks.append(TimestepEmbedSequential(*layers))
                if use_zero_conv:
                    self.zero_convs.append(self.make_zero_conv(ch))
                self._feature_size += ch
                input_block_chans.append(ch)

            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(Downsample(
                        ch, conv_resample, dims=dims, out_channels=out_ch
                    ))
                )

                ch = out_ch
                input_block_chans.append(ch)
                if use_zero_conv:
                    self.zero_convs.append(self.make_zero_conv(ch))
                ds *= 2
                self._feature_size += ch

        dim_head = ch // num_heads

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
            ),
            SpatialTransformer(  # always uses a self-attn
                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                use_checkpoint=use_checkpoint
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
            ),
        )
        if use_zero_conv:
            self.middle_block_out = self.make_zero_conv(ch)
        self._feature_size += ch

        if with_decoder:
            self.output_blocks = nn.ModuleList([])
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
                        )
                    ]
                    ch = model_channels * mult
                    if ds in attention_resolutions:
                        dim_head = ch // num_heads
                        layers.append(
                            SpatialTransformer(
                                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                                use_checkpoint=use_checkpoint
                            )
                        )

                    if level and i == self.num_res_blocks[level]:
                        out_ch = ch
                        layers.append(
                            Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                        )
                        ds //= 2
                    self.output_blocks.append(TimestepEmbedSequential(*layers))
                    self._feature_size += ch

            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                conv_nd(dims, model_channels, in_channels, 3, padding=1), #zero_module
            )

    def make_zero_conv(self, channels):
        return TimestepEmbedSequential(zero_module(conv_nd(self.dims, channels, channels, 1, padding=0)))

    # def forward(self, x, hint, context, timesteps=None, return_mid_features=True, **kwargs):
    #     # x �� sku�� encoder, hint��sku �� �ؼ��㣬 context��������·��ؼ���
    #     t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
    #     emb = self.time_embed(t_emb)

    #     # guided_hint = self.input_hint_block(hint, emb)
    #     # if self.use_body_points:
    #     #     ctx = self.body_blocks(context)
    #     # else:
    #     #     ctx = self.input_hint_block(context, emb)
    #     guided_hint = self.body_blocks(hint)
    #     ctx = self.body_blocks(context)
    #     # guided_hint = self.input_hint_block(hint, emb)
    #     # ctx = self.input_hint_block(context, emb)
    #     # print(guided_hint.shape, ctx.shape)

    #     outs = []
    #     acts = []

    #     h = x.type(self.dtype)
    #     for idx, module in enumerate(self.input_blocks):
    #         if guided_hint is not None:
    #             h = module(h, emb)
    #             h += guided_hint
    #             guided_hint = None
    #         else:
    #             h = module(h, emb, ctx)
    #         acts.append(self.act_layers[idx](h))
    #         outs.append(self.zero_convs[idx](h, emb) if self.use_zero_conv else h)

    #     h = self.middle_block(h, emb, ctx)
    #     acts.append(self.act_layers[idx](h))

    #     if not self.with_decoder:
    #         outs.append(self.middle_block_out(h, emb) if self.use_zero_conv else h)
    #         return outs

    #     for module in self.output_blocks:
    #         h = th.cat([h, outs.pop()], dim=1)
    #         h = module(h, emb, ctx)
    #         acts.append(self.act_layers[idx](h))
    #     h = h.type(x.dtype)
    #     if self.predict_codebook_ids:
    #         return self.id_predictor(h)
    #     else:
    #         return acts #self.out(h), acts
        
    def forward(self, x, hint, context, timesteps=None, return_mid_features=True, **kwargs):
        # x �� sku�� encoder, hint��sku �� �ؼ��㣬 context��������·��ؼ���
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)

        # guided_hint = self.input_hint_block(hint, emb)
        # if self.use_body_points:
        #     ctx = self.body_blocks(context)
        # else:
        #     ctx = self.input_hint_block(context, emb)
        hint = self.body_blocks(hint, emb)
        ctx = self.warp_blocks(context, emb, context=hint)
        # guided_hint = self.body_blocks(hint)
        # ctx = self.body_blocks(context)

        # guided_hint = self.input_hint_block(hint, emb)
        # ctx = self.input_hint_block(context, emb)
        #print(context.shape, hint.shape, ctx.shape)

        outs = []
        acts = []
        shape = []

        h = x.type(self.dtype)
        for idx, module in enumerate(self.input_blocks):
            # if guided_hint is not None:
            #     h = module(h, emb)
            #     h += guided_hint
            #     guided_hint = None
            # else:
            h = module(h, emb, ctx)
            outs.append(self.zero_convs[idx](h, emb) if self.use_zero_conv else h)

        h = self.middle_block(h, emb, ctx)
        acts.append(h)

        if not self.with_decoder:
            outs.append(self.middle_block_out(h, emb) if self.use_zero_conv else h)
            return outs

        for idx, module in enumerate(self.output_blocks):
            h = th.cat([h, outs.pop()], dim=1)
            h = module(h, emb, ctx)
        h = h.type(x.dtype)
        # print('warp', shape)
        if self.predict_codebook_ids:
            return self.id_predictor(h)
        else:
            return self.out(h)

class AttentionPool1d(nn.Module):
    def __init__(self, length: int, embed_dim: int, num_heads: int, output_dim: int = None):
        super().__init__()
        self.positional_embedding = nn.Parameter(th.randn(length + 1, embed_dim) / embed_dim ** 0.5)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.c_proj = nn.Linear(embed_dim, output_dim or embed_dim)
        self.num_heads = num_heads

    def forward(self, x):
        # x = x.flatten(start_dim=2).permute(2, 0, 1)  # NCHW -> (HW)NC
        x = x.permute(1, 0, 2) # x: NKC -> KNC
        x = th.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (K+1)NC
        x = x + self.positional_embedding[:, None, :].to(x.dtype)  # (K+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=self.num_heads,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=th.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=self.c_proj.weight,
            out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True,
            training=self.training,
            need_weights=False
        )
        return x.squeeze(0)

class WarpNet_v2(nn.Module):
    def __init__(
            self,
            in_channels,
            model_channels,
            num_res_blocks,
            attention_resolutions,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            num_heads=8,
            use_checkpoint=False,
            use_fp16=False,
            use_spatial_transformer=False,  # custom transformer support
            transformer_depth=1,  # custom transformer support
            context_dim=None,  # custom transformer support
            n_embed=None,  # custom support for prediction of discrete ids into codebook of first stage vq model
            disable_self_attentions=None,
            num_attention_blocks=None,
            with_decoder=False,
            use_zero_conv=False,
            use_body_points=False,
            diffusion_warp=True
    ):
        super().__init__()
        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        self.dims = dims
        self.in_channels = in_channels
        self.model_channels = model_channels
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
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self. predict_codebook_ids = n_embed is not None
        self.use_zero_conv = use_zero_conv
        self.with_decoder = with_decoder
        self.use_body_points = use_body_points

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim) if diffusion_warp else zero_module(linear(time_embed_dim, time_embed_dim)),
        )
        self.pose_embed_src = nn.Sequential(
            linear(2, time_embed_dim),
            nn.SiLU(),
            # linear(time_embed_dim,  time_embed_dim) if diffusion_warp else zero_module(linear(time_embed_dim, time_embed_dim)),
            AttentionPool1d(18, time_embed_dim, num_heads, time_embed_dim)#model_channels)
        )
        self.pose_embed_tgt = nn.Sequential(
            linear(2, time_embed_dim),
            nn.SiLU(),
            # linear(time_embed_dim, time_embed_dim) if diffusion_warp else zero_module(linear(time_embed_dim, time_embed_dim)),
            AttentionPool1d(18, time_embed_dim, num_heads, time_embed_dim)
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self.input_levels = [0]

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
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    dim_head = ch // num_heads
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=dim_head,
                        )
                    )

                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self.input_levels.append(level)
                if use_zero_conv:
                    self.zero_convs.append(self.make_zero_conv(ch))
                self._feature_size += ch
                input_block_chans.append(ch)

            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(Downsample(
                        ch, conv_resample, dims=dims, out_channels=out_ch
                    ))
                )
                self.input_levels.append(level)

                ch = out_ch
                input_block_chans.append(ch)
                if use_zero_conv:
                    self.zero_convs.append(self.make_zero_conv(ch))
                ds *= 2
                self._feature_size += ch

        dim_head = ch // num_heads

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
            ),
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        self.output_levels = []
        for level, mult in list(enumerate(channel_mult))[::-1]:
            if level == 0:
                break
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
                    )
                ]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    dim_head = ch // num_heads
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=dim_head,
                        )
                    )

                if level and i == self.num_res_blocks[level]:
                    out_ch = ch
                    layers.append(
                        Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self.output_levels.append(level)
                self._feature_size += ch

            # self.out = nn.Sequential(
            #     normalization(ch),
            #     nn.SiLU(),
            #     conv_nd(dims, model_channels, in_channels, 3, padding=1), #zero_module
            # )
        
    def forward(self, x, pose, timesteps=None, return_mid_features=True, **kwargs):
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        t_emb = self.time_embed(t_emb)

        pose_src, pose_tgt = pose
        pose_emb_src = self.pose_embed_src(pose_src)
        pose_emb_tgt = self.pose_embed_tgt(pose_tgt)
        emb = t_emb + pose_emb_src + pose_emb_tgt
        # emb = th.cat([t_emb, pose_emb_src, pose_emb_tgt], dim=-1)

        outs = []
        acts = []

        h = x.type(self.dtype)
        for idx, module in enumerate(self.input_blocks):
            h = module(h, emb)
            outs.append(h)
            if self.input_levels[idx] > 0:
                acts.append(h)

        h = self.middle_block(h, emb)
        acts.append(h)

        for idx, module in enumerate(self.output_blocks):
            if self.output_levels[idx] == 0:
                break
            h = th.cat([h, outs.pop()], dim=1)
            h = module(h, emb)
            acts.append(h)
        # h = h.type(x.dtype)
        
        return acts #self.out(h)


