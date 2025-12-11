import copy
import torch
import torch.nn as nn

from einops import rearrange

from ldm.models.diffusion.ddim import DDIMSampler
from ldm.models.diffusion.ddpm import LatentDiffusion
from ldm.modules.diffusionmodules.openaimodel import UNetModel
from ldm.modules.diffusionmodules.util import timestep_embedding
from ldm.util import instantiate_from_config, default

from torch.optim.lr_scheduler import LambdaLR

class TryonControlUnetModel(UNetModel):
    def forward(self, x, timesteps=None, context=None, control=None, **kwargs):
        hs = []
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)

        h = x.type(self.dtype)
        for module in self.input_blocks:
            h = module(h, emb, context)
            hs.append(h)

        h = self.middle_block(h, emb, context)
        h += control.pop()

        for i, module in enumerate(self.output_blocks):
            h = torch.cat([h, hs.pop() + control.pop()], dim=1)
            h = module(h, emb, context)

        h = h.type(x.dtype)
        return self.out(h)


class LatentTryOnControlDiffusion(LatentDiffusion):
    def __init__(
        self,
        warp_stage_config,
        concat_keys=("mask", "masked_image"),
        masked_image_key="masked_image",
        sku_key='sku',
        person_cloth_points_key='person_cloth_points',
        pose_key='pose',
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.masked_image_key = masked_image_key
        self.sku_key = sku_key
        self.person_cloth_points_key = person_cloth_points_key
        self.concat_keys = concat_keys
        self.pose_key = pose_key

        self.warp_model = instantiate_from_config(warp_stage_config)
        #self.pose_model = copy.deepcopy(self.cond_stage_model)

    @torch.no_grad()
    def get_input_by_key(self, batch, k, bs=None):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
            x = rearrange(x, 'b h w c -> b c h w')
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

        pose_points = self.get_input_by_key(batch, self.pose_key, bs)
        c_pose_points = self.pose_model(pose_points)

        sku_image = self.get_input_by_key(batch, self.sku_key, bs)
        sku_image_encoder_posterior = self.encode_first_stage(sku_image)
        sku_image_z = self.get_first_stage_encoding(sku_image_encoder_posterior).detach()

        person_cloth_points = self.get_input_by_key(batch, self.person_cloth_points_key, bs)
        sku_cloth_points = self.get_input_by_key(batch, self.cond_stage_key, bs)

        all_conds = {
            "c_concat": [masked_image_z, c_pose_points],
            'control': [sku_image_z, sku_cloth_points, person_cloth_points]
        }

        if return_first_stage_outputs:
            xrec = self.decode_first_stage(z)
            srec = self.decode_first_stage(sku_image_z)
            rec_obj = {
                'rec_person': xrec,
                "rec_sku": srec,
            }
            return z, all_conds, x, rec_obj
        return z, all_conds

    def forward(self, x, c, *args, **kwargs):
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        return self.p_losses(x, c, t, *args, **kwargs)

    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model
        c_concat = torch.cat([x_noisy] + cond['c_concat'], 1)
        sku_image_z, sku_cloth_points, person_cloth_points = cond['control']
        sku_image_noise = self.q_sample(sku_image_z, t=t)
        sku_image_c = self.warp_model(sku_image_noise, sku_cloth_points, person_cloth_points, timesteps=t)
        eps = diffusion_model(x=c_concat, timesteps=t, context=None, control=sku_image_c)
        return eps

    @torch.no_grad()
    def log_images(self, batch, N=8, n_row=4, sample=True, ddim_steps=50, ddim_eta=1., return_keys=None,
                   quantize_denoised=True, inpaint=True, plot_denoise_rows=False, plot_progressive_rows=True,
                   plot_diffusion_rows=True, **kwargs):

        use_ddim = ddim_steps is not None

        log = dict()
        z, c, x, rec_obj = self.get_input(batch, self.first_stage_key,
                                           return_first_stage_outputs=True,
                                           bs=N)
        N = min(x.shape[0], N)
        n_row = min(x.shape[0], n_row)
        # log["inputs"] = x
        for k, v in rec_obj.items():
            log[k] = v

        if self.model.conditioning_key is not None:
            # log["sku_image"] = self.get_input_by_key(batch, self.sku_key, N)
            log["masked_image"] = self.get_input_by_key(batch, self.masked_image_key, N)
            log["pose"] = self.get_input_by_key(batch, self.pose_key, N)
            log["sku_cloth_points"] = self.get_input_by_key(batch, self.cond_stage_key, N)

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
        concat_keys=("mask", "masked_image"),
        masked_image_key="masked_image",
        sku_key='masked_sku',
        person_cloth_points_key='person_cloth_points',
        pose_key='pose',
        diffusion_sku=False,
        warp_using_body_points=False,
        *args,
        **kwargs,
    ):
        super().__init__(warp_stage_config,
                         concat_keys,
                         masked_image_key,
                         sku_key,
                         person_cloth_points_key,
                         pose_key,
                         *args, **kwargs)
        self.diffusion_sku = diffusion_sku
        self.warp_using_body_points = warp_using_body_points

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

        sku_image = self.get_input_by_key(batch, self.sku_key, bs)
        sku_image_encoder_posterior = self.encode_first_stage(sku_image)
        sku_image_z = self.get_first_stage_encoding(sku_image_encoder_posterior).detach()

        pose_points = self.get_input_by_key(batch, self.pose_key, bs)
        person_cloth_points = self.get_input_by_key(batch, self.person_cloth_points_key, bs)
        sku_cloth_points = self.get_input_by_key(batch, self.cond_stage_key, bs)

        all_conds = {
            "c_concat": [masked_image_z],
            'pose_points': pose_points,
            'sku_cloth_points': sku_cloth_points,
            'person_cloth_points': person_cloth_points,
            'sku_image_z': sku_image_z,
        }

        if return_first_stage_outputs:
            xrec = self.decode_first_stage(z)
            srec = self.decode_first_stage(sku_image_z)
            rec_obj = {
                'rec_person': xrec,
                "rec_sku": srec,
            }
            return z, all_conds, x, rec_obj
        return z, all_conds

    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model

        pose_points = cond['pose_points']
        sku_cloth_points = cond['sku_cloth_points']
        person_cloth_points = cond['person_cloth_points']
        sku_image_z = cond['sku_image_z']

        c_pose_points = self.cond_stage_model(pose_points)
        if self.diffusion_sku:
            sku_image_f = self.q_sample(sku_image_z, t=t)
        else:
            sku_image_f = sku_image_z
        self.sku_image_c = self.warp_model(sku_image_f,
                                           sku_cloth_points,
                                           c_pose_points if self.warp_using_body_points else person_cloth_points,
                                           timesteps=t)

        c_concat = torch.cat([x_noisy, self.sku_image_c, c_pose_points] + cond['c_concat'], axis=1)

        eps = diffusion_model(x=c_concat, timesteps=t, context=None)

        return eps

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

    @torch.no_grad()
    def log_images(self, *args, **kwargs):
        log = super().log_images(*args, **kwargs)
        warped_sku = self.decode_first_stage(self.sku_image_c)
        log["warped_sku"] = warped_sku
        #print(self.warp_model.middle_block[2].out_layers[-1].weight[0,0,0,0], self.warp_model.middle_block[2].out_layers[-1].bias[0], self.cond_stage_model.steam[14].weight[0, 0, 0,0])
        return log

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

