import os
import cv2
import numpy as np
import torch


from torch.utils.data import DataLoader
from cldm.model import load_state_dict
from cldm.ddim_hacked import DDIMSampler
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config



model_name = 'v2-tryon-384x512'
config = OmegaConf.load(f'./tryon/{model_name}.yaml')
model = instantiate_from_config(config.model).cpu()
model.load_state_dict(load_state_dict('./runs/try-on-diffusion/test_acc_batch32_warp_cloth_v2_4gpus/checkpoints/last.ckpt', location='cuda'), strict=True)
model = model.eval()
model = model.cuda()

valid_dataset = instantiate_from_config(config.data.params.validation)
valid_dataloader = DataLoader(valid_dataset, batch_size=1, num_workers=2, worker_init_fn=None,
                              shuffle=True)

ddim_sampler = DDIMSampler(model)



def process():

    with torch.no_grad():
        for idx, batch in enumerate(valid_dataloader):
            if idx > 10:
                break
            print(batch['im_name'])
            log = model.log_images(batch, N=1, ddim_steps=50, ddim_eta=1.)

            res = []
            for k in ['rec_person', 'rec_sku', 'masked_image', 'samples']:
                grid = log[k][0].cpu()
                print(idx, k , grid.shape)
                grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
                grid = grid.permute((1, 2, 0))
                grid = grid.numpy()
                grid = (grid * 255).astype(np.uint8)
                grid = grid[:, : ,::-1]
                res.append(grid)
            res = np.concatenate(res, axis=1)
            cv2.imwrite(f"results/{os.path.basename(batch['im_name'][0])}", res)


process()

