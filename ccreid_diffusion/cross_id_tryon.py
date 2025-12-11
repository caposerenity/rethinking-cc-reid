import os
import cv2
import numpy as np
import torch
import copy

from torch.utils.data import DataLoader
from cldm.model import load_state_dict
from cldm.ddim_hacked import DDIMSampler
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config

from itertools import permutations

os.environ['CUDA_VISIBLE_DEVICES'] = "5"
# path = '/dockerdata/path/projects/ControlNet-v1-1-nightly/runs/reid-p2p-control/best_prcc_densepose_4res_4gpu/checkpoints/last.ckpt'
# path = './runs/last.ckpt'
path = 'runs/reid-p2p-control/checkpoints/last.ckpt'
taskname = 'debug_ccvid' # debug_ltcc_50ep'#path.split('/')[-3]


model_name = 'ccvid-aug'
config = OmegaConf.load(f'./tryon/{model_name}.yaml')
model = instantiate_from_config(config.model).cpu()
model.load_state_dict(load_state_dict(path, location='cpu'), strict=True)
model = model.eval()
model = model.cuda()

train_dataset = instantiate_from_config(config.data.params.train)
torch.manual_seed(114514)
torch.cuda.manual_seed_all(114514)
train_dataloader = DataLoader(train_dataset, batch_size=4, num_workers=2, worker_init_fn=None,
                              shuffle=True)

ddim_sampler = DDIMSampler(model)

def img_transform(grid):
    grid = grid * 0.5 + 0.5  # -1,1 -> 0,1; c,h,w
    grid = grid.permute((1, 2, 0))
    grid = grid.numpy()
    grid = (grid * 255).astype(np.uint8)
    grid = grid[:, : ,::-1]

    return grid

os.makedirs(f'results/{taskname}', exist_ok=True)

def process():
    with torch.no_grad():
        for idx, batch in enumerate(train_dataloader):
            if idx > 20:
                break
            if idx == 0:
                print(batch['im_name0'])

            # for step in [10, 20, 30, 40, 50]:
            res = []
            # for t in range(4):
            #     print(idx, t)
            #     new_batch = copy.deepcopy(batch)
            #     new_batch["cloth_img"] = batch["cloth_img"][t].unsqueeze(0).repeat(4,1,1,1)
            #     # new_batch["cloth_seg"] = batch["cloth_seg"][t].unsqueeze(0).repeat(4,1,1,1)
            #     # new_batch["cloth_u"] = batch["cloth_u"][t].unsqueeze(0).repeat(4,1,1,1)
            #     # new_batch["cloth_v"] = batch["cloth_v"][t].unsqueeze(0).repeat(4,1,1,1)
            #     new_batch["cloth_pose"] = batch["cloth_pose"][t].unsqueeze(0).repeat(4,1,1)
            #     log = model.log_images(new_batch, N=4, ddim_steps=50, ddim_eta=1.)
            print(idx)
            log = model.log_images(batch, N=4, ddim_steps=50, ddim_eta=1.)
            grid_list = []
            # f = open(f"results/{taskname}/{idx}.txt", 'w')
            for k in range(log["rec_person"].shape[0]):
                grid = log["rec_person"][k].clamp(min=-1.0, max=1.0).cpu()
                grid = img_transform(grid)
                grid_list.append(grid)
                # f.writelines(new_batch["im_name0"][k]+'\n')
            grid_img = np.concatenate(grid_list, axis=1)
            res.append(grid_img)
            # f.close()
            
            grid_list = []
            for k in range(batch["cloth_img"].shape[0]):
                grid = batch["cloth_img"][k].clamp(min=-1.0, max=1.0).cpu()
                grid = img_transform(grid)
                grid_list.append(grid)
            grid_img = np.concatenate(grid_list, axis=1)
            res.append(grid_img)

            # for k in range(log["samples"].shape[0]):
            for k in range(4):
                grid_list = []
                for tt in range(4):
                    grid = log["cross_samples%d"%k][tt].clamp(min=-1.0, max=1.0).cpu()
                    grid = img_transform(grid)
                    grid_list.append(grid)
                grid_img = np.concatenate(grid_list, axis=1)
                res.append(grid_img)

            res = np.concatenate(res, axis=0)
            cv2.imwrite(f"results/{taskname}/{idx}.png", res)




            # for t in range(4):
            #     new_batch = copy.deepcopy(batch)
            #     new_batch["cloth_img"] = batch["cloth_img"][t].unsqueeze(dim=0).repeat(4, 1, 1, 1)
            #     new_batch["cloth_pose"] = batch["cloth_pose"][t].unsqueeze(dim=0).repeat(4, 1, 1, 1)
            #     log = model.log_images(new_batch, N=4, ddim_steps=50, ddim_eta=1.)
                
            #     if t == 0:
            #         grid_list = []
            #         for k in range(4):
            #             grid = log["rec_person"][k].cpu()
            #             grid = img_transform(grid)
            #             grid_list.append(grid)
            #         grid_img = np.concatenate(grid_list, axis=1)
            #         res.append(grid_img)

            #     # grid_list = []
            #     # for k in range(4):
            #     #     grid = log["z_denoise_row"][k].cpu()
            #     #     grid = img_transform(grid)
            #     #     grid_list.append(grid)
            #     # print(log["z_denoise_row"]["x_inter"][0].shape)
            #     grid_list = []
            #     grid_img = torch.cat(log["z_denoise_row"], dim=-2).cpu()
            #     for tt in range(grid_img.shape[0]):
            #         tt_img = img_transform(grid_img[tt])
            #         grid_list.append(tt_img)
            #     # grid_img = torch.cat(log["z_denoise_row"], dim=-1).cpu()
            #     # print(grid_img.shape)
            #     grid_img = np.concatenate(grid_list, axis=1)
            #     print(grid_img.shape)
            #     res.append(grid_img)
            # print([r.shape for r in res])
            # res = np.concatenate(res, axis=0)
            # cv2.imwrite(f"results/{idx}.png", res)

process()

