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
from tqdm import tqdm

from itertools import permutations
import random

os.environ['CUDA_VISIBLE_DEVICES'] = "4"
path = 'runs/reid-p2p-control/checkpoints/last.ckpt'
# path = './runs/last.ckpt'
taskname = 'ccvid_k3'#path.split('/')[-3]


model_name = 'ccvid-aug'
config = OmegaConf.load(f'./tryon/{model_name}.yaml')
model = instantiate_from_config(config.model).cpu()
model.load_state_dict(load_state_dict(path, location='cpu'), strict=True)
model = model.eval()
model = model.cuda()


train_dataset = instantiate_from_config(config.data.params.train)
batch_size = config.data.params.batch_size

random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0, worker_init_fn=None,
                              shuffle=False)

ddim_sampler = DDIMSampler(model)

def img_transform(grid):
    grid = grid * 0.5 + 0.5  # -1,1 -> 0,1; c,h,w
    grid = grid.permute((1, 2, 0))
    grid = grid.numpy()
    grid = (grid * 255).astype(np.uint8)
    grid = grid[:, : ,::-1]

    return grid

def process():
    with torch.no_grad():
        count = 0
        for idx, batch in enumerate(train_dataloader):
            person_paths, cloth_paths = batch["im_name0"], batch["im_name1"] #session1/139_04/00000.jpg
            cloth_labels = batch["cloth_label"]
            # check_path = os.path.join("results", taskname, os.path.basename(os.path.dirname(person_paths[0])))
            # if os.path.exists(check_path):
            #     continue
            log = model.log_images(batch, N=batch_size, ddim_steps=50, ddim_eta=1., cross_sample=False)
            
            for k in range(log["samples"].shape[0]):
                person_class_name, person_filename = os.path.dirname(person_paths[k]), os.path.basename(person_paths[k])
                cloth_class_name, cloth_filename = os.path.basename(os.path.dirname(cloth_paths[k])), os.path.basename(cloth_paths[k])
                cloth_label = cloth_labels[k]
                #cloth_cam_id = get_cloth_cam_id(cloth_filename)
                cloth_id = "wear%s_%s"%(cloth_class_name, cloth_label)
                print(os.path.join("results", taskname, person_class_name, cloth_id+"_"+person_filename))
                log_img = log["samples"][k].clamp(min=-1.0, max=1.0).cpu()
                log_img = img_transform(log_img)
                if not os.path.exists(os.path.join("results", taskname, person_class_name)):
                    os.makedirs(os.path.join("results", taskname, person_class_name))
                # print(os.path.join("results", taskname, person_class_name, cloth_id+"_"+person_filename))
                cv2.imwrite(os.path.join("results", taskname, person_class_name, cloth_id+"_"+person_filename), log_img)
                count += 1
            print(count)


process()

