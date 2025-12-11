#coding=utf-8
import cv2
import torch
import torch.utils.data as data
import torchvision.transforms as transforms

from PIL import Image, ImageDraw
import json
from collections import defaultdict

import os
import os.path as osp
import numpy as np
import random

class CCVID_Aug_Dataset(data.Dataset):
    """
        Dataset for CP-VTON.
    """
    def __init__(self, dataroot, mode='train', image_size=(256, 128), semantic_nc=13, unpaired=False, n_pairs=1, pose='openpose', ori_img=False):
        super(CCVID_Aug_Dataset, self).__init__()
        # base setting
        self.root = dataroot
        self.original_img_root = '/dockerdata/path/data/CCVID/'
        self.datamode = mode # train or test or self-defined
        self.image_size = image_size
        self.fine_height, self.fine_width = image_size
        self.unpaired = unpaired
        self.transform = transforms.Compose([  \
                transforms.ToTensor(),   \
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        self.pose_mode = pose
        self.img_dict = {}
        self.sku_list = []
        self.img2cloth = {}

        with open('/dockerdata/path/data/CCVID/train.txt', 'r') as f:
            for line in f:
                new_line = line.rstrip()
                tracklet_path, pid, clothes_label = new_line.split()               
                if pid not in self.img_dict:
                    self.img_dict[pid] = defaultdict(list)
                for name in os.listdir(osp.join(self.original_img_root, tracklet_path)):
                    if not os.path.exists(osp.join(self.root, 'pose', tracklet_path, name)):
                        continue
                    self.img_dict[pid][tracklet_path].append(osp.join(tracklet_path, name))
                    self.sku_list.append(osp.join(tracklet_path, name))
                    self.img2cloth[tracklet_path] = clothes_label

    def name(self):
        return "CCVID_Aug_Dataset"
    
    def load_info(self, img_name):
        # original images
        img = Image.open(osp.join(self.original_img_root, img_name)).convert('RGB')
        img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(img)
        img = self.transform(img)

        # w/o cloth images
        name = osp.join(self.root, 'only_head_segged', img_name).replace('jpg', 'png')
        masked_img = Image.open(name).convert('RGB')
        masked_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(masked_img)
        masked_img = self.transform(masked_img)

        # w/ cloth images
        name = osp.join(self.root, 'cloth_with_shoe_segged', img_name).replace('jpg', 'png')
        cloth_img = Image.open(name).convert('RGB')
        cloth_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(cloth_img)
        cloth_img = self.transform(cloth_img)

        name = osp.join(self.root, 'bg_image', img_name).replace('jpg', 'png')
        bg_img = Image.open(name).convert('RGB')
        bg_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(bg_img)
        bg_img = self.transform(bg_img)

        if self.pose_mode == 'openpose':
            # load pose points
            # root_key = os.path.join(os.path.basename(os.path.dirname(img_name)), os.path.basename(img_name))
            # pose_pts = self.pose_dict[root_key]
            name = osp.join(self.root, 'pose', img_name)
            pose_map = Image.open(name).convert('RGB')
            pose_map = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(pose_map)
            pose_map = self.transform(pose_map)  # [-1,1]

            return img, cloth_img, masked_img, pose_map, bg_img #pose_pts#, parse_mask
        else:
            raise ValueError("Unsupported pose mode")


    def __getitem__(self, index):
        im_name0, im_name1 = self.im_pairs[index]

        if self.pose_mode == "openpose":
            img0, _, masked_img0, pose_map0, bg_img0 = self.load_info(im_name0)
            _, cloth_img1, _, pose_map1, bg_img1 = self.load_info(im_name1)
            cloth_label = self.img2cloth['/'.join(im_name1.split('/')[:-1])]
            # print(u_map0.shape, v_map0.shape, seg_map0.shape)
            result = {
                # mask input
                'im_name0': im_name0,
                'jpg': img0, # gt
                'masked_img': masked_img0,
                'masked_pose': pose_map0,
                'bg_img': bg_img0,
                # cloth input
                'im_name1': im_name1,
                'cloth_img': cloth_img1,
                'cloth_pose': pose_map1,
                'cloth_label': cloth_label
            }

        return result

    def __len__(self):
        return len(self.im_pairs)


class CCVID_Aug_Dataset_v2(CCVID_Aug_Dataset):
    def __init__(self, k_cloth, *args, **kwargs):
        super(CCVID_Aug_Dataset_v2, self).__init__(*args, **kwargs)


        self.im_pairs = []
        for rootname in self.img_dict.keys():
          for k in self.img_dict[rootname].keys():
            sampled_sku = []
            for _ in range(k_cloth):
                cloth_name = random.sample(self.sku_list, 1)[0]
                while rootname == cloth_name.split('/')[1][0:3]:
                    cloth_name = random.sample(self.sku_list, 1)[0]
                sampled_sku.append(cloth_name)
            for img_name in self.img_dict[rootname][k]:
                for cloth_name in sampled_sku:
                  self.im_pairs.append((img_name, cloth_name))
