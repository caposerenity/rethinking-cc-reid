#coding=utf-8
import cv2
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from PIL import Image, ImageDraw
import json
from collections import defaultdict

import os
import os.path as osp
import numpy as np
import random

def get_cloth_cam_id(filename):
    cloth_id = filename[4:6] #000_1_c2_001004
    index_c = filename.index('c')
    cam_id = filename[index_c:index_c+3]
    cloth_cam_id = cloth_id+cam_id
    return cloth_cam_id

def get_cloth_id(filename):
    cloth_id = filename[4:6] #000_1_c2_001004
    return cloth_id

class CCVID_Dataset(data.Dataset):
    def __init__(self, dataroot, mode='train', image_size=(256, 128), semantic_nc=13, unpaired=False, n_pairs=1, pose='openpose', ori_img=False, use_default_transform=True):
        super(CCVID_Dataset, self).__init__()
        # base setting
        self.root = dataroot
        self.original_img_root = '/dockerdata/path/data/CCVID/'
        self.datamode = mode # train or test or self-defined
        self.image_size = image_size
        self.fine_height, self.fine_width = image_size
        self.unpaired = unpaired
        self.data_path = osp.join(dataroot, mode)
        self.use_default_transform = use_default_transform
        self.sku_dict = {}
        self.clothes = set()

        with open('/dockerdata/path/data/CCVID/train.txt', 'r') as f:
            for line in f:
                new_line = line.rstrip()
                tracklet_path, pid, clothes_label = new_line.split()
                if pid not in self.sku_dict:
                    self.sku_dict[pid] = defaultdict(list)
                for name in os.listdir(osp.join(self.original_img_root, tracklet_path)):
                    if not os.path.exists(osp.join(self.root, 'pose', tracklet_path, name)):
                        continue
                    self.sku_dict[pid][clothes_label].append(osp.join(tracklet_path, name))
        f.close()
        self.n_pairs = n_pairs
        self.im_pairs = []
        self.pose_mode = pose
        self.sub_dir = 'images' if not ori_img else "train_all"
        self.reshuffle_pairs()
        print(len(self.im_pairs)) 
        
    
    def reshuffle_pairs(self):
        print('Reshuffling pairs assignment...')
        self.im_pairs = []
        all_files = {}
        
        with open('/dockerdata/path/data/CCVID/train.txt', 'r') as f:
            for line in f:
                new_line = line.rstrip()
                tracklet_path, pid, clothes_label = new_line.split()               
                if pid not in all_files:
                    all_files[pid] = defaultdict(list)
                for name in os.listdir(osp.join(self.original_img_root, tracklet_path)):
                    if not os.path.exists(osp.join(self.root, 'pose', tracklet_path, name)):
                        continue
                    all_files[pid][clothes_label].append(osp.join(tracklet_path, name))
        f.close()
        for root in self.sku_dict.keys():
            pose_sku_list = self.sku_dict[root]
            for cloth_id in all_files[root].keys():
                sample_sku_num = min(self.n_pairs, len(pose_sku_list[cloth_id]))
                for file in all_files[root][cloth_id]:
                    skus = random.sample(pose_sku_list[cloth_id], sample_sku_num)
                    for idx, sku in enumerate(skus):
                        file0 = file
                        file1 = sku
                        self.im_pairs.append((file0, file1))

    def name(self):
        return "PRCC_Dataset"
    
    def transform(self, img_list):
        if (not self.use_default_transform) and self.datamode == "train":
            # resized crop
            _, height, width = TF.get_dimensions(img_list[0])
            # print(float(width) / float(height))
            i, j, h, w = transforms.RandomResizedCrop.get_params(img_list[0], 
                                                                scale=[0.85, 1.0],
                                                                ratio=[0.35, 0.65])
            # print(i, j, h, w)
            img_list = [TF.resized_crop(img, i, j, h, w, self.image_size) for img in img_list]

            # flip
            if random.random() > 0.5:
                img_list = [TF.hflip(img) for img in img_list]

        img_list = [TF.to_tensor(img) for img in img_list]
        img_list = [TF.normalize(img, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) for img in img_list]

        return img_list
    
    def load_info(self, img_name):
        img_list = []
        # original images
        img = Image.open(osp.join(self.original_img_root, img_name)).convert('RGB')
        img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(img)
        # img = self.transform(img)
        img_list.append(img)

        # w/ cloth images
        name = osp.join(self.root, 'cloth_with_shoe_segged', img_name).replace('jpg', 'png')
        cloth_img = Image.open(name).convert('RGB')
        cloth_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(cloth_img)
        img_list.append(cloth_img)

        # w/o cloth images
        name = osp.join(self.root, 'only_head_segged', img_name).replace('jpg', 'png')
        masked_img = Image.open(name).convert('RGB')
        masked_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(masked_img)
        # masked_img = self.transform(masked_img)
        img_list.append(masked_img)

        if self.pose_mode == 'openpose':
            # load pose points
            # root_key = os.path.join(os.path.basename(os.path.dirname(img_name)), os.path.basename(img_name))
            # pose_pts = self.pose_dict[root_key]
            name = osp.join(self.root, 'pose', img_name)
            pose_map = Image.open(name).convert('RGB')
            pose_map = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(pose_map)
            # pose_map = self.transform(pose_map)  # [-1,1]
            img_list.append(pose_map)

            name = osp.join(self.root, 'bg_image', img_name).replace('jpg', 'png')
            bg_img = Image.open(name).convert('RGB')
            bg_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(bg_img)
            # bg_img = self.transform(bg_img)
            img_list.append(bg_img)

        img_list = self.transform(img_list)

        return img_list #img, cloth_img, masked_img, pose_map, bg_img #pose_pts#, parse_mask


    def __getitem__(self, index):
        im_name0, im_name1 = self.im_pairs[index]

        if self.pose_mode == "openpose":
            img0, _, masked_img0, pose_map0, bg_img0 = self.load_info(im_name0) #, bg_img0 
            _, cloth_img1, _, pose_map1, _ = self.load_info(im_name1) #, _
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
            }
        elif self.pose_mode == "densepose":
            img0, _, masked_img0, u_map0, v_map0, seg_map0 = self.load_info(im_name0)
            _, cloth_img1, _, u_map1, v_map1, seg_map1 = self.load_info(im_name1)
            # print(u_map0.shape, v_map0.shape, seg_map0.shape)
            result = {
                # mask input
                'im_name0': im_name0,
                'jpg': img0, # gt
                'masked_img': masked_img0,
                'masked_seg': seg_map0,
                'masked_u': u_map0,
                'masked_v': v_map0,
                # 'masked_pose': pose_map0,
                # cloth input
                'im_name1': im_name1,
                'cloth_img': cloth_img1,
                'cloth_seg': seg_map1,
                'cloth_u': u_map1,
                'cloth_v': v_map1,
                # 'cloth_pose': pose_map1,
            }

        return result

    def __len__(self):
        return len(self.im_pairs)