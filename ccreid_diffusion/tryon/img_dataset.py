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

def get_cloth_cam_id(filename):
    cloth_id = filename[4:6] #000_1_c2_001004
    index_c = filename.index('c')
    cam_id = filename[index_c:index_c+3]
    cloth_cam_id = cloth_id+cam_id
    return cloth_cam_id

def get_cloth_id(filename):
  return filename[4:6]

class PRCC_Aug_Dataset(data.Dataset):
    """
        Dataset for CP-VTON.
    """
    def __init__(self, dataroot, mode='train', image_size=(256, 128), semantic_nc=13, unpaired=False, n_pairs=1, pose='openpose', ori_img=False):
        super(PRCC_Aug_Dataset, self).__init__()
        # base setting
        self.root = dataroot
        self.datamode = mode # train or test or self-defined
        self.fine_height, self.fine_width = image_size
        self.unpaired = unpaired
        self.semantic_nc = semantic_nc
        self.data_path = osp.join(dataroot, mode)
        self.transform = transforms.Compose([  \
                transforms.ToTensor(),   \
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        self.pose_mode = pose
        self.sub_dir = 'images' if not ori_img else 'train_all'
        self.img_dict = {}
        self.ratio_dict = {}
        for line in open(os.path.join(self.root, "sku.list")):
            path, score, pose_class, mask_ratio = line.strip().split(" ")
            filename = os.path.basename(path)
            self.ratio_dict[filename] = float(mask_ratio)
        for root, _, files in os.walk(osp.join(self.root, self.sub_dir)):
            if len(files) == 0:
                continue
            self.img_dict[root] = defaultdict(list)
            for file in files:
                if self.ratio_dict[file]<0.7:
                    continue
                cloth_cam_id = get_cloth_id(file)
                self.img_dict[root][cloth_cam_id].append(os.path.join(root, file))


        '''self.sku_dict = {}
        for root, _, files in os.walk(osp.join(self.root, 'sku')):
            if len(files) == 0:
                continue
            self.sku_dict[root.replace('sku', self.sub_dir)] = [[], [], []]
            for file in files:
                if file.startswith("A"):
                    self.sku_dict[root.replace('sku', self.sub_dir)][0].append(os.path.join(root, file))
                elif file.startswith("B"):
                    self.sku_dict[root.replace('sku', self.sub_dir)][1].append(os.path.join(root, file))
                elif file.startswith("C"):
                    self.sku_dict[root.replace('sku', self.sub_dir)][2].append(os.path.join(root, file))

        self.im_pairs = []
        for rootname in self.img_dict.keys():
            # A to C
            for img_name in self.img_dict[rootname][0]:
                for cloth_name in self.sku_dict[rootname][2]:
                    self.im_pairs.append((img_name, cloth_name))
            # C to A
            for img_name in self.img_dict[rootname][2]:
                for cloth_name in self.sku_dict[rootname][0]:
                    self.im_pairs.append((img_name, cloth_name))
            # B to C
            for img_name in self.img_dict[rootname][1]:
                for cloth_name in self.sku_dict[rootname][2]:
                    self.im_pairs.append((img_name, cloth_name))
            # C to B
            for img_name in self.img_dict[rootname][2]:
                for cloth_name in self.sku_dict[rootname][1]:
                    self.im_pairs.append((img_name, cloth_name))'''

    def name(self):
        return "PRCC_Person_Dataset"
    
    def load_info(self, img_name):
        # original images
        img = Image.open(img_name).convert('RGB')
        img = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(img)
        img = self.transform(img)

        # w/o cloth images
        name = img_name.replace(self.sub_dir, 'head_masked')
        masked_img = Image.open(name).convert('RGB')
        masked_img = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(masked_img)
        masked_img = self.transform(masked_img)

        # w/ cloth images
        name = img_name.replace(self.sub_dir, 'upper_cloth')
        cloth_img = Image.open(name).convert('RGB')
        cloth_img = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(cloth_img)
        cloth_img = self.transform(cloth_img)

        if self.sub_dir == "train_all":
            name = img_name.replace(self.sub_dir, 'bg_seg')
            bg_img = Image.open(name).convert('RGB')
            bg_img = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(bg_img)
            bg_img = self.transform(bg_img)

        if self.pose_mode == 'openpose':
            # load pose points
            # root_key = os.path.join(os.path.basename(os.path.dirname(img_name)), os.path.basename(img_name))
            # pose_pts = self.pose_dict[root_key]
            name = img_name.replace(self.sub_dir, 'pose')
            pose_map = Image.open(name).convert('RGB')
            pose_map = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(pose_map)
            pose_map = self.transform(pose_map)  # [-1,1]

            return img, cloth_img, masked_img, pose_map, bg_img #pose_pts#, parse_mask
        elif self.pose_mode == 'densepose':
            # load U map
            name = img_name.replace(self.sub_dir, 'densepose/u_map')
            u_map = Image.open(name).convert('RGB')
            u_map = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(u_map)
            u_map = self.transform(u_map)  # [-1,1]

            # load V map
            name = img_name.replace(self.sub_dir, 'densepose/v_map')
            v_map = Image.open(name).convert('RGB')
            v_map = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(v_map)
            v_map = self.transform(v_map)  # [-1,1]

            # load V map
            name = img_name.replace(self.sub_dir, 'densepose/seg_map')
            seg_map = Image.open(name).convert('RGB')
            seg_map = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(seg_map)
            seg_map = self.transform(seg_map)  # [-1,1]

            return img, cloth_img, masked_img, u_map, v_map, seg_map #, parse_mask
        else:
            raise ValueError("Unsupported pose mode")


    def __getitem__(self, index):
        im_name0, im_name1 = self.im_pairs[index]

        if self.pose_mode == "openpose":
            img0, _, masked_img0, pose_map0, bg_img0 = self.load_info(im_name0)
            _, cloth_img1, _, pose_map1, bg_img1 = self.load_info(im_name1)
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

class PRCC_Aug_Dataset_intra(PRCC_Aug_Dataset):
    def __init__(self, k_cloth, *args, **kwargs):
        super(PRCC_Aug_Dataset_intra, self).__init__(*args, **kwargs)

        self.sku_list = defaultdict(list)
        for root, _, files in os.walk(osp.join(self.root, 'sku')):
            if len(files) == 0:
                continue
            
            for file in files:
                if file.startswith('.'):
                    continue
                self.sku_list[root].append(os.path.join(root, file))
        
        self.im_pairs = []
        un_changed_train = open('/dockerdata/path/data/LTCC_ReID/info/cloth-unchange_id_train.txt','r')
        un_changed_train = un_changed_train.readlines()
        for rootname in self.img_dict.keys():
            rootsku = rootname.replace('train_all','sku')
            if len(self.sku_list[rootsku])<=2 or (rootsku.split('/')[-1]+'\n' in un_changed_train):
                continue
            for k in self.img_dict[rootname].keys():
                cloth_name = k[:2]
                diff_cloth = []
                for sku in self.sku_list[rootsku]:
                  if get_cloth_id(sku.split('/')[-1])!=cloth_name:
                    diff_cloth.append(sku)
                sampled_sku = random.sample(diff_cloth, min(k_cloth, len(diff_cloth)) )
                for img_name in self.img_dict[rootname][k]:
                    for cloth_name in sampled_sku:
                        self.im_pairs.append((img_name, cloth_name))

def is_diff_gender(id, sku_id):
  male = [0, 2, 10, 15, 18, 21, 22, 27, 34, 35, 36, 39, 43, 47, 48, 50, 70, 71, 85, 86, 87, 88, 89, 91,  92, 93, 94, 96, 97, 98, 100, 103, 109, 111, 115, 116, 122, 123, 124, 127, 128, 129, 131, 132, 133, 135, 136]
  if (id in male and sku_id in male) or (id not in male and sku_id not in male):
    return False
  else:
    return True

class PRCC_Aug_Dataset_v2(PRCC_Aug_Dataset):
    def __init__(self, k_cloth, *args, **kwargs):
        super(PRCC_Aug_Dataset_v2, self).__init__(*args, **kwargs)

        self.sku_list = []
        for root, _, files in os.walk(osp.join(self.root, 'cloth')):
            if len(files) == 0:
                continue
            for file in files:
                if file.startswith('.'):
                    continue
                if self.ratio_dict[file]<0.7:
                    continue
                self.sku_list.append(os.path.join(root, file))

        self.im_pairs = []
        for rootname in self.img_dict.keys():
            sampled_sku = []
            for _ in range(k_cloth):
                cloth_name = random.sample(self.sku_list, 1)[0]
                while (rootname.split('/')[-1] == cloth_name.split('/')[-2]): #or is_diff_gender(int(rootname.split('/')[-1]), int(cloth_name.split('/')[-2])):
                    cloth_name = random.sample(self.sku_list, 1)[0]
                sampled_sku.append(cloth_name)
            for k in self.img_dict[rootname].keys():
              for img_name in self.img_dict[rootname][k]:
                for cloth_name in sampled_sku:
                  self.im_pairs.append((img_name, cloth_name))
