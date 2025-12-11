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

class PRCC_Dataset(data.Dataset):
    """
        Dataset for CP-VTON.
    """
    def __init__(self, dataroot, mode='train', image_size=(256, 128), semantic_nc=13, unpaired=False, n_pairs=1, pose='openpose', ori_img=False, use_default_transform=True):
        super(PRCC_Dataset, self).__init__()
        # base setting
        self.root = dataroot
        self.datamode = mode # train or test or self-defined
        self.image_size = image_size
        self.fine_height, self.fine_width = image_size
        self.unpaired = unpaired
        self.semantic_nc = semantic_nc
        self.data_path = osp.join(dataroot, mode)
        self.use_default_transform = use_default_transform
        self.sku_dict = {}
        self.clothes = set()
        self.remove_list = open('/dockerdata/path/data/LTCC_ReID/train_tryon/remove.list', 'r').readlines()

        for line in open(os.path.join(self.root, "sku.list")):
            # path, pose_score, int_score = line.strip().split(" ")
            path, score, pose_class, mask_ratio = line.strip().split(" ")
            if not os.path.exists(path.replace('train_all', 'cloth')):
                continue
            rootname, filename = os.path.dirname(path), os.path.basename(path)
            
            #rootname = rootname.replace('train_all', 'images')
            if rootname not in self.sku_dict:
                self.sku_dict[rootname] = defaultdict(list)
            #if float(score) >= 0.99 and float(int_score) >= 0.35:
            if filename+'\n' not in self.remove_list:
                cloth_cam_id = get_cloth_cam_id(filename) #000_1_c2_001004
                self.clothes.add(filename[0:4]+cloth_cam_id)
                self.sku_dict[rootname][cloth_cam_id].append(filename)

        self.clothes = list(self.clothes)
        temp_dict = {}
        for idx, cloth in enumerate(self.clothes):
            temp_dict[cloth] = idx
        self.clothes = temp_dict
        print(len(self.clothes.keys()))
        # self.pose_dict = {}
        # for line in open(os.path.join(self.root, "all_pose.pts")):
        #     splits = line.strip().split(" ")
        #     path = splits[0]
        #     pts = splits[1:]
        #     rootname, filename = os.path.basename(os.path.dirname(path)), os.path.basename(path)
        #     self.pose_dict[os.path.join(rootname, filename)] = np.array(pts).astype(np.float32).reshape(-1, 2)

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
        for root, _, files in os.walk(osp.join(self.root, self.sub_dir)):
            if root not in self.sku_dict:
                continue
            all_files[root] = defaultdict(list)
            for filename in files:
                if filename+'\n' not in self.remove_list:
                    cloth_cam_id = get_cloth_cam_id(filename)
                    all_files[root][cloth_cam_id].append(filename)

            pose_sku_list = self.sku_dict[root]
            for cloth_cam_id in all_files[root].keys():
                sample_sku_num = min(self.n_pairs, len(pose_sku_list[cloth_cam_id]))
                for file in all_files[root][cloth_cam_id]:
                    skus = random.sample(pose_sku_list[cloth_cam_id], sample_sku_num)
                    for idx, sku in enumerate(skus):
                        file0 = osp.join(root, file) 
                        file1 = osp.join(root, sku)
                        self.im_pairs.append((file0, file1))
            #print(len(self.im_pairs))
            
            '''A_files = []
            B_files = []
            C_files = []
            for filename in files:
                if filename.startswith('A'):
                    A_files.append(filename)
                elif filename.startswith('B'):
                    B_files.append(filename)
                else:
                    C_files.append(filename)

            pose_sku_list = self.sku_dict[root]
            if len(pose_sku_list[0]) >= self.n_pairs:
                for file in A_files:
                    file0 = osp.join(root, file)
                    file1 = osp.join(root, random.sample(pose_sku_list[0], 1)[0])
                    self.im_pairs.append((file0, file1))

            if len(pose_sku_list[1]) >= self.n_pairs:
                for file in B_files:
                    file0 = osp.join(root, file)
                    file1 = osp.join(root, random.sample(pose_sku_list[1], 1)[0])
                    self.im_pairs.append((file0, file1))

            if len(pose_sku_list[2]) >= self.n_pairs:
                for file in C_files:
                    file0 = osp.join(root, file)
                    file1 = osp.join(root, random.sample(pose_sku_list[2], 1)[0])
                    self.im_pairs.append((file0, file1))'''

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
        img = Image.open(img_name).convert('RGB')
        img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(img)
        # img = self.transform(img)
        img_list.append(img)

        # w/ cloth images
        name = img_name.replace(self.sub_dir, 'cloth')
        cloth_img = Image.open(name).convert('RGB')
        cloth_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(cloth_img)
        img_list.append(cloth_img)

        # w/o cloth images
        name = img_name.replace(self.sub_dir, 'head_masked')
        masked_img = Image.open(name).convert('RGB')
        masked_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(masked_img)
        # masked_img = self.transform(masked_img)
        img_list.append(masked_img)

        if self.pose_mode == 'openpose':
            # load pose points
            # root_key = os.path.join(os.path.basename(os.path.dirname(img_name)), os.path.basename(img_name))
            # pose_pts = self.pose_dict[root_key]
            name = img_name.replace(self.sub_dir, 'pose')
            pose_map = Image.open(name).convert('RGB')
            pose_map = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(pose_map)
            # pose_map = self.transform(pose_map)  # [-1,1]
            img_list.append(pose_map)

        if self.sub_dir == "train_all":
            name = img_name.replace(self.sub_dir, 'bg_seg')
            bg_img = Image.open(name).convert('RGB')
            bg_img = transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BILINEAR)(bg_img)
            # bg_img = self.transform(bg_img)
            img_list.append(bg_img)

        img_list = self.transform(img_list)

        return img_list #img, cloth_img, masked_img, pose_map, bg_img #pose_pts#, parse_mask

            
        # elif self.pose_mode == 'densepose':
        #     # load U map
        #     name = img_name.replace(self.sub_dir, 'densepose/u_map')
        #     u_map = Image.open(name).convert('RGB')
        #     u_map = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(u_map)
        #     u_map = self.transform(u_map)  # [-1,1]

        #     # load V map
        #     name = img_name.replace(self.sub_dir, 'densepose/v_map')
        #     v_map = Image.open(name).convert('RGB')
        #     v_map = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(v_map)
        #     v_map = self.transform(v_map)  # [-1,1]

        #     # load V map
        #     name = img_name.replace(self.sub_dir, 'densepose/seg_map')
        #     seg_map = Image.open(name).convert('RGB')
        #     seg_map = transforms.Resize(self.fine_width, interpolation=transforms.InterpolationMode.BILINEAR)(seg_map)
        #     seg_map = self.transform(seg_map)  # [-1,1]

        #     return img, cloth_img, masked_img, u_map, v_map, seg_map #, parse_mask
        # else:
        #     raise ValueError("Unsupported pose mode")
    
        # load parsing image
        # image_parse = Image.open(osp.join(self.data_path, 'parsing', img_name))
        # image_parse = transforms.Resize(self.fine_width, interpolation=0)(image_parse)
        # parse_mask = np.array(image_parse)
        # parse_mask = np.expand_dims(parse_mask, axis=0)
        # parse_mask = np.where(parse_mask > 0, 1., 0.)
        # kernel_size = int(5 * (self.fine_width / 256))
        # parse_mask = cv2.erode(parse_mask, kernel=np.ones((kernel_size, kernel_size)), iterations=1)


    def __getitem__(self, index):
        im_name0, im_name1 = self.im_pairs[index]

        if self.pose_mode == "openpose":
            img0, _, masked_img0, pose_map0, bg_img0 = self.load_info(im_name0) #, bg_img0 
            _, cloth_img1, _, pose_map1, _ = self.load_info(im_name1) #, _
            # print(u_map0.shape, v_map0.shape, seg_map0.shape)
            cloth_cam_id = get_cloth_cam_id(im_name0.split('/')[-1]) #000_1_c2_001004
            cloth_id = torch.tensor(self.clothes[im_name0.split('/')[-1][0:4]+cloth_cam_id])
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
                'cloth_id': cloth_id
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
    
class LTCC_Dataset(PRCC_Dataset):
    def reshuffle_pairs(self):
        print('Reshuffling pairs assignment...')
        im_path = osp.join(self.root, 'images')
        im_dict = defaultdict(list)
        for filename in os.listdir(im_path):
            splits = filename.split('_')
            cloth_cam = '_'.join(splits[:3])
            im_dict[cloth_cam].append(osp.join(im_path, filename))
        
        self.im_pairs = []
        for cloth_cam, files in im_dict.items():
            cloth_files = random.sample(files, min(self.n_pairs, len(files)))
            for file in files:
                pairs = [(file, c_file) for c_file in cloth_files]
                self.im_pairs.extend(pairs)


    def name(self):
        return "LTCC_Dataset"
