#coding=utf-8
import cv2
import torch
import torch.utils.data as data
import torchvision.transforms as transforms

from PIL import Image, ImageDraw
import json

import os.path as osp
import numpy as np


class CPDataset(data.Dataset):
    """
        Dataset for CP-VTON.
    """
    def __init__(self, dataroot, mode='train', image_size=(1024, 768), semantic_nc=13, unpaired=False):
        super(CPDataset, self).__init__()
        # base setting
        self.root = dataroot
        self.datamode = mode # train or test or self-defined
        self.data_list = f'sd_{mode}_pairs.txt'
        self.fine_height, self.fine_width = image_size
        self.unpaired = unpaired
        self.semantic_nc = semantic_nc
        self.data_path = osp.join(dataroot, mode)
        self.transform = transforms.Compose([  \
                transforms.ToTensor(),   \
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        # load data list
        im_names = []
        c_names = []
        with open(osp.join(dataroot, self.data_list), 'r') as f:
            for line in f.readlines():
                im_name, c_name = line.strip().split()
                im_names.append(im_name)
                c_names.append(c_name)

        self.im_names = im_names
        self.c_names = dict()
        self.c_names['paired'] = im_names
        self.c_names['unpaired'] = c_names

    def name(self):
        return "CPDataset"
    

    def __getitem__(self, index):
        im_name = self.im_names[index]
        im_name = 'image/' + im_name
        c_name = {}
        c = {}
        cm = {}
        for key in ['unpaired' if self.unpaired else 'paired']:
            c_name[key] = self.c_names[key][index]
            c[key] = Image.open(osp.join(self.data_path, 'cloth', c_name[key])).convert('RGB')
            c[key] = transforms.Resize(self.fine_width, interpolation=2)(c[key])
            c[key] = self.transform(c[key])


            cm[key] = Image.open(osp.join(self.data_path, 'cloth-mask', c_name[key]))
            cm[key] = transforms.Resize(self.fine_width, interpolation=0)(cm[key])
            cm_array = np.array(cm[key])
            cm_array = (cm_array >= 128).astype(np.float32)
            cm[key] = torch.from_numpy(cm_array)  # [0,1]
            cm[key].unsqueeze_(0)

            cm_img = cm[key]
            c_img = c[key]

        # person image
        im_pil_big = Image.open(osp.join(self.data_path, im_name))
        im_pil = transforms.Resize(self.fine_width, interpolation=2)(im_pil_big)
        im = self.transform(im_pil)

        # load parsing image
        parse_name = im_name.replace('image', 'image-parse-v3').replace('.jpg', '.png')
        image_parse_agnostic = Image.open(osp.join(self.data_path, parse_name.replace('image-parse-v3', 'image-parse-agnostic-v3.2')))
        image_parse_agnostic = transforms.Resize(self.fine_width, interpolation=0)(image_parse_agnostic)
        mask = np.array(image_parse_agnostic)
        mask = np.expand_dims(mask, axis=0)
        mask = np.where(mask > 0, 1., 0.)
        kernel_size = int(5 * (self.fine_width / 256))
        mask = cv2.erode(mask, kernel=np.ones((kernel_size, kernel_size)), iterations=1)

        # load pose points
        pose_name = im_name.replace('image', 'openpose_img').replace('.jpg', '_rendered.png')
        pose_map = Image.open(osp.join(self.data_path, pose_name))
        pose_map = transforms.Resize(self.fine_width, interpolation=2)(pose_map)
        pose_map = self.transform(pose_map)  # [-1,1]

        # load densepose
        densepose_name = im_name.replace('image', 'image-densepose')
        densepose_map = Image.open(osp.join(self.data_path, densepose_name))
        densepose_map = transforms.Resize(self.fine_width, interpolation=2)(densepose_map)
        densepose_map = self.transform(densepose_map)  # [-1,1]

        # load person-cloth-points
        person_cloth_points_name = im_name.replace('image', 'person-cloth-points-line')
        person_cloth_points = Image.open(osp.join(self.data_path, person_cloth_points_name))
        person_cloth_points = transforms.Resize(self.fine_width, interpolation=2)(person_cloth_points)
        person_cloth_points = self.transform(person_cloth_points)  # [-1,1]

        # load sku-cloth-points
        sku_cloth_points_name = im_name.replace('image', 'sku-points-line')
        sku_cloth_points = Image.open(osp.join(self.data_path, sku_cloth_points_name))
        sku_cloth_points = transforms.Resize(self.fine_width, interpolation=2)(sku_cloth_points)
        sku_cloth_points = self.transform(sku_cloth_points)  # [-1,1]


        result = {
            'c_name':   c_name,     # for visualization
            'im_name':  im_name,    # for visualization or ground truth

            # intput 1 (cloth)
            'masked_sku':    c_img * cm_img,          # for input
            'sku_mask':     cm_img,   # for input\
            'sku_cloth_points':     sku_cloth_points,

            # intput 2 (segnet)
            'jpg': im,  # for visualization
            'mask': mask, # keep mask
            'masked_image': im * mask,
            'densepose': densepose_map,
            'pose': pose_map,       # for conditioning
            'person_cloth_points': person_cloth_points
            }

        return result

    def __len__(self):
        return len(self.im_names)
