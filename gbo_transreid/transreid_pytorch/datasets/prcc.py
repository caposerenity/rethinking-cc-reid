# encoding: utf-8

import glob
import numpy as np
import re
import os
import os.path as osp
import random
from .bases import BaseImageDataset
from collections import defaultdict
import pickle
class PRCC(BaseImageDataset):
    dataset_dir = 'prcc/rgb'

    def __init__(self, root='', verbose=True, pid_begin = 0, **kwargs):
        super(PRCC, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'train')#'aug_prcc_bg_1024seg_k5_augnew')
        self.test_dir = osp.join(self.dataset_dir, 'test')

        train, cc_dataset, num_train_pids, num_train_imgs, num_train_clothes, pid2clothes = \
            self._process_dir_train(self.train_dir, cc_aug=False)

        query_same, query_diff, gallery, num_test_pids, \
            num_query_imgs_same, num_query_imgs_diff, num_gallery_imgs, \
            num_test_clothes, gallery_idx = self._process_dir_test(self.test_dir)

        self.train = train
        self.cc_train = cc_dataset
        self.query_same = query_same
        self.query = query_same
        self.gallery = gallery
        self.print_dataset_statistics(train, query_diff, gallery)

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _process_dir_train(self, dir_path, cc_aug=False):
        pdirs = glob.glob(osp.join(dir_path, '*'))
        pdirs.sort()

        pid_container = set()
        clothes_container = set()
        for pdir in pdirs:
            pid = int(osp.basename(pdir))
            pid_container.add(pid)
            img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
            for img_dir in img_dirs:
                cam = osp.basename(img_dir)[0] # 'A' or 'B' or 'C'
                wear_cloth = osp.basename(pdir)
                if cam in ['w']:
                    #continue
                    wear_cloth = osp.basename(img_dir)[4:7]
                    cam = osp.basename(img_dir)[8]
                if cam in ['A', 'B']:
                    clothes_container.add(wear_cloth)
                else:
                    clothes_container.add(wear_cloth+cam)
        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid:label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes_id:label for label, clothes_id in enumerate(clothes_container)}
        
        cam2label = {'A': 0, 'B': 1, 'C': 2}

        num_pids = len(pid_container)
        num_clothes = len(clothes_container)

        dataset = []
        cc_dataset = []
        pid2clothes = np.zeros((num_pids, num_clothes))
        for pdir in pdirs:
            pid = int(osp.basename(pdir))
            img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
            cc_case = False
            for img_dir in img_dirs:
                cam = osp.basename(img_dir)[0] # 'A' or 'B' or 'C'
                wear_cloth = osp.basename(pdir)
                if cam in ['w']:
                    #continue
                    wear_cloth = osp.basename(img_dir)[4:7]
                    cam = osp.basename(img_dir)[8]
                    if int(wear_cloth)!=pid:
                      cc_case = True
                label = pid2label[pid]
                camid = cam2label[cam]
                if cam in ['A', 'B']:
                    clothes_id = clothes2label[wear_cloth]
                else:
                    clothes_id = clothes2label[wear_cloth+cam]
                seg_path=None
                '''if osp.basename(img_dir)[0] not in ['w']:
                    seg_path = img_dir.split('.')[0]+'.png'
                    seg_path = seg_path.replace('rgb/aug_prcc_bg_1024seg_k5_augnew', 'whole')'''

                if cc_case: #or cam=='C':
                    cc_dataset.append((img_dir,clothes_id, label, camid, 1))
                else:
                    dataset.append((img_dir,clothes_id, label, camid, 1))
                pid2clothes[label, clothes_id] = 1            
        #cc_dataset.extend(dataset)
        num_imgs = len(cc_dataset)+len(dataset)
         
        return dataset, dataset, num_pids, num_imgs, num_clothes, pid2clothes

    def _process_dir_test(self, test_path):
        pdirs = glob.glob(osp.join(test_path, '*'))
        pdirs.sort()

        pid_container = set()
        for pdir in glob.glob(osp.join(test_path, 'A', '*')):
            pid = int(osp.basename(pdir))
            pid_container.add(pid)
        pid_container = sorted(pid_container)
        pid2label = {pid:label for label, pid in enumerate(pid_container)}
        cam2label = {'A': 0, 'B': 1, 'C': 2}

        num_pids = len(pid_container)
        num_clothes = num_pids * 2

        query_dataset_same_clothes = []
        query_dataset_diff_clothes = []
        gallery_dataset = []
        for cam in ['A', 'B', 'C']:
            pdirs = glob.glob(osp.join(test_path, cam, '*'))
            for pdir in pdirs:
                pid = int(osp.basename(pdir))
                img_dirs = glob.glob(osp.join(pdir, '*.jpg'))
                for img_dir in img_dirs:
                    # pid = pid2label[pid]
                    camid = cam2label[cam]
                    if cam == 'A':
                        clothes_id = pid2label[pid] * 2
                        gallery_dataset.append((img_dir,1, pid, camid, 1))
                    elif cam == 'B':
                        clothes_id = pid2label[pid] * 2
                        query_dataset_same_clothes.append((img_dir, 1, pid, camid, 1))
                    else:
                        clothes_id = pid2label[pid] * 2 + 1
                        query_dataset_diff_clothes.append((img_dir,1, pid, camid, 1))

        pid2imgidx = {}
        for idx, (img_dir,_, pid, camid, clothes_id) in enumerate(gallery_dataset):
            if pid not in pid2imgidx:
                pid2imgidx[pid] = []
            pid2imgidx[pid].append(idx)

        # get 10 gallery index to perform single-shot test
        gallery_idx = {}
        random.seed(3)
        for idx in range(0, 10):
            gallery_idx[idx] = []
            for pid in pid2imgidx:
                gallery_idx[idx].append(random.choice(pid2imgidx[pid]))
                 
        num_imgs_query_same = len(query_dataset_same_clothes)
        num_imgs_query_diff = len(query_dataset_diff_clothes)
        num_imgs_gallery = len(gallery_dataset)

        return query_dataset_same_clothes, query_dataset_diff_clothes, gallery_dataset, \
               num_pids, num_imgs_query_same, num_imgs_query_diff, num_imgs_gallery, \
               num_clothes, gallery_idx

