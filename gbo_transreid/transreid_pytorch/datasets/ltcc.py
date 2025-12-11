import os
import re
import glob
import random
import math
import logging
import numpy as np
import os.path as osp
from .bases import BaseImageDataset


class LTCC(BaseImageDataset):
    """ LTCC

    Reference:
        Qian et al. Long-Term Cloth-Changing Person Re-identification. arXiv:2005.12633, 2020.

    URL: https://naiq.github.io/LTCC_Perosn_ReID.html#
    """
    dataset_dir = 'LTCC_ReID'
    def __init__(self, root='data', **kwargs):
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'merged')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'test')

        train,cc_train, num_train_pids, num_train_imgs, num_train_clothes, pid2clothes = \
            self._process_dir_train(self.train_dir)
        query, gallery, num_test_pids, num_query_imgs, num_gallery_imgs, num_test_clothes = \
            self._process_dir_test(self.query_dir, self.gallery_dir)
        num_total_pids = num_train_pids + num_test_pids
        num_total_imgs = num_train_imgs + num_query_imgs + num_gallery_imgs
        num_test_imgs = num_query_imgs + num_gallery_imgs 
        num_total_clothes = num_train_clothes + num_test_clothes

        logger = logging.getLogger('transreid.dataset')
        logger.info("=> LTCC loaded")
        logger.info("Dataset statistics:")
        logger.info("  ----------------------------------------")
        logger.info("  subset   | # ids | # images | # clothes")
        logger.info("  ----------------------------------------")
        logger.info("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_clothes))
        logger.info("  test     | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_test_clothes))
        logger.info("  query    | {:5d} | {:8d} |".format(num_test_pids, num_query_imgs))
        logger.info("  gallery  | {:5d} | {:8d} |".format(num_test_pids, num_gallery_imgs))
        logger.info("  ----------------------------------------")
        logger.info("  total    | {:5d} | {:8d} | {:9d}".format(num_total_pids, num_total_imgs, num_total_clothes))
        logger.info("  ----------------------------------------")

        self.train = train
        self.cc_train = cc_train
        self.query = query
        self.gallery = gallery
        self.print_dataset_statistics(train, query, gallery)
         
        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

        self.num_train_pids = num_train_pids
        self.num_train_clothes = num_train_clothes
        self.pid2clothes = pid2clothes

    def is_diff_gender(self, id, sku_id):
      male = [0, 2, 10, 15, 18, 21, 22, 27, 34, 35, 36, 39, 43, 47, 48, 50, 70, 71, 85, 86, 87, 88, 89, 91,  92, 93, 94, 96, 97, 98, 100, 103, 109, 111, 115, 116, 122, 123, 124, 127, 128, 129, 131, 132, 133, 135, 136]
      if (id in male and sku_id in male) or (id not in male and sku_id not in male):
        return False
      else:
        return True

    def _process_dir_train(self, dir_path):
        pdirs = glob.glob(osp.join(dir_path, '*'))
        pdirs.sort()
        pid_container = set()
        clothes_container = set()
        pattern1 = re.compile(r'(\d+)_(\d+)_c(\d+)')
        pattern2 = re.compile(r'(\w+)_c')
        
        for pdir in pdirs:
            img_paths = glob.glob(osp.join(pdir, '*.png'))
            img_paths.sort()
            for img_path in img_paths:
                filename = osp.basename(img_path)
                if filename[0]=='w':
                    pid = int(filename[14:17])
                    #pid = int(filename.split('_')[2])
                    clothes_id = filename[4:10]
                    if clothes_id[-1]=='_':
                      clothes_id=clothes_id[:-1]
                else:
                    pid, _, camid = map(int, pattern1.search(img_path).groups())
                    clothes_id = pattern2.search(img_path).group(1)
                pid_container.add(pid)
                clothes_container.add(clothes_id)
                
        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid:label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes_id:label for label, clothes_id in enumerate(clothes_container)}

        num_pids = len(pid_container)
        num_clothes = len(clothes_container)
        sim_ratio = open('ratio.list','r')
        sim_ratio = sim_ratio.readlines()
        pose_info = open('/dockerdata/path/data/LTCC_ReID/train_tryon/sku.list', 'r')
        pose_dict = {}
        for line in pose_info:
          path, score, pose_class, mask_ratio = line.strip().split(" ")
          pose_dict[path.split('/')[-1]] = float(score)
        un_changed_train = open('/dockerdata/path/data/LTCC_ReID/info/cloth-unchange_id_train.txt','r')
        un_changed_train = un_changed_train.readlines()
        dataset = []
        cc_dataset = []
        pid2clothes = np.zeros((num_pids, num_clothes))
        for pdir in pdirs:
            #if (pdir.split('/')[-1]+'\n') in un_changed_train or (pdir.split('/')[-1]) in un_changed_train:
            #  continue
            img_paths = glob.glob(osp.join(pdir, '*.png'))
            img_paths.sort()
            #random.shuffle(img_paths)
            id_instance_cnt = 0
            cloth_type = set()
            for img_path in img_paths:
                filename = osp.basename(img_path)
                #if len(cloth_type)>10:
                #  continue
                if filename[0]=='w':
                    #if len(cloth_type)>15:
                    #  continue
                    #if pose_dict[filename[14:]]!=0:
                    #  continue
                    #if filename+'\n' not in sim_ratio:
                    #  continue
                    #if img_path.split('/')[-2]+'\n' not in un_changed_train:
                    #  continue
                    #if self.is_diff_gender(int(filename[14:17]), int(filename[4:7])):
                    #  continue
                    #if pose_dict[filename[14:]]<0.92:
                    #  continue

                    pid = int(filename[14:17])
                    #pid = int(filename.split('_')[2])
                    clothes = filename[4:10]
                    if clothes[-1]=='_':
                      clothes=clothes[:-1]
                    cloth_type.add(clothes)
                    camid = int(filename.split('_')[-2][1:])
                else:
                    pid, _, camid = map(int, pattern1.search(img_path).groups())
                    clothes = pattern2.search(img_path).group(1)
                #cloth_type.add(clothes)
                camid -= 1 # index starts from 0
                pid = pid2label[pid]
                clothes_id = clothes2label[clothes]
                if filename[0]!='w': #or pdir.split('/')[-1]==filename[4:7]:
                #if (pdir.split('/')[-1]+'\n') in un_changed_train or (pdir.split('/')[-1]) in un_changed_train:
                  dataset.append((img_path, clothes_id, pid, camid, 1))
                else:
                  cc_dataset.append((img_path, clothes_id, pid, camid, 1))
                id_instance_cnt+=1
                pid2clothes[pid, clothes_id] = 1
            print(len(cloth_type))
        num_imgs = len(dataset)+len(cc_dataset)
        cc_dataset.extend(dataset)
        
        return dataset, cc_dataset, num_pids, num_imgs, num_clothes, pid2clothes

    def _process_dir_test(self, query_path, gallery_path):
        query_img_paths = glob.glob(osp.join(query_path, '*.png'))
        gallery_img_paths = glob.glob(osp.join(gallery_path, '*.png'))
        query_img_paths.sort()
        gallery_img_paths.sort()
        pattern1 = re.compile(r'(\d+)_(\d+)_c(\d+)')
        pattern2 = re.compile(r'(\w+)_c')

        pid_container = set()
        clothes_container = set()
        for img_path in query_img_paths:
            pid, _, _ = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            pid_container.add(pid)
            clothes_container.add(clothes_id)
        for img_path in gallery_img_paths:
            pid, _, _ = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            pid_container.add(pid)
            clothes_container.add(clothes_id)
        pid_container = sorted(pid_container)
        clothes_container = sorted(clothes_container)
        pid2label = {pid:label for label, pid in enumerate(pid_container)}
        clothes2label = {clothes_id:label for label, clothes_id in enumerate(clothes_container)}

        num_pids = len(pid_container)
        num_clothes = len(clothes_container)

        query_dataset = []
        gallery_dataset = []
        for img_path in query_img_paths:
            pid, _, camid = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            camid -= 1 # index starts from 0
            clothes_id = clothes2label[clothes_id]
            query_dataset.append((img_path, clothes_id, pid, camid, 1))

        for img_path in gallery_img_paths:
            pid, _, camid = map(int, pattern1.search(img_path).groups())
            clothes_id = pattern2.search(img_path).group(1)
            camid -= 1 # index starts from 0
            clothes_id = clothes2label[clothes_id]
            gallery_dataset.append((img_path, clothes_id, pid, camid, 1))
        
        num_imgs_query = len(query_dataset)
        num_imgs_gallery = len(gallery_dataset)

        return query_dataset, gallery_dataset, num_pids, num_imgs_query, num_imgs_gallery, num_clothes

