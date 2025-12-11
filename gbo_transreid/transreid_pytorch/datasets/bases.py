from PIL import Image, ImageFile

from torch.utils.data import Dataset
import os.path as osp
import random
import torch
import logging
ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_image(img_path):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError("{} does not exist".format(img_path))
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            #if img_path.split('/')[-1][0]=='w':
              #img = img.crop((0,0,img.size[0],img.size[1]*0.8))
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    return img


class BaseDataset(object):
    """
    Base class of reid dataset
    """

    def get_imagedata_info(self, data):
        pids, cams, tracks = [], [], []

        for _,__, pid, camid, trackid in data:
            pids += [pid]
            cams += [camid]
            tracks += [trackid]
        pids = set(pids)
        cams = set(cams)
        tracks = set(tracks)
        num_pids = len(pids)
        num_cams = len(cams)
        num_imgs = len(data)
        num_views = len(tracks)
        return num_pids, num_imgs, num_cams, num_views

    def print_dataset_statistics(self):
        raise NotImplementedError
import numpy as np
import torchvision.transforms as T
class BaseImageDataset(BaseDataset):
    """
    Base class of image reid dataset
    """

    def print_dataset_statistics(self, train, query, gallery):
        num_train_pids, num_train_imgs, num_train_cams, num_train_views = self.get_imagedata_info(train)
        num_query_pids, num_query_imgs, num_query_cams, num_train_views = self.get_imagedata_info(query)
        num_gallery_pids, num_gallery_imgs, num_gallery_cams, num_train_views = self.get_imagedata_info(gallery)
        logger = logging.getLogger("transreid.check")
        logger.info("Dataset statistics:")
        logger.info("  ----------------------------------------")
        logger.info("  subset   | # ids | # images | # cameras")
        logger.info("  ----------------------------------------")
        logger.info("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_cams))
        logger.info("  query    | {:5d} | {:8d} | {:9d}".format(num_query_pids, num_query_imgs, num_query_cams))
        logger.info("  gallery  | {:5d} | {:8d} | {:9d}".format(num_gallery_pids, num_gallery_imgs, num_gallery_cams))
        logger.info("  ----------------------------------------")

class ImageDataset(Dataset):
    def __init__(self, dataset, transform=None, cfg=None):
        self.dataset = dataset
        self.transform = transform
        self.cfg = cfg
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, cloth_id, pid, camid, trackid = self.dataset[index]
        img = read_image(img_path)
        '''seg = None
        
        if seg_path is not None:
            # [128   0 128]=[ 0.0039, -1.0000,  0.0039]  [192   0   0]= [ 0.5059, -1.0000, -1.0000]
            #seg_path = '/dockerdata/path/data/prcc/whole/092/A_cropped_rgb001.png'
            seg = read_image(seg_path)
        else:
             seg = np.array(img)'''
        if self.transform is not None:
            img = self.transform(img)
            '''if seg_path is not None:
                t = T.Compose([
                    T.Resize(self.cfg.INPUT.SIZE_TRAIN, interpolation=0),
                    #T.ToTensor(),
                    #T.Normalize(mean=self.cfg.INPUT.PIXEL_MEAN, std=self.cfg.INPUT.PIXEL_STD)
                ])
                seg = np.array(t(seg))#.permute(1,2,0)'''
                
        #seg = np.array(img)
        #return img, seg, pid, camid, trackid, img_path, seg_path
        return img, pid, cloth_id, camid, trackid, img_path
