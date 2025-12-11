#coding=utf-8
import sys
sys.path.insert(0, '../')

import glob
import os
from tqdm import tqdm
import cv2

from annotator.openpose import OpenposeDetector

processor = OpenposeDetector()

image_dir = '/dockerdata/path/projects/HR-VITON-main/data/zalando-hd-resize/train/image'
result_dir = "/dockerdata/path/projects/HR-VITON-main/data/zalando-hd-resize/train/openpose-w-hand"

os.makedirs(result_dir, exist_ok=True)

images_list = sorted(os.listdir(image_dir))
#pbar = tqdm(total=len(images_list))
for image_name in tqdm(images_list):
    img = cv2.imread(os.path.join(image_dir, image_name))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    result = processor(img, face=False, hand=False)
    cv2.imwrite(os.path.join(result_dir, image_name[:-3] + "png"), result)

