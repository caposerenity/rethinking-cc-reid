import json
import glob
import cv2
import numpy as np

from torch.utils.data import Dataset


class MyDataset(Dataset):
    def __init__(self, size=(512, 512)):
        self.data = glob.glob('dataset/zalando-hd-resize/train/image/*')
        self.size = size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        image_path = self.data[idx]
        target = cv2.imread(image_path)
        target = cv2.resize(target, self.size)

        source_image = target.copy()
        mask_path = image_path.replace('image', 'image-cloth-seg').replace('jpg', 'png')
        mask = cv2.imread(mask_path)
        mask = cv2.resize(mask, self.size)
        #mask = mask[:, :, :1]

        masked_image = np.where(mask == 255, source_image, 0)

        pose_path = image_path.replace('image', 'openpose-sd').replace('jpg', 'png')
        pose_img = cv2.imread(pose_path)
        pose_img = cv2.resize(pose_img, self.size)

        prompt = 'a professional, detailed, high-quality image'

        # Do not forget that OpenCV read images in BGR order.
        masked_image = cv2.cvtColor(masked_image, cv2.COLOR_BGR2RGB)
        pose_img = cv2.cvtColor(pose_img, cv2.COLOR_BGR2RGB)
        control = np.concatenate([masked_image, pose_img], axis=-1)

        target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)

        # Normalize source images to [0, 1].
        control = control.astype(np.float32) / 255.0

        # Normalize target images to [-1, 1].
        target = (target.astype(np.float32) / 127.5) - 1.0

        H, W, _ = mask.shape
        #print('dataset mask', mask.shape)
        mask_latent = cv2.resize(mask, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        mask_latent = mask_latent / 255.
        #print('dataset mask_latent', mask_latent.shape)

        return dict(jpg=target, txt=prompt, hint=control, mask=mask_latent[:, :, :1])
