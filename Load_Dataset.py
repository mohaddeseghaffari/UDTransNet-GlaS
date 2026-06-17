import numpy as np
import torch
import random
import h5py
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as F
from typing import Callable
import os
import cv2
from scipy import ndimage

def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label

def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label

class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        img, lbl = sample['image'], sample['label']

        # Convert to PIL images
        img, lbl = F.to_pil_image(img), F.to_pil_image(lbl)
        width, height = img.size

        #Random augmentation
        rnd_val = random.random()
        if rnd_val > 0.5:
            img, lbl = random_rot_flip(img, lbl)
        elif rnd_val < 0.5:
            img, lbl = random_rotate(img, lbl)

        #  Resize to target size
        if (width, height) != tuple(self.output_size):
            scale_x = self.output_size[0] / width
            scale_y = self.output_size[1] / height
            img = zoom(img, (scale_x, scale_y), order=3)    # cubic interpolation
            lbl = zoom(lbl, (scale_x, scale_y), order=0)    # nearest for label

        # Convert to tensor 
        img_tensor = F.to_tensor(img)
        lbl_tensor = to_long_tensor(lbl)

        return {'image': img_tensor, 'label': lbl_tensor}

class ValGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        img, lbl = sample['image'], sample['label']

        # Convert to PIL images
        img, lbl = F.to_pil_image(img), F.to_pil_image(lbl)
        width, height = img.size

        # Resize if needed
        if (width, height) != tuple(self.output_size):
            scale_x = self.output_size[0] / width
            scale_y = self.output_size[1] / height
            img = zoom(img, (scale_x, scale_y), order=3)
            lbl = zoom(lbl, (scale_x, scale_y), order=0)

        # Convert to tensor
        img_tensor = F.to_tensor(img)
        lbl_tensor = to_long_tensor(lbl)

        return {'image': img_tensor, 'label': lbl_tensor}

def to_long_tensor(pil_img):

    np_img = np.array(pil_img, dtype=np.uint8)
    tensor = torch.from_numpy(np_img).long()
    return tensor

def correct_dims(*images):
    corr_images = []
    # print(images)
    for img in images:
        if len(img.shape) == 2:
            corr_images.append(np.expand_dims(img, axis=2))
        else:
            corr_images.append(img)

    if len(corr_images) == 1:
        return corr_images[0]
    else:
        return corr_images

class ImageToImage2D_kfold(Dataset):

    def __init__(
        self,
        dataset_path: str,
        joint_transform: Callable = None,
        one_hot_mask: bool = False,
        image_size: int = 224,
        filelists: list = None,
        task_name: str = None,
        split: str = 'train'
    ):
        super().__init__()

        self.dataset_path = dataset_path
        self.image_size = image_size

        self.one_hot_mask = one_hot_mask
        self.task_name = task_name
        self.split = split

        self.input_dir  = os.path.join(dataset_path, 'img')
        self.output_dir = os.path.join(dataset_path, 'labelcol')

        # Get list of image filenames (filtered by filelists)
        all_images = os.listdir(self.input_dir)
        if filelists is not None:
            self.images_list = [img_name for img_name in all_images if img_name in filelists]
        else:
            self.images_list = all_images

        # Joint transform: either user-provided or default (ToTensor)
        if joint_transform:
            self.joint_transform = joint_transform
        else:
            to_tensor = T.ToTensor()
            self.joint_transform = lambda sample: {
                'image': to_tensor(sample['image']),
                'label': to_tensor(sample['label'])
            }

    def __len__(self):
        return len(self.images_list)

    def __getitem__(self, idx):
        img_name = self.images_list[idx]

        # ---------------- Load image and mask ----------------
        img_path  = os.path.join(self.input_dir, img_name)
        mask_path = os.path.join(self.output_dir, img_name.rsplit('.', 1)[0] + '.png')

        image = cv2.imread(img_path)  # BGR uint8
        mask  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        #  Resize 
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask  = cv2.resize(mask,  (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        #  Binary mask
        mask[mask <= 0] = 0
        mask[mask >  0] = 1

        #  Correct dimensions 
        image, mask = correct_dims(image, mask)  # custom function to ensure channel ordering

        sample = {'image': image, 'label': mask}

        #  Apply joint transform 
        if self.joint_transform:
            sample = self.joint_transform(sample)

        return sample, img_name