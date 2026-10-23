import os
import random
import json

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils import data
from torchvision import transforms

from utils.sampler import TwoStreamBatchSampler
from utils.paths import data_path

ImageFile.LOAD_TRUNCATED_IMAGES = True


ISIC_SPLITS = {
    'train': {
        'root_subdir': 'Training_Data',
        'image_dir': 'ISIC-2017_Training_Data',
        'mask_dir': 'ISIC-2017_Training_Part1_GroundTruth',
        'mask_suffix': '_segmentation.png',
    },
    'val': {
        'root_subdir': 'Validation_Data',
        'image_dir': 'ISIC-2017_Validation_Data',
        'mask_dir': 'ISIC-2017_Validation_Part1_GroundTruth',
        'mask_suffix': '_segmentation.png',
    },
    'test': {
        'root_subdir': 'Test_Data',
        'image_dir': 'ISIC-2017_Test_v2_Data',
        'mask_dir': 'ISIC-2017_Test_v2_Part1_GroundTruth',
        'mask_suffix': '_segmentation.png',
    },
}

TN3K_VAL_FOLD = 0
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')


def _resolve_split_root(base_root, split):
    cfg = ISIC_SPLITS[split]
    direct_image_dir = os.path.join(base_root, cfg['image_dir'])
    if os.path.isdir(direct_image_dir):
        return base_root

    nested_root = os.path.join(base_root, cfg['root_subdir'])
    nested_image_dir = os.path.join(nested_root, cfg['image_dir'])
    if os.path.isdir(nested_image_dir):
        return nested_root

    raise FileNotFoundError(
        f"Cannot find ISIC {split} image dir. Tried: {direct_image_dir} and {nested_image_dir}"
    )


class MyDataSet_seg(data.Dataset):
    def __init__(self, root_path, list_path=None, root_path_coarsemask=None,
                 crop_size=(224, 224), max_iters=None, label=True, fold=None, split='train',
                 augment=True):
        self.root_path = _resolve_split_root(root_path, split)
        self.root_path_coarsemask = root_path_coarsemask
        self.list_path = list_path
        self.crop_w, self.crop_h = crop_size
        self.label = label
        self.split = split
        self.augment = augment

        cfg = ISIC_SPLITS[split]
        image_dir = os.path.join(self.root_path, cfg['image_dir'])
        mask_dir = os.path.join(self.root_path, cfg['mask_dir'])
        image_names = sorted([
            name for name in os.listdir(image_dir)
            if name.lower().endswith(IMAGE_EXTENSIONS)
        ])

        self.files = []
        for image_name in image_names:
            stem = os.path.splitext(image_name)[0]
            image_path = os.path.join(image_dir, image_name)
            mask_path = os.path.join(mask_dir, stem + cfg['mask_suffix'])
            if os.path.exists(mask_path):
                self.files.append({'img': image_path, 'label': mask_path if self.label else image_path, 'name': stem})

        if max_iters is not None and self.files:
            self.files = self.files * int(np.ceil(float(max_iters) / len(self.files)))

        if not self.files:
            raise RuntimeError(f"No ISIC {split} image/mask pairs found under {self.root_path}")

        self.train_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])
        self.train_gt_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])

    def __len__(self):
        return len(self.files)

    def _random_center_crop_like_gs_mt(self, image, mask):
        if random.choice([0, 1]) != 0:
            return image, mask

        width, height = image.size
        center = [int(width / 2), int(height / 2)]
        crop_candidates = np.array(range(30, int(np.mean(center) / 2), 30))
        if len(crop_candidates) == 0:
            return image, mask

        crop_p = int(random.choice(crop_candidates))
        rectangle = (crop_p, crop_p, width - crop_p, height - crop_p)
        return image.crop(rectangle), mask.crop(rectangle)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        if self.augment:
            image, mask = self._random_center_crop_like_gs_mt(image, mask)

        image = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        mask = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)

        if self.augment:
            seed = np.random.randint(2147483647)
            random.seed(seed)
            torch.manual_seed(seed)
            image = self.train_augmentation(image)

            random.seed(seed)
            torch.manual_seed(seed)
            mask = self.train_gt_augmentation(mask)

        image = np.array(image).astype(np.float32) / 255.0
        image = image.transpose(2, 0, 1)
        mask = (np.array(mask) > 0).astype(np.float32)

        return image.copy(), mask.copy(), item['name']


class MyValDataSet_seg(MyDataSet_seg):
    def __init__(self, root_path, list_path=None, root_path_coarsemask=None, crop_size=(224, 224)):
        super().__init__(root_path, list_path, root_path_coarsemask, crop_size, split='val', augment=False)


class MyTestDataSet_seg(MyDataSet_seg):
    def __init__(self, root_path, list_path=None, root_path_coarsemask=None, crop_size=(224, 224), fold=None):
        super().__init__(root_path, list_path, root_path_coarsemask, crop_size, split='test', augment=False)
        if fold is not None:
            self.files = [
                item for index, item in enumerate(self.files)
                if index >= fold * 50 and index < (fold + 1) * 50
            ]

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        image0 = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        image0 = np.array(image0).astype(np.float32) / 255.0
        image0 = image0.transpose(2, 0, 1)

        image1 = image.resize((self.crop_w + 32, self.crop_h + 32), Image.BICUBIC)
        image1 = np.array(image1).astype(np.float32) / 255.0
        image1 = image1.transpose(2, 0, 1)

        image2 = image.resize((self.crop_w + 64, self.crop_h + 64), Image.BICUBIC)
        image2 = np.array(image2).astype(np.float32) / 255.0
        image2 = image2.transpose(2, 0, 1)

        mask0 = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)
        mask0 = (np.array(mask0) > 0).astype(np.float32)

        return image0.copy(), image1.copy(), image2.copy(), mask0.copy(), item['name']

class MyTestPH2DataSet_seg(data.Dataset):
    def __init__(self, root_path, root_path_coarsemask=None, crop_size=(224, 224), fold=None):
        self.root_path = root_path
        self.root_path_coarsemask = root_path_coarsemask
        self.crop_w, self.crop_h = crop_size

        images_dir = os.path.join(root_path, 'PH2Dataset_images')
        self.img_ids = sorted([
            name for name in os.listdir(images_dir)
            if os.path.isdir(os.path.join(images_dir, name))
        ])

        if fold is not None:
            fold_size = len(self.img_ids) // 5
            start_idx = fold * fold_size
            end_idx = (fold + 1) * fold_size if fold < 4 else len(self.img_ids)
            self.img_ids = self.img_ids[start_idx:end_idx]

        self.files = []
        for img_id in self.img_ids:
            img_dir = os.path.join(images_dir, img_id)
            image_path = os.path.join(img_dir, f'{img_id}_Dermoscopic_Image', f'{img_id}.bmp')
            mask_path = os.path.join(img_dir, f'{img_id}_lesion', f'{img_id}_lesion.bmp')
            if os.path.exists(image_path) and os.path.exists(mask_path):
                self.files.append({'img': image_path, 'label': mask_path, 'name': img_id})

        if not self.files:
            raise RuntimeError(f"No PH2 image/mask pairs found under {images_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        image0 = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        image0 = np.array(image0).astype(np.float32) / 255.0
        image0 = image0.transpose(2, 0, 1)

        image1 = image.resize((self.crop_w + 32, self.crop_h + 32), Image.BICUBIC)
        image1 = np.array(image1).astype(np.float32) / 255.0
        image1 = image1.transpose(2, 0, 1)

        image2 = image.resize((self.crop_w + 64, self.crop_h + 64), Image.BICUBIC)
        image2 = np.array(image2).astype(np.float32) / 255.0
        image2 = image2.transpose(2, 0, 1)

        mask0 = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)
        mask0 = (np.array(mask0) > 0).astype(np.float32)

        return image0.copy(), image1.copy(), image2.copy(), mask0.copy(), item['name']


class MyTestDDTIDataSet_seg(data.Dataset):
    def __init__(self, root_path, root_path_coarsemask=None, crop_size=(224, 224), fold=None):
        self.root_path = root_path
        self.root_path_coarsemask = root_path_coarsemask
        self.crop_w, self.crop_h = crop_size

        images_dir = os.path.join(root_path, 'p_image')
        masks_dir = os.path.join(root_path, 'p_mask')
        self.img_ids = sorted([
            name for name in os.listdir(images_dir)
            if name.lower().endswith(IMAGE_EXTENSIONS)
        ])

        if fold is not None:
            fold_size = len(self.img_ids) // 5
            start_idx = fold * fold_size
            end_idx = (fold + 1) * fold_size if fold < 4 else len(self.img_ids)
            self.img_ids = self.img_ids[start_idx:end_idx]

        self.files = []
        for img_id in self.img_ids:
            image_path = os.path.join(images_dir, img_id)
            mask_path = os.path.join(masks_dir, img_id)
            if os.path.exists(image_path) and os.path.exists(mask_path):
                self.files.append({'img': image_path, 'label': mask_path, 'name': os.path.splitext(img_id)[0]})

        if not self.files:
            raise RuntimeError(f"No DDTI image/mask pairs found under {root_path}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        image0 = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        image0 = np.array(image0).astype(np.float32) / 255.0
        image0 = image0.transpose(2, 0, 1)

        image1 = image.resize((self.crop_w + 32, self.crop_h + 32), Image.BICUBIC)
        image1 = np.array(image1).astype(np.float32) / 255.0
        image1 = image1.transpose(2, 0, 1)

        image2 = image.resize((self.crop_w + 64, self.crop_h + 64), Image.BICUBIC)
        image2 = np.array(image2).astype(np.float32) / 255.0
        image2 = image2.transpose(2, 0, 1)

        mask0 = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)
        mask0 = (np.array(mask0) > 0).astype(np.float32)

        return image0.copy(), image1.copy(), image2.copy(), mask0.copy(), item['name']


def _load_tn3k_fold(root_path, fold=TN3K_VAL_FOLD):
    fold_path = os.path.join(root_path, f'tn3k-trainval-fold{fold}.json')
    with open(fold_path, 'r', encoding='utf-8') as f:
        split = json.load(f)
    return split['train'], split['val']


def _tn3k_trainval_files(root_path, indices):
    image_dir = os.path.join(root_path, 'trainval-image')
    mask_dir = os.path.join(root_path, 'trainval-mask')
    image_names = sorted([
        name for name in os.listdir(image_dir)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    ])

    files = []
    for index in indices:
        image_name = image_names[int(index)]
        stem = os.path.splitext(image_name)[0]
        image_path = os.path.join(image_dir, image_name)
        mask_path = os.path.join(mask_dir, image_name)
        if os.path.exists(image_path) and os.path.exists(mask_path):
            files.append({'img': image_path, 'label': mask_path, 'name': f'trainval_{stem}'})
    return files


def _tn3k_test_files(root_path):
    image_dir = os.path.join(root_path, 'test-image')
    mask_dir = os.path.join(root_path, 'test-mask')
    image_names = sorted([
        name for name in os.listdir(image_dir)
        if name.lower().endswith(IMAGE_EXTENSIONS)
    ])

    files = []
    for image_name in image_names:
        stem = os.path.splitext(image_name)[0]
        image_path = os.path.join(image_dir, image_name)
        mask_path = os.path.join(mask_dir, image_name)
        if os.path.exists(image_path) and os.path.exists(mask_path):
            files.append({'img': image_path, 'label': mask_path, 'name': f'test_{stem}'})
    return files


class MyTN3KDataSet_seg(data.Dataset):
    def __init__(self, root_path, crop_size=(224, 224), split='train', augment=True, fold=TN3K_VAL_FOLD):
        self.root_path = root_path
        self.crop_w, self.crop_h = crop_size
        self.split = split
        self.augment = augment

        train_indices, val_indices = _load_tn3k_fold(root_path, fold)
        if split == 'train':
            self.files = _tn3k_trainval_files(root_path, train_indices)
        elif split == 'val':
            self.files = _tn3k_trainval_files(root_path, val_indices)
        elif split == 'test':
            self.files = _tn3k_test_files(root_path)
        else:
            raise ValueError(f'Unsupported TN3K split: {split}')

        if not self.files:
            raise RuntimeError(f'No TN3K {split} image/mask pairs found under {root_path}')

        self.train_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])
        self.train_gt_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])

    def __len__(self):
        return len(self.files)

    def _random_center_crop_like_gs_mt(self, image, mask):
        if random.choice([0, 1]) != 0:
            return image, mask

        width, height = image.size
        center = [int(width / 2), int(height / 2)]
        crop_candidates = np.array(range(30, int(np.mean(center) / 2), 30))
        if len(crop_candidates) == 0:
            return image, mask

        crop_p = int(random.choice(crop_candidates))
        rectangle = (crop_p, crop_p, width - crop_p, height - crop_p)
        return image.crop(rectangle), mask.crop(rectangle)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        if self.augment:
            image, mask = self._random_center_crop_like_gs_mt(image, mask)

        image = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        mask = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)

        if self.augment:
            seed = np.random.randint(2147483647)
            random.seed(seed)
            torch.manual_seed(seed)
            image = self.train_augmentation(image)

            random.seed(seed)
            torch.manual_seed(seed)
            mask = self.train_gt_augmentation(mask)

        image = np.array(image).astype(np.float32) / 255.0
        image = image.transpose(2, 0, 1)
        mask = (np.array(mask) > 0).astype(np.float32)

        return image.copy(), mask.copy(), item['name']


class MyTN3KValDataSet_seg(MyTN3KDataSet_seg):
    def __init__(self, root_path, crop_size=(224, 224), fold=TN3K_VAL_FOLD):
        super().__init__(root_path, crop_size=crop_size, split='val', augment=False, fold=fold)


class MyTN3KTestDataSet_seg(MyTN3KDataSet_seg):
    def __init__(self, root_path, crop_size=(224, 224), fold=TN3K_VAL_FOLD):
        super().__init__(root_path, crop_size=crop_size, split='test', augment=False, fold=fold)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        image0 = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        image0 = np.array(image0).astype(np.float32) / 255.0
        image0 = image0.transpose(2, 0, 1)

        image1 = image.resize((self.crop_w + 32, self.crop_h + 32), Image.BICUBIC)
        image1 = np.array(image1).astype(np.float32) / 255.0
        image1 = image1.transpose(2, 0, 1)

        image2 = image.resize((self.crop_w + 64, self.crop_h + 64), Image.BICUBIC)
        image2 = np.array(image2).astype(np.float32) / 255.0
        image2 = image2.transpose(2, 0, 1)

        mask0 = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)
        mask0 = (np.array(mask0) > 0).astype(np.float32)

        return image0.copy(), image1.copy(), image2.copy(), mask0.copy(), item['name']


class MyCRAGDataSet_seg(data.Dataset):
    """CRAG colorectal-gland train/val dataset. Layout: <root>/{train,valid}/{Images,Annotation}
    with matching basenames; Annotation is an instance mask (binary foreground = pixel > 0)."""
    def __init__(self, root_path, crop_size=(224, 224), split='train', augment=True):
        self.root_path = root_path
        self.crop_w, self.crop_h = crop_size
        self.split = split
        self.augment = augment

        sub = 'train' if split == 'train' else 'valid'
        img_dir = os.path.join(root_path, sub, 'Images')
        ann_dir = os.path.join(root_path, sub, 'Annotation')
        names = sorted([n for n in os.listdir(img_dir) if n.lower().endswith(IMAGE_EXTENSIONS)])

        self.files = []
        for n in names:
            ip = os.path.join(img_dir, n)
            ap = os.path.join(ann_dir, n)
            if os.path.exists(ip) and os.path.exists(ap):
                self.files.append({'img': ip, 'label': ap, 'name': os.path.splitext(n)[0]})
        if not self.files:
            raise RuntimeError(f'No CRAG {split} image/annotation pairs found under {root_path}')

        self.train_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])
        self.train_gt_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        image = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        mask = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)

        if self.augment:
            seed = np.random.randint(2147483647)
            random.seed(seed)
            torch.manual_seed(seed)
            image = self.train_augmentation(image)
            random.seed(seed)
            torch.manual_seed(seed)
            mask = self.train_gt_augmentation(mask)

        image = np.array(image).astype(np.float32) / 255.0
        image = image.transpose(2, 0, 1)
        mask = (np.array(mask) > 0).astype(np.float32)

        return image.copy(), mask.copy(), item['name']


class MyCRAGValDataSet_seg(MyCRAGDataSet_seg):
    def __init__(self, root_path, crop_size=(224, 224)):
        super().__init__(root_path, crop_size=crop_size, split='val', augment=False)


class MyCRAGTestDataSet_seg(MyCRAGDataSet_seg):
    def __init__(self, root_path, crop_size=(224, 224)):
        super().__init__(root_path, crop_size=crop_size, split='val', augment=False)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        image0 = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        image0 = np.array(image0).astype(np.float32) / 255.0
        image0 = image0.transpose(2, 0, 1)

        image1 = image.resize((self.crop_w + 32, self.crop_h + 32), Image.BICUBIC)
        image1 = np.array(image1).astype(np.float32) / 255.0
        image1 = image1.transpose(2, 0, 1)

        image2 = image.resize((self.crop_w + 64, self.crop_h + 64), Image.BICUBIC)
        image2 = np.array(image2).astype(np.float32) / 255.0
        image2 = image2.transpose(2, 0, 1)

        mask0 = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)
        mask0 = (np.array(mask0) > 0).astype(np.float32)

        return image0.copy(), image1.copy(), image2.copy(), mask0.copy(), item['name']


class MyTestGlaSDataSet_seg(data.Dataset):
    """GlaS (Warwick-QU) target test dataset. Flat dir of <name>.bmp images with
    <name>_anno.bmp instance masks (binary foreground = pixel > 0). 3-scale output."""
    def __init__(self, root_path, crop_size=(224, 224), split='all'):
        self.root_path = root_path
        self.crop_w, self.crop_h = crop_size

        all_bmp = sorted([n for n in os.listdir(root_path) if n.lower().endswith('.bmp')])
        img_names = [n for n in all_bmp if not os.path.splitext(n)[0].endswith('_anno')]

        def keep(n):
            if split == 'all':
                return True
            if split == 'train':
                return n.startswith('train')
            if split == 'test':
                return n.startswith('testA') or n.startswith('testB')
            return True

        self.files = []
        for n in img_names:
            if not keep(n):
                continue
            stem = os.path.splitext(n)[0]
            ip = os.path.join(root_path, n)
            ap = os.path.join(root_path, stem + '_anno.bmp')
            if os.path.exists(ip) and os.path.exists(ap):
                self.files.append({'img': ip, 'label': ap, 'name': stem})
        if not self.files:
            raise RuntimeError(f'No GlaS image/mask pairs found under {root_path}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('RGB')
        mask = Image.open(item['label']).convert('L')

        image0 = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        image0 = np.array(image0).astype(np.float32) / 255.0
        image0 = image0.transpose(2, 0, 1)

        image1 = image.resize((self.crop_w + 32, self.crop_h + 32), Image.BICUBIC)
        image1 = np.array(image1).astype(np.float32) / 255.0
        image1 = image1.transpose(2, 0, 1)

        image2 = image.resize((self.crop_w + 64, self.crop_h + 64), Image.BICUBIC)
        image2 = np.array(image2).astype(np.float32) / 255.0
        image2 = image2.transpose(2, 0, 1)

        mask0 = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)
        mask0 = (np.array(mask0) > 0).astype(np.float32)

        return image0.copy(), image1.copy(), image2.copy(), mask0.copy(), item['name']


# ---------------------------------------------------------------------------
# LiTS (source) / 3D-IRCADb (target) CT liver-segmentation track.
#
# Both are stored as 2D JPEG slices. LiTS masks carry raw label values {0,1,2}
# (liver=1, tumor=2); 3D-IRCADb masks are {0,255}. A precomputed `fg_ratio.json` manifest
# (name -> foreground fraction) lives in each dataset root so we can (a) filter
# liver-containing slices and (b) build fg_ratio CLS labels without re-reading
# tens of thousands of masks on every run (see scratchpad/build_fg_manifest.py).
# ---------------------------------------------------------------------------

def _load_fg_ratio_manifest(root_path, filename='fg_ratio.json'):
    path = os.path.join(root_path, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'Missing foreground manifest {path}. Build it once with '
            f'scratchpad/build_fg_manifest.py (name -> fg_ratio for every mask).'
        )
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _lits_mask_to_255(mask, mask_target='liver'):
    if mask_target == 'liver':
        return (mask > 0).astype(np.uint8) * 255
    if mask_target == 'tumor':
        return (mask == 2).astype(np.uint8) * 255
    raise ValueError(f'Unsupported LiTS mask target: {mask_target}')


def _lits_volume_id(name):
    # name like 'volume-3_slice_57' -> 3
    return int(name.split('_slice_')[0].split('-')[1])


def _multiscale_gray_item(item, crop_w, crop_h, mask_target=None):
    """3-scale (224/256/288) test item for the CT datasets: load grayscale and
    replicate to 3 channels so source (LiTS) and target (3D-IRCADb) match."""
    image = Image.open(item['img']).convert('L')
    mask = Image.open(item['label']).convert('L')
    if mask_target is not None:
        mask = Image.fromarray(_lits_mask_to_255(np.array(mask), mask_target))

    def scale(dw, dh):
        a = np.array(image.resize((dw, dh), Image.BICUBIC)).astype(np.float32) / 255.0
        return np.stack([a, a, a], axis=0)

    image0 = scale(crop_w, crop_h)
    image1 = scale(crop_w + 32, crop_h + 32)
    image2 = scale(crop_w + 64, crop_h + 64)
    mask0 = (np.array(mask.resize((crop_w, crop_h), Image.NEAREST)) > 0).astype(np.float32)
    return image0.copy(), image1.copy(), image2.copy(), mask0.copy(), item['name']


def _lits_select_names(fg, split, val_mod, empty_frac, seed):
    """Volume-disjoint train/val split. Train = liver slices + capped empties so
    that empties are `empty_frac` of the training set; val/test = liver-only
    (empty-GT slices score Dice 0 in _seg_metrics, so we exclude them from the
    Dice-based selection/eval)."""
    is_val_vol = lambda n: (_lits_volume_id(n) % val_mod == 0)
    if split == 'train':
        names = [n for n in fg if not is_val_vol(n)]
    else:
        names = [n for n in fg if is_val_vol(n)]

    liver = sorted(n for n in names if fg[n] > 0)
    if split != 'train':
        return liver

    empty = sorted(n for n in names if fg[n] <= 0)
    if empty_frac > 0 and liver and empty:
        target_empty = int(round(len(liver) * empty_frac / max(1e-6, 1.0 - empty_frac)))
        target_empty = min(target_empty, len(empty))
        empty = random.Random(seed).sample(empty, target_empty)
    else:
        empty = []
    return sorted(liver + empty)


class MyLiTSDataSet_seg(data.Dataset):
    """LiTS source train/val dataset. Layout: <root>/train_image/<name>.jpg with
    <root>/train_mask/<name>.jpg. Returns (image, mask, name) like TN3K/CRAG."""
    def __init__(self, root_path, crop_size=(224, 224), split='train', augment=True,
                 empty_frac=0.2, val_mod=10, seed=1234, mask_target='liver'):
        self.root_path = root_path
        self.crop_w, self.crop_h = crop_size
        self.split = split
        self.augment = augment
        self.mask_target = mask_target

        image_dir = os.path.join(root_path, 'train_image')
        mask_dir = os.path.join(root_path, 'train_mask')
        if mask_target == 'liver':
            fg = _load_fg_ratio_manifest(root_path)
        else:
            fg = {}
            for mask_name in sorted(os.listdir(mask_dir)):
                if not mask_name.lower().endswith(IMAGE_EXTENSIONS):
                    continue
                name = os.path.splitext(mask_name)[0]
                mask = np.array(Image.open(os.path.join(mask_dir, mask_name)).convert('L'))
                fg[name] = float(np.mean(_lits_mask_to_255(mask, mask_target) > 0))
        names = _lits_select_names(fg, split, val_mod, empty_frac, seed)

        self.files = []
        for n in names:
            ip = os.path.join(image_dir, n + '.jpg')
            mp = os.path.join(mask_dir, n + '.jpg')
            if os.path.exists(ip) and os.path.exists(mp):
                self.files.append({'img': ip, 'label': mp, 'name': n})
        if not self.files:
            raise RuntimeError(f'No LiTS {split} image/mask pairs found under {root_path}')

        self.train_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])
        self.train_gt_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        item = self.files[index]
        # CT is grayscale. Load as 'L' and replicate to 3 channels so LiTS
        # (colorized 3-window pseudo-RGB source) and 3D-IRCADb (grayscale target)
        # share one visual domain -- matches the benchmark's convert('L') loader.
        image = Image.open(item['img']).convert('L')
        mask = Image.open(item['label']).convert('L')
        mask = Image.fromarray(_lits_mask_to_255(np.array(mask), self.mask_target))

        image = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        mask = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)

        if self.augment:
            seed = np.random.randint(2147483647)
            random.seed(seed)
            torch.manual_seed(seed)
            image = self.train_augmentation(image)
            random.seed(seed)
            torch.manual_seed(seed)
            mask = self.train_gt_augmentation(mask)

        image = np.array(image).astype(np.float32) / 255.0
        image = np.stack([image, image, image], axis=0)
        mask = (np.array(mask) > 0).astype(np.float32)

        return image.copy(), mask.copy(), item['name']


class MyLiTSValDataSet_seg(MyLiTSDataSet_seg):
    def __init__(self, root_path, crop_size=(224, 224), val_mod=10, mask_target='liver'):
        super().__init__(
            root_path, crop_size=crop_size, split='val', augment=False,
            val_mod=val_mod, mask_target=mask_target,
        )


class MyLiTSTestDataSet_seg(MyLiTSDataSet_seg):
    """3-scale variant over the held-out (liver-only) LiTS val volumes."""
    def __init__(self, root_path, crop_size=(224, 224), val_mod=10, mask_target='liver'):
        super().__init__(
            root_path, crop_size=crop_size, split='test', augment=False,
            val_mod=val_mod, mask_target=mask_target,
        )

    def __getitem__(self, index):
        return _multiscale_gray_item(self.files[index], self.crop_w, self.crop_h, self.mask_target)


class MyTest3DIRCADbDataSet_seg(data.Dataset):
    """3D-IRCADb target test dataset. Layout: <root>/test_image/<name>.jpg with
    <root>/test_mask/<name>.jpg. 3-scale output. liver_only drops empty-GT slices
    (they score Dice 0 in _seg_metrics), keeping the cross-domain number meaningful."""
    def __init__(self, root_path, crop_size=(224, 224), fold=None, liver_only=True):
        self.root_path = root_path
        self.crop_w, self.crop_h = crop_size

        image_dir = os.path.join(root_path, 'test_image')
        mask_dir = os.path.join(root_path, 'test_mask')
        fg = _load_fg_ratio_manifest(root_path) if liver_only else None

        names = sorted(
            (os.path.splitext(n)[0] for n in os.listdir(image_dir)
             if n.lower().endswith(IMAGE_EXTENSIONS)),
            key=lambda s: int(s) if s.isdigit() else s,
        )
        if liver_only:
            names = [n for n in names if fg.get(n, 0.0) > 0]

        if fold is not None:
            fold_size = len(names) // 5
            start_idx = fold * fold_size
            end_idx = (fold + 1) * fold_size if fold < 4 else len(names)
            names = names[start_idx:end_idx]

        self.files = []
        for n in names:
            ip = os.path.join(image_dir, n + '.jpg')
            mp = os.path.join(mask_dir, n + '.jpg')
            if os.path.exists(ip) and os.path.exists(mp):
                self.files.append({'img': ip, 'label': mp, 'name': n})
        if not self.files:
            raise RuntimeError(f'No 3D-IRCADb image/mask pairs found under {root_path}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return _multiscale_gray_item(self.files[index], self.crop_w, self.crop_h)


# ---------------------------------------------------------------------------
# Chest X-ray lung-segmentation track: Shenzhen (source) -> Montgomery (target).
# Both are grayscale CXR (loaded grayscale -> 3ch). Shenzhen: images/<stem>.png +
# mask/<stem>_mask.png (566 of 662 images have masks). Montgomery: img/<stem>.png +
# mask/<stem>.png (all 138). Masks binarise with `> 0` (lung field).
# ---------------------------------------------------------------------------

def _cxr_pairs(image_dir, mask_dir, mask_suffix):
    pairs = []
    for name in sorted(os.listdir(image_dir)):
        if not name.lower().endswith(IMAGE_EXTENSIONS):
            continue
        stem = os.path.splitext(name)[0]
        mp = os.path.join(mask_dir, stem + mask_suffix)
        if os.path.exists(mp):
            pairs.append({'img': os.path.join(image_dir, name), 'label': mp, 'name': stem})
    return pairs


class MyShenzhenDataSet_seg(data.Dataset):
    """Shenzhen source train/val lung-seg dataset (grayscale -> 3ch). Deterministic
    image-level train/val split (val = every val_mod-th pair)."""
    def __init__(self, root_path, crop_size=(224, 224), split='train', augment=True, val_mod=10):
        self.root_path = root_path
        self.crop_w, self.crop_h = crop_size
        self.split = split
        self.augment = augment

        pairs = _cxr_pairs(os.path.join(root_path, 'images'), os.path.join(root_path, 'mask'), '_mask.png')
        if split == 'train':
            self.files = [p for i, p in enumerate(pairs) if i % val_mod != 0]
        else:
            self.files = [p for i, p in enumerate(pairs) if i % val_mod == 0]
        if not self.files:
            raise RuntimeError(f'No Shenzhen {split} image/mask pairs found under {root_path}')

        self.train_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])
        self.train_gt_augmentation = transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.ToPILImage(),
            transforms.Resize(self.crop_w),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        item = self.files[index]
        image = Image.open(item['img']).convert('L')
        mask = Image.open(item['label']).convert('L')

        image = image.resize((self.crop_w, self.crop_h), Image.BICUBIC)
        mask = mask.resize((self.crop_w, self.crop_h), Image.NEAREST)

        if self.augment:
            seed = np.random.randint(2147483647)
            random.seed(seed)
            torch.manual_seed(seed)
            image = self.train_augmentation(image)
            random.seed(seed)
            torch.manual_seed(seed)
            mask = self.train_gt_augmentation(mask)

        image = np.array(image).astype(np.float32) / 255.0
        image = np.stack([image, image, image], axis=0)
        mask = (np.array(mask) > 0).astype(np.float32)

        return image.copy(), mask.copy(), item['name']


class MyShenzhenValDataSet_seg(MyShenzhenDataSet_seg):
    def __init__(self, root_path, crop_size=(224, 224), val_mod=10):
        super().__init__(root_path, crop_size=crop_size, split='val', augment=False, val_mod=val_mod)


class MyShenzhenTestDataSet_seg(MyShenzhenDataSet_seg):
    """3-scale variant over the held-out Shenzhen val split."""
    def __init__(self, root_path, crop_size=(224, 224), val_mod=10):
        super().__init__(root_path, crop_size=crop_size, split='test', augment=False, val_mod=val_mod)

    def __getitem__(self, index):
        return _multiscale_gray_item(self.files[index], self.crop_w, self.crop_h)


class MyTestMontgomeryDataSet_seg(data.Dataset):
    """Montgomery target test lung-seg dataset (grayscale -> 3ch, 3-scale)."""
    def __init__(self, root_path, crop_size=(224, 224), fold=None):
        self.root_path = root_path
        self.crop_w, self.crop_h = crop_size
        self.files = _cxr_pairs(os.path.join(root_path, 'img'), os.path.join(root_path, 'mask'), '.png')

        if fold is not None:
            fold_size = len(self.files) // 5
            start_idx = fold * fold_size
            end_idx = (fold + 1) * fold_size if fold < 4 else len(self.files)
            self.files = self.files[start_idx:end_idx]

        if not self.files:
            raise RuntimeError(f'No Montgomery image/mask pairs found under {root_path}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        return _multiscale_gray_item(self.files[index], self.crop_w, self.crop_h)


# --------------------------------------------------------------------------- #
# MM-WHS cross-modality cardiac track (MR source -> CT target). Preprocessed
# SIFA/PnP-AdaNet slices converted by prep_mmwhs.py to per-slice .npy:
#   <root>/<split>/imgs/<name>.npy   (256x256 float32, modality-normalised)
#   <root>/<split>/masks/<name>.npy  (uint8 in {0..4} = bg,AA,LA,LV,MYO)
# splits: mr_train, mr_val (source);  ct_val (target test).  args.data:
#   'mmwhs_mr' -> MR train/val loaders;  'mmwhs_ct' -> CT test loader.
# output_class==2 collapses to binary (whole-heart fg vs bg); ==5 keeps substructures.
# Per-slice min-max -> [0,1] (consistent across modalities, preserves the domain gap).
# --------------------------------------------------------------------------- #
def _mmwhs_norm(img):
    lo, hi = float(img.min()), float(img.max())
    return (img - lo) / (hi - lo + 1e-8)


def _mmwhs_pairs(split_dir):
    idir, mdir = os.path.join(split_dir, 'imgs'), os.path.join(split_dir, 'masks')
    names = sorted(os.listdir(idir))
    return [{'img': os.path.join(idir, n), 'label': os.path.join(mdir, n),
             'name': os.path.splitext(n)[0]} for n in names]


def _mmwhs_resize(img, mask, w, h):
    img = np.array(Image.fromarray(img).resize((w, h), Image.BILINEAR)).astype(np.float32)
    mask = np.array(Image.fromarray(mask).resize((w, h), Image.NEAREST))
    return img, mask


class MyMMWHSDataSet_seg(data.Dataset):
    """MM-WHS MR source train/val (npy slices -> 3ch). n_classes=2 binary, 5 multi-class."""
    def __init__(self, root_path, split_dir, crop_size=(224, 224), n_classes=5, augment=True):
        self.crop_w, self.crop_h = crop_size
        self.n_classes = n_classes
        self.augment = augment
        self.files = _mmwhs_pairs(os.path.join(root_path, split_dir))
        if not self.files:
            raise RuntimeError(f'No MM-WHS npy pairs under {os.path.join(root_path, split_dir)}')

    def __len__(self):
        return len(self.files)

    def _target(self, m):
        return (m > 0).astype(np.float32) if self.n_classes == 2 else m.astype(np.int64)

    def __getitem__(self, index):
        it = self.files[index]
        img = _mmwhs_norm(np.load(it['img']).astype(np.float32))
        mask = np.load(it['label']).astype(np.uint8)
        img, mask = _mmwhs_resize(img, mask, self.crop_w, self.crop_h)
        if self.augment:
            if random.random() < 0.5:
                img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
            if random.random() < 0.5:
                img, mask = img[::-1, :].copy(), mask[::-1, :].copy()
        img = np.stack([img, img, img], axis=0)
        return img.copy(), self._target(mask).copy(), it['name']


class MyMMWHSValDataSet_seg(MyMMWHSDataSet_seg):
    def __init__(self, root_path, split_dir='mr_val', crop_size=(224, 224), n_classes=5):
        super().__init__(root_path, split_dir, crop_size=crop_size, n_classes=n_classes, augment=False)


class MyMMWHSTestDataSet_seg(data.Dataset):
    """MM-WHS target test (3-scale 224/256/288). Returns the class map; binary eval
    uses (>0), multi-class eval reads the per-class labels."""
    def __init__(self, root_path, split_dir='ct_val', crop_size=(224, 224), n_classes=5):
        self.crop_w, self.crop_h = crop_size
        self.n_classes = n_classes
        self.files = _mmwhs_pairs(os.path.join(root_path, split_dir))
        if not self.files:
            raise RuntimeError(f'No MM-WHS npy pairs under {os.path.join(root_path, split_dir)}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        it = self.files[index]
        img = _mmwhs_norm(np.load(it['img']).astype(np.float32))
        mask = np.load(it['label']).astype(np.uint8)
        # resize GT to the crop size (NEAREST) so it matches the 224 prediction; keep the
        # class map (binary eval takes >0, multi-class eval reads the labels).
        mask = np.array(Image.fromarray(mask).resize((self.crop_w, self.crop_h), Image.NEAREST)).astype(np.int64)

        def scale(d):
            a = np.array(Image.fromarray(img).resize((d, d), Image.BILINEAR)).astype(np.float32)
            return np.stack([a, a, a], axis=0)

        return scale(self.crop_w), scale(self.crop_w + 32), scale(self.crop_w + 64), \
            mask.copy(), it['name']


class MyMMWHS3DTestDataSet_seg(data.Dataset):
    """MM-WHS 3D volumetric test: the preprocessed NIfTI test volumes (image_<mod>_<id>
    + gth_<mod>_<id>, already 256x256 in-plane, tfrecord-matched normalisation) sliced
    along z, 3-scale, each named '<vol>_z<zzz>' so compute_and_log_3d_metrics regroups
    them into per-volume 3D Dice + HD95."""
    def __init__(self, nii_root, crop_size=(224, 224), modality='ct'):
        import SimpleITK as sitk
        import glob as _glob
        self.crop_w, self.crop_h = crop_size
        imgs = sorted(_glob.glob(os.path.join(nii_root, '**', 'image_%s_*.nii.gz' % modality), recursive=True))
        if not imgs:
            raise RuntimeError('No MM-WHS %s NIfTI volumes under %s' % (modality, nii_root))
        self.items = []
        for imgf in imgs:
            vol = os.path.basename(imgf).replace('image_', '').replace('.nii.gz', '').replace('_', '')  # ct1003
            gthf = imgf.replace('image_', 'gth_')
            img = sitk.GetArrayFromImage(sitk.ReadImage(imgf)).astype(np.float32)   # (D,H,W)
            gth = sitk.GetArrayFromImage(sitk.ReadImage(gthf)).astype(np.uint8)
            for z in range(img.shape[0]):
                self.items.append((vol, z, img[z], gth[z]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        vol, z, img, gth = self.items[index]
        img = _mmwhs_norm(img)
        mask = np.array(Image.fromarray(gth).resize((self.crop_w, self.crop_h), Image.NEAREST)).astype(np.int64)

        def scale(d):
            a = np.array(Image.fromarray(img).resize((d, d), Image.BILINEAR)).astype(np.float32)
            return np.stack([a, a, a], axis=0)

        name = '%s_z%04d' % (vol, z)
        return scale(self.crop_w), scale(self.crop_w + 32), scale(self.crop_w + 64), mask.copy(), name


def get_data(args):
    data_str = args.data.lower()
    if 'mmwhs' in data_str:
        root = getattr(args, 'mmwhs_root', data_path('MMWHS/npy'))
        nc = args.output_class
        if 'ctsrc' in data_str:                                     # CT as SOURCE (reverse dir): train ct_train, val/test ct_val
            train_dataset = MyMMWHSDataSet_seg(root, 'ct_train', crop_size=(args.w, args.h), n_classes=nc, augment=True)
            val_dataset = MyMMWHSValDataSet_seg(root, 'ct_val', crop_size=(args.w, args.h), n_classes=nc)
            test_dataset = MyMMWHSTestDataSet_seg(root, 'ct_val', crop_size=(args.w, args.h), n_classes=nc)
            return {
                'trainloader': data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                               num_workers=args.num_workers, pin_memory=True),
                'valloader': data.DataLoader(val_dataset, batch_size=1, shuffle=False,
                                             num_workers=args.num_workers, pin_memory=True),
                'testloader': data.DataLoader(test_dataset, batch_size=1, shuffle=False,
                                              num_workers=args.num_workers, pin_memory=True),
            }
        if '3d' in data_str:                                        # 3D volumetric target test (NIfTI)
            nii_root = getattr(args, 'mmwhs_nii_root', data_path('MMWHS/test_nii'))
            mod = 'mr' if 'mr' in data_str else 'ct'
            test_dataset = MyMMWHS3DTestDataSet_seg(nii_root, crop_size=(args.w, args.h), modality=mod)
            testloader = data.DataLoader(test_dataset, batch_size=getattr(args, 'tta_batch_slices', 1),
                                         shuffle=False, num_workers=args.num_workers, pin_memory=True)
            return {'trainloader': None, 'valloader': None, 'testloader': testloader}
        if 'ct' in data_str:                                        # target test (CT)
            test_dataset = MyMMWHSTestDataSet_seg(root, 'ct_val', crop_size=(args.w, args.h), n_classes=nc)
            testloader = data.DataLoader(test_dataset, batch_size=1, shuffle=False,
                                         num_workers=args.num_workers, pin_memory=True)
            return {'trainloader': None, 'valloader': None, 'testloader': testloader}
        train_dataset = MyMMWHSDataSet_seg(root, 'mr_train', crop_size=(args.w, args.h), n_classes=nc, augment=True)
        val_dataset = MyMMWHSValDataSet_seg(root, 'mr_val', crop_size=(args.w, args.h), n_classes=nc)
        test_dataset = MyMMWHSTestDataSet_seg(root, 'mr_val', crop_size=(args.w, args.h), n_classes=nc)
        return {
            'trainloader': data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                           num_workers=args.num_workers, pin_memory=True),
            'valloader': data.DataLoader(val_dataset, batch_size=1, shuffle=False,
                                         num_workers=args.num_workers, pin_memory=True),
            'testloader': data.DataLoader(test_dataset, batch_size=1, shuffle=False,
                                          num_workers=args.num_workers, pin_memory=True),
        }
    if 'ph' in data_str:
        ph2_root = getattr(args, 'ph2_root', None)
        if ph2_root is None:
            raise ValueError('args.ph2_root is required when args.data is PH2')
        test_dataset = MyTestPH2DataSet_seg(
            ph2_root,
            None,
            crop_size=(args.w, args.h),
            fold=getattr(args, 'fold', None),
        )
        testloader = data.DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        return {'trainloader': None, 'valloader': None, 'testloader': testloader}

    if 'ddti' in data_str:
        ddti_root = getattr(args, 'ddti_root', None)
        if ddti_root is None:
            raise ValueError('args.ddti_root is required when args.data is DDTI')
        test_dataset = MyTestDDTIDataSet_seg(
            ddti_root,
            None,
            crop_size=(args.w, args.h),
            fold=getattr(args, 'fold', None),
        )
        testloader = data.DataLoader(
            test_dataset,
            # honour --tta_batch_slices (default 1) so the TTA batch-size ablation
            # can run on this 2D target too; the evaluator already loops over B.
            batch_size=getattr(args, 'tta_batch_slices', 1),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        return {'trainloader': None, 'valloader': None, 'testloader': testloader}

    if 'crag' in data_str:
        crag_root = getattr(args, 'crag_root', None)
        if crag_root is None:
            raise ValueError('args.crag_root is required when args.data is CRAG')
        train_dataset = MyCRAGDataSet_seg(crag_root, crop_size=(args.w, args.h), split='train')
        val_dataset = MyCRAGValDataSet_seg(crag_root, crop_size=(args.w, args.h))
        test_dataset = MyCRAGTestDataSet_seg(crag_root, crop_size=(args.w, args.h))
        trainloader = data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
        )
        valloader = data.DataLoader(
            val_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        testloader = data.DataLoader(
            test_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        return {'trainloader': trainloader, 'valloader': valloader, 'testloader': testloader}

    if 'glas' in data_str:
        glas_root = getattr(args, 'glas_root', None)
        if glas_root is None:
            raise ValueError('args.glas_root is required when args.data is GlaS')
        test_dataset = MyTestGlaSDataSet_seg(
            glas_root,
            crop_size=(args.w, args.h),
            split=getattr(args, 'glas_split', 'all'),
        )
        testloader = data.DataLoader(
            test_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        return {'trainloader': None, 'valloader': None, 'testloader': testloader}

    if 'tn3k' in data_str:
        tn3k_root = getattr(args, 'tn3k_root', None)
        if tn3k_root is None:
            raise ValueError('args.tn3k_root is required when args.data is TN3K')

        train_dataset = torch.utils.data.ConcatDataset([
            MyTN3KDataSet_seg(tn3k_root, crop_size=(args.w, args.h), split='train'),
            MyTN3KDataSet_seg(tn3k_root, crop_size=(args.w, args.h), split='test'),
        ])
        val_dataset = MyTN3KValDataSet_seg(tn3k_root, crop_size=(args.w, args.h))
        test_dataset = MyTN3KTestDataSet_seg(tn3k_root, crop_size=(args.w, args.h))

        trainloader = data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        valloader = data.DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        testloader = data.DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        return {'trainloader': trainloader, 'valloader': valloader, 'testloader': testloader}

    if 'ircad' in data_str or '3d' in data_str:
        ircad_root = getattr(args, 'ircad_root', None)
        if ircad_root is None:
            raise ValueError('args.ircad_root is required when args.data is 3D-IRCADb')
        test_dataset = MyTest3DIRCADbDataSet_seg(
            ircad_root,
            crop_size=(args.w, args.h),
            fold=getattr(args, 'fold', None),
            liver_only=getattr(args, 'ircad_liver_only', True),
        )
        testloader = data.DataLoader(
            test_dataset, batch_size=getattr(args, 'tta_batch_slices', 1), shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        return {'trainloader': None, 'valloader': None, 'testloader': testloader}

    if 'lits' in data_str:
        lits_root = getattr(args, 'lits_root', None)
        if lits_root is None:
            raise ValueError('args.lits_root is required when args.data is LiTS')
        val_mod = getattr(args, 'lits_val_mod', 10)
        empty_frac = getattr(args, 'lits_empty_frac', 0.2)
        mask_target = getattr(args, 'lits_mask', 'liver')
        train_dataset = MyLiTSDataSet_seg(
            lits_root, crop_size=(args.w, args.h), split='train',
            empty_frac=empty_frac, val_mod=val_mod, mask_target=mask_target,
        )
        val_dataset = MyLiTSValDataSet_seg(
            lits_root, crop_size=(args.w, args.h), val_mod=val_mod, mask_target=mask_target,
        )
        test_dataset = MyLiTSTestDataSet_seg(
            lits_root, crop_size=(args.w, args.h), val_mod=val_mod, mask_target=mask_target,
        )
        trainloader = data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers, pin_memory=True,
        )
        valloader = data.DataLoader(
            val_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        testloader = data.DataLoader(
            test_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        return {'trainloader': trainloader, 'valloader': valloader, 'testloader': testloader}

    if 'montgomery' in data_str or 'mont' in data_str:
        mont_root = getattr(args, 'montgomery_root', None)
        if mont_root is None:
            raise ValueError('args.montgomery_root is required when args.data is Montgomery')
        test_dataset = MyTestMontgomeryDataSet_seg(
            mont_root, crop_size=(args.w, args.h), fold=getattr(args, 'fold', None),
        )
        testloader = data.DataLoader(
            test_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        return {'trainloader': None, 'valloader': None, 'testloader': testloader}

    if 'shenzhen' in data_str or data_str == 'sz' or 'sz-cxr' in data_str:
        sz_root = getattr(args, 'shenzhen_root', None)
        if sz_root is None:
            raise ValueError('args.shenzhen_root is required when args.data is Shenzhen')
        val_mod = getattr(args, 'sz_val_mod', 10)
        train_dataset = MyShenzhenDataSet_seg(sz_root, crop_size=(args.w, args.h), split='train', val_mod=val_mod)
        val_dataset = MyShenzhenValDataSet_seg(sz_root, crop_size=(args.w, args.h), val_mod=val_mod)
        test_dataset = MyShenzhenTestDataSet_seg(sz_root, crop_size=(args.w, args.h), val_mod=val_mod)
        trainloader = data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers, pin_memory=True,
        )
        valloader = data.DataLoader(
            val_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        testloader = data.DataLoader(
            test_dataset, batch_size=1, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        return {'trainloader': trainloader, 'valloader': valloader, 'testloader': testloader}

    if 'isic' not in data_str:
        raise ValueError(f"Exp-TransUNet supports ISIC, PH2, DDTI, TN3K, CRAG, GlaS, LiTS, 3D-IRCADb, Shenzhen, and Montgomery, got args.data={args.data}")

    train_dataset_label = torch.utils.data.ConcatDataset([
        MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='train'),
        MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), split='test'),
    ])
    train_dataset_unlabel = torch.utils.data.ConcatDataset([
        MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), label=False, split='train'),
        MyDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h), label=False, split='test'),
    ])
    train_dataset = torch.utils.data.ConcatDataset([train_dataset_label, train_dataset_unlabel])
    labeled_count = len(train_dataset_label)
    unlabeled_count = len(train_dataset_unlabel)
    labeled_idxs = list(range(labeled_count))
    unlabeled_idxs = list(range(labeled_count, labeled_count + unlabeled_count))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, args.batch_size, int(args.batch_size / 2)
    )
    val_dataset = MyValDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h))
    test_dataset = MyTestDataSet_seg(args.isic_root, None, crop_size=(args.w, args.h))

    trainloader = data.DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    valloader = data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    testloader = data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    return {'trainloader': trainloader, 'valloader': valloader, 'testloader': testloader}
