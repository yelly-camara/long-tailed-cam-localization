#Code modified from https://github.com/wutong16/DistributionBalancedLoss/

import json
import os.path as osp
import pickle

import numpy as np
import torch
import torch.nn.functional as nnF
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from registry import DATASETS
#from .utils import random_scale


def random_scale(img_scales, mode='range'):
    """Randomly select a scale from a list of scales or scale ranges.

    Args:
        img_scales (list[tuple]): Image scale or scale range.
        mode (str): "range" or "value".

    Returns:
        tuple: Sampled image scale.
    """
    num_scales = len(img_scales)
    if num_scales == 1:  # fixed scale is specified
        img_scale = img_scales[0]
    elif num_scales == 2:  # randomly sample a scale
        if mode == 'range':
            img_scale_long = [max(s) for s in img_scales]
            img_scale_short = [min(s) for s in img_scales]
            long_edge = np.random.randint(
                min(img_scale_long),
                max(img_scale_long) + 1)
            short_edge = np.random.randint(
                min(img_scale_short),
                max(img_scale_short) + 1)
            img_scale = (long_edge, short_edge)
        elif mode == 'value':
            img_scale = img_scales[np.random.randint(num_scales)]
    else:
        if mode != 'value':
            raise ValueError(
                'Only "value" mode supports more than 2 image scales')
        img_scale = img_scales[np.random.randint(num_scales)]
    return img_scale


# ---------------------------------------------------------------------------
# Small helpers replacing mmcv.load / mmcv.dump
# ---------------------------------------------------------------------------
def load_file(path):
    """Load a .json or .pkl file (replaces mmcv.load)."""
    if path.endswith('.json'):
        with open(path) as f:
            return json.load(f)
    with open(path, 'rb') as f:
        return pickle.load(f)


def dump_file(obj, path):
    """Save to a .pkl file (replaces mmcv.dump)."""
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


# ---------------------------------------------------------------------------
# Extra augmentation (replaces ExtraAugmentation, built from the same config)
# ---------------------------------------------------------------------------
class RandomCropNoResize(torch.nn.Module):
    """Random crop keeping min_crop_size..1 of each side, aspect ratio 0.5..2.
    Does NOT look at objects (the original mmdet crop was box-aware)."""

    def __init__(self, min_crop_size=0.3, **kwargs):
        super().__init__()
        self.scale = (min_crop_size ** 2, 1.0)

    def forward(self, img):
        top, left, h, w = T.RandomResizedCrop.get_params(
            img, scale=self.scale, ratio=(0.5, 2.0))
        return TF.crop(img, top, left, h, w)


def build_extra_aug(photo_metric_distortion=None, expand=None, random_crop=None):
    """Map the mmdet extra_aug config keys to torchvision v2 transforms.
    Works on uint8 RGB tensor images (before normalisation)."""
    transforms = []
    if photo_metric_distortion is not None:
        cfg = photo_metric_distortion
        b = cfg.get('brightness_delta', 32) / 255.0
        hue = cfg.get('hue_delta', 18) / 180.0   # OpenCV hue range is 0-180
        transforms.append(T.RandomPhotometricDistort(
            brightness=(1 - b, 1 + b),
            contrast=tuple(cfg.get('contrast_range', (0.5, 1.5))),
            saturation=tuple(cfg.get('saturation_range', (0.5, 1.5))),
            hue=(-hue, hue),
            p=0.5))
    if expand is not None:
        mean = expand.get('mean', (123.675, 116.28, 103.53))
        transforms.append(T.RandomZoomOut(
            fill=[int(round(m)) for m in mean],
            side_range=tuple(expand.get('ratio_range', (1, 4))),
            p=0.5))
    if random_crop is not None:
        transforms.append(RandomCropNoResize(**random_crop))
    return T.Compose(transforms) if transforms else None


# ---------------------------------------------------------------------------
# Collate function (replaces mmcv's DataContainer + collate)
# ---------------------------------------------------------------------------
def collate_fn(batch):
    """Use with DataLoader(..., collate_fn=collate_fn) for training batches.
    Pads images to the largest H, W in the batch (like mmcv's stack=True),
    stacks labels, and keeps img_meta as a list of dicts."""
    imgs = [b['img'] for b in batch]
    max_h = max(i.shape[1] for i in imgs)
    max_w = max(i.shape[2] for i in imgs)
    imgs = [nnF.pad(i, (0, max_w - i.shape[2], 0, max_h - i.shape[1])) for i in imgs]
    return dict(
        img=torch.stack(imgs),
        img_meta=[b['img_meta'] for b in batch],
        gt_labels=torch.stack([b['gt_labels'] for b in batch]))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
@DATASETS.register_module
class CustomDataset(Dataset):
    """Custom dataset for multi-label classification.

    Annotation format:
    [
        {
            'filename': 'a.jpg',
            'width': 1280,
            'height': 720,
            'ann': {
                'labels': <np.ndarray> (n, )
            }
        },
        ...
    ]

    The `ann` field is optional for testing.
    """

    CLASSES = None

    def __init__(self,
                 ann_file,
                 img_prefix,
                 img_scale,
                 img_norm_cfg,
                 LT_ann_file=None,
                 multiscale_mode='value',
                 size_divisor=None,
                 flip_ratio=0,
                 extra_aug=None,
                 resize_keep_ratio=True,
                 test_mode=False,
                 class_split=None,
                 see_only=set(),
                 save_info=False):

        # prefix of images path
        self.img_prefix = img_prefix
        self.single_label = False

        # load annotations
        if LT_ann_file is not None:
            self.img_infos = self.load_annotations(ann_file, LT_ann_file)
        else:
            self.img_infos = self.load_annotations(ann_file)
        self.ann_file = ann_file
        self.see_only = see_only
        # filter images that are too small during training
        # (inline on purpose, as in the original: subclasses override _filter_imgs)
        if not test_mode and 'width' in self.img_infos[0].keys():
            min_size = 32
            valid_inds = [i for i, info in enumerate(self.img_infos)
                          if min(info['width'], info['height']) >= min_size]
            self.img_infos = [self.img_infos[i] for i in valid_inds]

        # (long_edge, short_edge) or [(long1, short1), (long2, short2), ...]
        self.img_scales = img_scale if isinstance(img_scale, list) else [img_scale]
        assert all(isinstance(s, tuple) for s in self.img_scales)

        # normalisation: config values are on the 0-255 scale, torchvision
        # works on 0-1, so divide by 255. Images are loaded as RGB with PIL.
        self.img_norm_cfg = img_norm_cfg
        self.mean = [m / 255.0 for m in img_norm_cfg['mean']]
        self.std = [s / 255.0 for s in img_norm_cfg['std']]

        # multi-scale mode (only applicable for multi-scale training)
        self.multiscale_mode = multiscale_mode
        assert multiscale_mode in ['value', 'range']

        # flip ratio
        self.flip_ratio = flip_ratio
        assert 0 <= flip_ratio <= 1
        # pad so H and W are divisible by size_divisor
        self.size_divisor = size_divisor

        # in test mode or not
        self.test_mode = test_mode

        # set group flag for the sampler
        if not self.test_mode:
            self._set_group_flag()

        # extra augmentation (training only)
        self.extra_aug = build_extra_aug(**extra_aug) if extra_aug is not None else None

        # image rescale if keep ratio
        self.resize_keep_ratio = resize_keep_ratio

        if class_split is not None:
            self.class_split = load_file(class_split)

        self.save_info = save_info

    def __len__(self):
        return len(self.img_infos)

    def load_annotations(self, ann_file, LT_ann_file=None):
        return load_file(ann_file)

    # ------------------------------------------------------------------
    # Image loading and transforms (replaces ImageTransform / Numpy2Tensor)
    # ------------------------------------------------------------------
    def _load_img(self, filename):
        """Load as a uint8 RGB tensor, 3 x H x W."""
        img = Image.open(osp.join(self.img_prefix, filename)).convert('RGB')
        return TF.pil_to_tensor(img)

    def _transform(self, img, scale, flip, keep_ratio):
        """img: uint8 tensor 3 x H x W. Returns float tensor and shape info,
        same steps as the old ImageTransform: resize, normalise, flip, pad."""
        h, w = img.shape[-2:]
        if keep_ratio:
            # fit inside (long_edge, short_edge), like mmcv.imrescale
            scale_factor = min(max(scale) / max(h, w), min(scale) / min(h, w))
            new_h, new_w = int(h * scale_factor + 0.5), int(w * scale_factor + 0.5)
        else:
            # exact size; mmcv scale is (w, h)
            new_w, new_h = scale
            w_scale, h_scale = new_w / w, new_h / h
            scale_factor = np.array([w_scale, h_scale, w_scale, h_scale], dtype=np.float32)
        img = TF.resize(img, [new_h, new_w], antialias=True)
        img_shape = (new_h, new_w, 3)

        img = TF.to_dtype(img, torch.float32, scale=True)    # uint8 -> float in [0, 1]
        img = TF.normalize(img, self.mean, self.std)
        if flip:
            img = TF.horizontal_flip(img)
        if self.size_divisor is not None:
            d = self.size_divisor
            pad_h = int(np.ceil(new_h / d)) * d - new_h
            pad_w = int(np.ceil(new_w / d)) * d - new_w
            img = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)  # left, top, right, bottom
            pad_shape = (new_h + pad_h, new_w + pad_w, 3)
        else:
            pad_shape = img_shape
        return img, img_shape, pad_shape, scale_factor

    # ------------------------------------------------------------------
    # Statistics helpers (unchanged except mmcv calls)
    # ------------------------------------------------------------------
    def get_index_dic(self, list=False, get_labels=False):
        """ build a dict with class as key and img_ids as values
        :return: dict()
        """
        if self.single_label:
            return

        num_classes = len(self.get_ann_info(0)['labels'])
        gt_labels = []
        idx2img_id = []
        img_id2idx = dict()
        co_labels = [[] for _ in range(num_classes)]
        condition_prob = np.zeros([num_classes, num_classes])

        if list:
            index_dic = [[] for i in range(num_classes)]
        else:
            index_dic = {i: [] for i in range(num_classes)}

        for i, img_info in enumerate(self.img_infos):
            img_id = img_info['id']
            label = self.get_ann_info(i)['labels']
            gt_labels.append(label)
            idx2img_id.append(img_id)
            img_id2idx[img_id] = i
            for idx in np.where(np.asarray(label) == 1)[0]:
                index_dic[idx].append(i)
                co_labels[idx].append(label)

        for cla in range(num_classes):
            cls_labels = co_labels[cla]
            num = len(cls_labels)
            condition_prob[cla] = np.sum(np.asarray(cls_labels), axis=0) / num

        ''' save original dataset statistics, run once!'''
        if self.save_info:
            self._save_info(gt_labels, img_id2idx, idx2img_id, condition_prob)

        if get_labels:
            return index_dic, co_labels
        else:
            return index_dic

    def get_class_instance_num(self):
        gt_labels = [self.get_ann_info(i)['labels'] for i in range(len(self.img_infos))]
        return np.sum(gt_labels, 0)

    def get_ann_info(self, idx):
        return self.img_infos[idx]['ann']

    def _filter_imgs(self, min_size=32):
        """Filter images too small."""
        return [i for i, info in enumerate(self.img_infos)
                if min(info['width'], info['height']) >= min_size]

    def _set_group_flag(self):
        """Images with aspect ratio greater than 1 are group 1, otherwise group 0."""
        self.flag = np.zeros(len(self), dtype=np.uint8)
        for i in range(len(self)):
            if 'width' not in self.img_infos[0].keys():
                self.flag[i] = i % 2
                continue
            img_info = self.img_infos[i]
            if img_info['width'] / img_info['height'] > 1:
                self.flag[i] = 1
            elif img_info['width'] / img_info['height'] == 1:
                self.flag[i] = i % 2

    def _rand_another(self, idx):
        pool = np.where(self.flag == self.flag[idx])[0]
        return np.random.choice(pool)

    # ------------------------------------------------------------------
    # Getting items
    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_img(idx)
        while True:
            data = self.prepare_train_img(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            return data

    def prepare_train_img(self, idx):
        img_info = self.img_infos[idx]
        img = self._load_img(img_info['filename'])

        gt_labels = self.get_ann_info(idx)['labels']

        # extra augmentation (labels are not changed)
        if self.extra_aug is not None:
            img = self.extra_aug(img)

        flip = np.random.rand() < self.flip_ratio
        img_scale = random_scale(self.img_scales, self.multiscale_mode)
        img, img_shape, pad_shape, scale_factor = self._transform(
            img, img_scale, flip, keep_ratio=self.resize_keep_ratio)

        ori_shape = (img_info['height'], img_info['width'], 3)
        img_meta = dict(
            ori_shape=ori_shape,
            img_shape=img_shape,
            pad_shape=pad_shape,
            scale_factor=scale_factor,
            flip=flip)
        return dict(
            img=img,
            img_meta=img_meta,
            gt_labels=torch.as_tensor(np.asarray(gt_labels)))

    def prepare_test_img(self, idx):
        """Prepare an image for testing (multi-scale and flipping)"""
        img_info = self.img_infos[idx]
        img = self._load_img(img_info['filename'])
        ori_shape = (img_info['height'], img_info['width'], 3)

        def prepare_single(img, scale, flip):
            _img, img_shape, pad_shape, scale_factor = self._transform(
                img, scale, flip, keep_ratio=self.resize_keep_ratio)
            _img_meta = dict(
                ori_shape=ori_shape,
                img_shape=img_shape,
                pad_shape=pad_shape,
                scale_factor=scale_factor,
                flip=flip)
            return _img, _img_meta

        imgs = []
        img_metas = []
        for scale in self.img_scales:
            _img, _img_meta = prepare_single(img, scale, False)
            imgs.append(_img)
            img_metas.append(_img_meta)
            if self.flip_ratio > 0:
                _img, _img_meta = prepare_single(img, scale, True)
                imgs.append(_img)
                img_metas.append(_img_meta)

        return dict(img=imgs, img_meta=img_metas)

    def prepare_raw_img(self, idx):
        img_info = self.img_infos[idx]
        img = self._load_img(img_info['filename'])

        _, img_shape, pad_shape, scale_factor = self._transform(
            img, self.img_scales[0], flip=False, keep_ratio=self.resize_keep_ratio)
        img_meta = dict(
            ori_shape=(img_info['height'], img_info['width'], 3),
            img_shape=img_shape,
            pad_shape=pad_shape,
            scale_factor=scale_factor,
            flip=False)

        # note: img is now a uint8 RGB tensor (3 x H x W), not a BGR numpy array
        return dict(img=img, img_meta=img_meta)

    # ------------------------------------------------------------------
    # Saving dataset statistics
    # ------------------------------------------------------------------
    def _save_info(self, gt_labels, img_id2idx, idx2img_id, condition_prob):
        '''save info for later training'''
        ''' save original gt_labels '''
        save_data = dict(gt_labels=gt_labels, img_id2idx=img_id2idx, idx2img_id=idx2img_id)
        if 'coco' in self.ann_file:
            path = './appendix/coco/terse_gt_2017.pkl'
        elif 'VOC' in self.ann_file:
            path = './appendix/VOCdevkit/terse_gt_2012.pkl'
        else:
            raise NameError

        if not osp.exists(path):
            dump_file(save_data, path)
            print('key info saved at {}!'.format(path))
        else:
            print('already exist, won\'t overwrite!')

        ''' save long tail information '''
        class_freq = np.sum(gt_labels, axis=0)
        neg_class_freq = np.shape(gt_labels)[0] - class_freq
        save_data = dict(gt_labels=gt_labels, class_freq=class_freq,
                         neg_class_freq=neg_class_freq, condition_prob=condition_prob)
        if 'coco' in self.ann_file:
            path = './appendix/coco/longtail2017/class_freq.pkl'
        elif 'VOC' in self.ann_file:
            path = './appendix/VOCdevkit/longtail2012/class_freq.pkl'
        else:
            raise NameError

        if not osp.exists(path):
            dump_file(save_data, path)
            print('key info saved at {}!'.format(path))
        else:
            print('already exist, won\'t overwrite!')
        exit()