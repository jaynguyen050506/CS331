r""" Dataloader builder for few-shot semantic segmentation dataset  """
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np


class FSSDataset:

    @classmethod
    def initialize(cls, img_size, datapath, use_original_imgsize):
        cls.datapath = datapath
        cls.use_original_imgsize = use_original_imgsize

        if img_size is None:
            cls.transform = transforms.Compose([
                transforms.ToTensor()
            ])

        else:
            cls.transform = transforms.Compose([
                transforms.Resize(size=(img_size, img_size)),
                transforms.ToTensor()
            ])


    @classmethod
    def build_dataloader(cls, benchmark, bsz, nworker, fold, split, shot=1):
        if benchmark == 'coco':
            from .coco import DatasetCOCO as DatasetCls
        elif benchmark == 'pascal':
            from .pascal import DatasetPASCAL as DatasetCls
        elif benchmark == 'fss':
            from .fss import DatasetFSS as DatasetCls
        elif benchmark == 'paco_part':
            from .paco_part import DatasetPACOPart as DatasetCls
        elif benchmark == 'pascal_part':
            from .pascal_part import DatasetPASCALPart as DatasetCls
        elif benchmark == 'lvis':
            from .lvis import DatasetLVIS as DatasetCls
        elif benchmark == 'dis':
            from .dis import DatasetDIS as DatasetCls
        else:
            raise KeyError(f'Unknown benchmark: {benchmark}')

        # Force randomness during training for diverse episode combinations
        # Freeze randomness during testing for reproducibility
        shuffle = split == 'trn'
        nworker = nworker if split == 'trn' else 0
        np.random.seed(42)
        dataset = DatasetCls(cls.datapath, fold=fold, transform=cls.transform, split=split, shot=shot, use_original_imgsize=cls.use_original_imgsize)
        dataloader = DataLoader(dataset, batch_size=bsz, shuffle=shuffle, num_workers=nworker)

        return dataloader
