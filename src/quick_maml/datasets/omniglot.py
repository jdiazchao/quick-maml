import os
import torch
from pathlib import Path
from typing import Callable
from torchvision import transforms
from collections import OrderedDict
from torch.utils.data import IterableDataset
from torchvision.datasets.folder import default_loader


class OmniglotTask(IterableDataset):
    def __init__(
        self,
        dir: str | os.PathLike,
        n: int = 5,
        k: int = 1,
        q: int = 15,
        *,
        train: bool = True,
        shuffle: bool = True,
        loader_size: int = 16,
        transform: Callable = None,
        generator: torch.Generator = None
    ) -> None:
        self.dir = Path(dir)
        self.n, self.k = n, k
        self.q = k if q is None else q
        self.train = train
        self.shuffle = shuffle
        self.loader_size = loader_size
        self.transform = transform or transforms.ToTensor()
        self.generator = generator or torch.Generator()
        self.prime = torch.randint(0, torch.iinfo(torch.int32).max, (1,), generator=self.generator).item()
        self.loader = default_loader

        self.split_dir = self.dir / 'omniglot-py' / ('images_background' if train else 'images_evaluation')

        self.label_to_imgs = OrderedDict()
        for a in os.listdir(self.split_dir):
            a_dir = self.split_dir / a
            for c in os.listdir(a_dir):
                c_dir = a_dir / c
                imgs = list(c_dir.glob('*.png'))
                self.label_to_imgs[f"{a}_{c}"] = imgs

        self.labels = list(self.label_to_imgs.keys())

    def __len__(self):
        return self.loader_size

    def __iter__(self):
        if not self.shuffle:
            self.generator = torch.Generator().manual_seed(self.prime)
        for _ in range(len(self)):
            label_idxs = torch.randperm(len(self.labels), generator=self.generator)[:self.n].tolist()
            
            imgs_s, labels_s = [], []
            imgs_q, labels_q = [], []
            for alt_label, idx in enumerate(label_idxs):
                imgs = self.label_to_imgs[self.labels[idx]]
                sample_idxs = torch.randperm(len(imgs), generator=self.generator)
                idxs_s = sample_idxs[:self.k]
                idxs_q = sample_idxs[self.k:self.k+self.q]

                for i in idxs_s:
                    img = self.loader(imgs[i])
                    if self.transform:
                        img = self.transform(img)
                    imgs_s.append(img)
                    labels_s.append(alt_label)

                for i in idxs_q:
                    img = self.loader(imgs[i])
                    if self.transform:
                        img = self.transform(img)
                    imgs_q.append(img)
                    labels_q.append(alt_label)

            x_s, y_s = torch.stack(imgs_s), torch.tensor(labels_s)
            x_q, y_q = torch.stack(imgs_q), torch.tensor(labels_q)

            yield x_s, y_s, x_q, y_q