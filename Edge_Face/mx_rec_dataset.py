import mxnet as mx
from mxnet import recordio, image
import torch
from torch.utils.data import Dataset
import os
import numpy as np

class MXRecDataset(Dataset):
    def __init__(self, rec_path, transform=None , is_train =True):
        super().__init__()
        self.rec_path = rec_path
        self.idx_path = rec_path + ".idx"
        self.rec_path_full = rec_path + ".rec"
        assert os.path.exists(self.rec_path_full), f"{self.rec_path_full} not found"
        assert os.path.exists(self.idx_path), f"{self.idx_path} not found"

        self.imgrec = recordio.MXIndexedRecordIO(self.idx_path, self.rec_path_full, 'r')
        self.keys = list(self.imgrec.keys)
        self.transform = transform

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        record = self.imgrec.read_idx(self.keys[idx])
        header, img = recordio.unpack(record)

        label = int(header.label)
        img = image.imdecode(img).asnumpy()  # HWC, BGR

        # Convert BGR to RGB
        img = img[..., ::-1]

        if self.transform:
            img = self.transform(mx.nd.array(img)).asnumpy()

        img = torch.tensor(img).permute(2, 0, 1).float()  # CHW format
        return img, label
