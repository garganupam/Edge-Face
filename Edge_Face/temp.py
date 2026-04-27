# # import numbers
# # import os
# # import queue as Queue
# # import threading
# # from typing import Iterable
# # import mxnet as mx
# # import numpy as np
# # import torch
# # from functools import partial
# # from torch import distributed
# # from torch.utils.data import DataLoader, Dataset
# # from torchvision import transforms
# # from torchvision.datasets import ImageFolder
# # from utils.utils_distributed_sampler import DistributedSampler
# # from utils.utils_distributed_sampler import get_dist_info, worker_init_fn
# #
# #
# # def get_dataloader(
# #         root_dir,
# #         local_rank,
# #         batch_size,
# #         dali=False,
# #         dali_aug=False,
# #         seed=2048,
# #         num_workers=2,
# # ) -> Iterable:
# #     rec = os.path.join(root_dir, 'train.rec')
# #     idx = os.path.join(root_dir, 'train.idx')
# #     train_set = None
# #
# #     # Synthetic Dataset
# #     if root_dir == "synthetic":
# #         train_set = SyntheticDataset()
# #         dali = False
# #
# #     # MXNet RecordIO Dataset
# #     elif os.path.exists(rec) and os.path.exists(idx):
# #         train_set = MXFaceDataset(root_dir=root_dir, local_rank=local_rank)
# #
# #     # Image Folder Dataset
# #     else:
# #         transform = transforms.Compose([
# #             transforms.RandomHorizontalFlip(),
# #             transforms.ToTensor(),
# #             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
# #         ])
# #         train_set = ImageFolder(root_dir, transform)
# #
# #     # DALI
# #     if dali:
# #         return dali_data_iter(
# #             batch_size=batch_size, rec_file=rec, idx_file=idx,
# #             num_threads=2, local_rank=local_rank, dali_aug=dali_aug)
# #
# #     rank, world_size = get_dist_info()
# #     train_sampler = DistributedSampler(
# #         train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
# #
# #     if seed is None:
# #         init_fn = None
# #     else:
# #         init_fn = partial(worker_init_fn, num_workers=num_workers, rank=rank, seed=seed)
# #
# #     train_loader = DataLoaderX(
# #         local_rank=local_rank,
# #         dataset=train_set,
# #         batch_size=batch_size,
# #         sampler=train_sampler,
# #         num_workers=num_workers,
# #         pin_memory=True,
# #         drop_last=True,
# #         worker_init_fn=init_fn,
# #     )
# #
# #     return train_loader
# #
# #
# # def get_test_dataloader(
# #         root_dir,
# #         batch_size=128,
# #         num_workers=2,
# #         local_rank=0,
# #         dali_aug=False,  # Added dali_aug to control augmentations
# # ):
# #     rec = os.path.join(root_dir, 'test.rec')
# #     idx = os.path.join(root_dir, 'test.idx')
# #
# #     # Use the same dataset as during training (MXFaceDataset)
# #     test_set = MXFaceDataset(root_dir=root_dir, local_rank=local_rank, mode = 'test')
# #
# #     # DALI augmentation during test
# #     test_loader = dali_data_iter(
# #         batch_size=batch_size, rec_file=rec, idx_file=idx,
# #         num_threads=num_workers, local_rank=local_rank,
# #         dali_aug=dali_aug  # Apply DALI augmentation if needed
# #     )
# #
# #     return test_loader
# #
# #
# # class BackgroundGenerator(threading.Thread):
# #     def __init__(self, generator, local_rank, max_prefetch=6):
# #         super(BackgroundGenerator, self).__init__()
# #         self.queue = Queue.Queue(max_prefetch)
# #         self.generator = generator
# #         self.local_rank = local_rank
# #         self.daemon = True
# #         self.start()
# #
# #     def run(self):
# #         torch.cuda.set_device(self.local_rank)
# #         for item in self.generator:
# #             self.queue.put(item)
# #         self.queue.put(None)
# #
# #     def next(self):
# #         next_item = self.queue.get()
# #         if next_item is None:
# #             raise StopIteration
# #         return next_item
# #
# #     def __next__(self):
# #         return self.next()
# #
# #     def __iter__(self):
# #         return self
# #
# #
# # class DataLoaderX(DataLoader):
# #     def __init__(self, local_rank, **kwargs):
# #         super(DataLoaderX, self).__init__(**kwargs)
# #         self.stream = torch.cuda.Stream(local_rank)
# #         self.local_rank = local_rank
# #
# #     def __iter__(self):
# #         self.iter = super(DataLoaderX, self).__iter__()
# #         self.iter = BackgroundGenerator(self.iter, self.local_rank)
# #         self.preload()
# #         return self
# #
# #     def preload(self):
# #         self.batch = next(self.iter, None)
# #         if self.batch is None:
# #             return None
# #         with torch.cuda.stream(self.stream):
# #             for k in range(len(self.batch)):
# #                 self.batch[k] = self.batch[k].to(device=self.local_rank, non_blocking=True)
# #
# #     def __next__(self):
# #         torch.cuda.current_stream().wait_stream(self.stream)
# #         batch = self.batch
# #         if batch is None:
# #             raise StopIteration
# #         self.preload()
# #         return batch
# #
# #
# # class MXFaceDataset(Dataset):
# #     def __init__(self, root_dir, local_rank, mode = 'train'):
# #         super(MXFaceDataset, self).__init__()
# #         self.transform = transforms.Compose(
# #             [transforms.ToPILImage(),
# #              transforms.RandomHorizontalFlip(),
# #              transforms.ToTensor(),
# #              transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
# #              ])
# #         self.root_dir = root_dir
# #         self.local_rank = local_rank
# #         if mode == 'train':
# #             path_imgrec = os.path.join(root_dir, 'train.rec')
# #             path_imgidx = os.path.join(root_dir, 'train.idx')
# #         elif mode == 'test':
# #             path_imgrec = os.path.join(root_dir, 'test.rec')
# #             path_imgidx = os.path.join(root_dir, 'test.idx')
# #         else:
# #             raise ValueError(f"Unknown mode: {mode}")
# #         self.imgrec = mx.recordio.MXIndexedRecordIO(path_imgidx, path_imgrec, 'r')
# #         s = self.imgrec.read_idx(0)
# #         header, _ = mx.recordio.unpack(s)
# #         if header.flag > 0:
# #             self.header0 = (int(header.label[0]), int(header.label[1]))
# #             self.imgidx = np.array(range(1, int(header.label[0])))
# #         else:
# #             self.imgidx = np.array(list(self.imgrec.keys))
# #
# #     def __getitem__(self, index):
# #         idx = self.imgidx[index]
# #         s = self.imgrec.read_idx(idx)
# #         header, img = mx.recordio.unpack(s)
# #         label = header.label
# #         if not isinstance(label, numbers.Number):
# #             label = label[0]
# #         label = torch.tensor(label, dtype=torch.long)
# #         sample = mx.image.imdecode(img).asnumpy()
# #         if self.transform is not None:
# #             sample = self.transform(sample)
# #         return sample, label
# #
# #     def __len__(self):
# #         return len(self.imgidx)
# #
# #
# # class SyntheticDataset(Dataset):
# #     def __init__(self):
# #         super(SyntheticDataset, self).__init__()
# #         img = np.random.randint(0, 255, size=(112, 112, 3), dtype=np.int32)
# #         img = np.transpose(img, (2, 0, 1))
# #         img = torch.from_numpy(img).squeeze(0).float()
# #         img = ((img / 255) - 0.5) / 0.5
# #         self.img = img
# #         self.label = 1
# #
# #     def __getitem__(self, index):
# #         return self.img, self.label
# #
# #     def __len__(self):
# #         return 1000000
# #
# #
# # def dali_data_iter(
# #         batch_size: int, rec_file: str, idx_file: str, num_threads: int,
# #         initial_fill=32768, random_shuffle=True,
# #         prefetch_queue_depth=1, local_rank=0, name="reader",
# #         mean=(127.5, 127.5, 127.5),
# #         std=(127.5, 127.5, 127.5),
# #         dali_aug=False
# # ):
# #     rank: int = distributed.get_rank()
# #     world_size: int = distributed.get_world_size()
# #     import nvidia.dali.fn as fn
# #     import nvidia.dali.types as types
# #     from nvidia.dali.pipeline import Pipeline
# #     from nvidia.dali.plugin.pytorch import DALIClassificationIterator
# #
# #     def dali_random_resize(img, resize_size, image_size=112):
# #         img = fn.resize(img, resize_x=resize_size, resize_y=resize_size)
# #         img = fn.resize(img, size=(image_size, image_size))
# #         return img
# #     def dali_random_gaussian_blur(img, window_size):
# #         img = fn.gaussian_blur(img, window_size=window_size * 2 + 1)
# #         return img
# #     def dali_random_gray(img, prob_gray):
# #         saturate = fn.random.coin_flip(probability=1 - prob_gray)
# #         saturate = fn.cast(saturate, dtype=types.FLOAT)
# #         img = fn.hsv(img, saturation=saturate)
# #         return img
# #     def dali_random_hsv(img, hue, saturation):
# #         img = fn.hsv(img, hue=hue, saturation=saturation)
# #         return img
# #     def multiplexing(condition, true_case, false_case):
# #         neg_condition = condition ^ True
# #         return condition * true_case + neg_condition * false_case
# #
# #
# #     def dali_resize(images, height, width):
# #         return fn.resize(images, resize_x=width, resize_y=height)
# #
# #     condition_resize = fn.random.coin_flip(probability=0.1)
# #     size_resize = fn.random.uniform(range=(int(112 * 0.5), int(112 * 0.8)), dtype=types.FLOAT)
# #     condition_blur = fn.random.coin_flip(probability=0.2)
# #     window_size_blur = fn.random.uniform(range=(1, 2), dtype=types.INT32)
# #     condition_flip = fn.random.coin_flip(probability=0.5)
# #     condition_hsv = fn.random.coin_flip(probability=0.2)
# #     hsv_hue = fn.random.uniform(range=(0., 20.), dtype=types.FLOAT)
# #     hsv_saturation = fn.random.uniform(range=(1., 1.2), dtype=types.FLOAT)
# #
# #     pipe = Pipeline(
# #         batch_size=batch_size, num_threads=num_threads,
# #         device_id=local_rank, prefetch_queue_depth=prefetch_queue_depth)
# #     with pipe:
# #         jpegs, labels = fn.readers.mxnet(
# #             path=rec_file, index_path=idx_file, initial_fill=initial_fill,
# #             num_shards=world_size, shard_id=rank,
# #             random_shuffle=random_shuffle, pad_last_batch=False, name=name)
# #         images = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB)
# #
# #         if dali_aug:  # If augmentation is enabled, apply it
# #             images = fn.cast(images, dtype=types.UINT8)
# #             resized_images = dali_resize(images, 112, 112)  # Forced resizing to 112x112
# #             images = multiplexing(condition_resize, dali_random_resize(images, size_resize, image_size=112),
# #                                   resized_images)
# #             images = multiplexing(condition_blur, dali_random_gaussian_blur(images, window_size_blur), images)
# #             images = multiplexing(condition_hsv, dali_random_hsv(images, hsv_hue, hsv_saturation), images)
# #
# #         images = fn.crop_mirror_normalize(
# #             images, dtype=types.FLOAT, mean=mean, std=std, mirror=condition_flip)
# #         pipe.set_outputs(images, labels)
# #
# #     pipe.build()
# #     return DALIWarper(DALIClassificationIterator(pipelines=[pipe], reader_name=name))
# #
# #
# # # This is how the iterator class is used in the `dali_data_iter`
# # class DALIWarper:
# #     def __init__(self, iterator):
# #         self.iterator = iterator
# #
# #     def __iter__(self):
# #         return self
# #
# #     def __next__(self):
# #         return next(self.iterator)
#
#
# import numbers
# import os
# import queue as Queue
# import threading
# from typing import Iterable
# import mxnet as mx
# import numpy as np
# import torch
# from functools import partial
# from torch import distributed
# from torch.utils.data import DataLoader, Dataset
# from torchvision import transforms
# from torchvision.datasets import ImageFolder
# from utils.utils_distributed_sampler import DistributedSampler
# from utils.utils_distributed_sampler import get_dist_info, worker_init_fn
#
#
# def get_dataloader(
#         root_dir,
#         local_rank,
#         batch_size,
#         dali=False,
#         dali_aug=False,
#         seed=2048,
#         num_workers=2,
# ) -> Iterable:
#     rec = os.path.join(root_dir, 'train.rec')
#     idx = os.path.join(root_dir, 'train.idx')
#     train_set = None
#
#     # Synthetic Dataset
#     if root_dir == "synthetic":
#         train_set = SyntheticDataset()
#         dali = False
#
#     # MXNet RecordIO Dataset
#     elif os.path.exists(rec) and os.path.exists(idx):
#         train_set = MXFaceDataset(root_dir=root_dir, local_rank=local_rank)
#
#     # Image Folder Dataset
#     else:
#         transform = transforms.Compose([
#             transforms.RandomHorizontalFlip(),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
#         ])
#         train_set = ImageFolder(root_dir, transform)
#
#     # DALI
#     if dali:
#         return dali_data_iter(
#             batch_size=batch_size, rec_file=rec, idx_file=idx,
#             num_threads=2, local_rank=local_rank, dali_aug=dali_aug)
#
#     rank, world_size = get_dist_info()
#     train_sampler = DistributedSampler(
#         train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
#
#     if seed is None:
#         init_fn = None
#     else:
#         init_fn = partial(worker_init_fn, num_workers=num_workers, rank=rank, seed=seed)
#
#     train_loader = DataLoaderX(
#         local_rank=local_rank,
#         dataset=train_set,
#         batch_size=batch_size,
#         sampler=train_sampler,
#         num_workers=num_workers,
#         pin_memory=True,
#         drop_last=True,
#         worker_init_fn=init_fn,
#     )
#
#     return train_loader
#
#
# def get_test_dataloader(
#         root_dir,
#         batch_size=128,
#         num_workers=2,
#         local_rank=0,
#         dali_aug=False,
# ):
#     test_set = MXFaceDataset(root_dir=root_dir, local_rank=local_rank, mode='test')
#     rank, world_size = get_dist_info()
#     test_sampler = DistributedSampler(
#         test_set, num_replicas=world_size, rank=rank, shuffle=False, seed=2048)
#
#     test_loader = DataLoaderX(
#         local_rank=local_rank,
#         dataset=test_set,
#         batch_size=batch_size,
#         sampler=test_sampler,
#         num_workers=num_workers,
#         pin_memory=True,
#         drop_last=False,
#         worker_init_fn=partial(worker_init_fn, num_workers=num_workers, rank=rank, seed=2048),
#     )
#
#     return test_loader
#
#
# class BackgroundGenerator(threading.Thread):
#     def __init__(self, generator, local_rank, max_prefetch=6):
#         super(BackgroundGenerator, self).__init__()
#         self.queue = Queue.Queue(max_prefetch)
#         self.generator = generator
#         self.local_rank = local_rank
#         self.daemon = True
#         self.start()
#
#     def run(self):
#         torch.cuda.set_device(self.local_rank)
#         for item in self.generator:
#             self.queue.put(item)
#         self.queue.put(None)
#
#     def next(self):
#         next_item = self.queue.get()
#         if next_item is None:
#             raise StopIteration
#         return next_item
#
#     def __next__(self):
#         return self.next()
#
#     def __iter__(self):
#         return self
#
#
# class DataLoaderX(DataLoader):
#     def __init__(self, local_rank, **kwargs):
#         super(DataLoaderX, self).__init__(**kwargs)
#         self.stream = torch.cuda.Stream(local_rank)
#         self.local_rank = local_rank
#
#     def __iter__(self):
#         self.iter = super(DataLoaderX, self).__iter__()
#         self.iter = BackgroundGenerator(self.iter, self.local_rank)
#         self.preload()
#         return self
#
#     def preload(self):
#         self.batch = next(self.iter, None)
#         if self.batch is None:
#             return None
#         with torch.cuda.stream(self.stream):
#             for k in range(len(self.batch)):
#                 self.batch[k] = self.batch[k].to(device=self.local_rank, non_blocking=True)
#
#     def __next__(self):
#         torch.cuda.current_stream().wait_stream(self.stream)
#         batch = self.batch
#         if batch is None:
#             raise StopIteration
#         self.preload()
#         return batch
#
#
# class MXFaceDataset(Dataset):
#     def __init__(self, root_dir, local_rank, mode='train'):
#         super(MXFaceDataset, self).__init__()
#         if mode == 'train':
#             self.transform = transforms.Compose(
#                 [transforms.ToPILImage(),
#                  transforms.Resize((112, 112)),  # Enforce resize to 112x112
#                  transforms.RandomHorizontalFlip(),
#                  transforms.ToTensor(),
#                  transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
#                  ])
#         elif mode == 'test':
#             self.transform = transforms.Compose(
#                 [transforms.ToPILImage(),
#                  transforms.Resize((112, 112)),  # Enforce resize to 112x112
#                  transforms.ToTensor(),
#                  transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
#                  ])
#         else:
#             raise ValueError(f"Unknown mode: {mode}")
#         self.root_dir = root_dir
#         self.local_rank = local_rank
#         if mode == 'train':
#             path_imgrec = os.path.join(root_dir, 'train.rec')
#             path_imgidx = os.path.join(root_dir, 'train.idx')
#         elif mode == 'test':
#             path_imgrec = os.path.join(root_dir, 'test.rec')
#             path_imgidx = os.path.join(root_dir, 'test.idx')
#         self.imgrec = mx.recordio.MXIndexedRecordIO(path_imgidx, path_imgrec, 'r')
#         s = self.imgrec.read_idx(0)
#         header, _ = mx.recordio.unpack(s)
#         if header.flag > 0:
#             self.header0 = (int(header.label[0]), int(header.label[1]))
#             self.imgidx = np.array(range(1, int(header.label[0])))
#         else:
#             self.imgidx = np.array(list(self.imgrec.keys))
#
#     def __getitem__(self, index):
#         idx = self.imgidx[index]
#         s = self.imgrec.read_idx(idx)
#         header, img = mx.recordio.unpack(s)
#         label = header.label
#         if not isinstance(label, numbers.Number):
#             label = label[0]
#         label = torch.tensor(label, dtype=torch.long)
#         sample = mx.image.imdecode(img).asnumpy()
#         if self.transform is not None:
#             sample = self.transform(sample)
#         return sample, label
#
#     def __len__(self):
#         return len(self.imgidx)
#
#
# class SyntheticDataset(Dataset):
#     def __init__(self):
#         super(SyntheticDataset, self).__init__()
#         img = np.random.randint(0, 255, size=(112, 112, 3), dtype=np.int32)
#         img = np.transpose(img, (2, 0, 1))
#         img = torch.from_numpy(img).squeeze(0).float()
#         img = ((img / 255) - 0.5) / 0.5
#         self.img = img
#         self.label = 1
#
#     def __getitem__(self, index):
#         return self.img, self.label
#
#     def __len__(self):
#         return 1000000
#
#
# def dali_data_iter(
#         batch_size: int, rec_file: str, idx_file: str, num_threads: int,
#         initial_fill=32768, random_shuffle=True,
#         prefetch_queue_depth=1, local_rank=0, name="reader",
#         mean=(127.5, 127.5, 127.5),
#         std=(127.5, 127.5, 127.5),
#         dali_aug=False
# ):
#     rank: int = distributed.get_rank()
#     world_size: int = distributed.get_world_size()
#     import nvidia.dali.fn as fn
#     import nvidia.dali.types as types
#     from nvidia.dali.pipeline import Pipeline
#     from nvidia.dali.plugin.pytorch import DALIClassificationIterator
#
#     def dali_random_resize(img, resize_size, image_size=112):
#         img = fn.resize(img, resize_x=resize_size, resize_y=resize_size)
#         img = fn.resize(img, size=(image_size, image_size))
#         return img
#     def dali_random_gaussian_blur(img, window_size):
#         img = fn.gaussian_blur(img, window_size=window_size * 2 + 1)
#         return img
#     def dali_random_gray(img, prob_gray):
#         saturate = fn.random.coin_flip(probability=1 - prob_gray)
#         saturate = fn.cast(saturate, dtype=types.FLOAT)
#         img = fn.hsv(img, saturation=saturate)
#         return img
#     def dali_random_hsv(img, hue, saturation):
#         img = fn.hsv(img, hue=hue, saturation=saturation)
#         return img
#     def multiplexing(condition, true_case, false_case):
#         neg_condition = condition ^ True
#         return condition * true_case + neg_condition * false_case
#
#
#     def dali_resize(images, height, width):
#         return fn.resize(images, resize_x=width, resize_y=height)
#
#     condition_resize = fn.random.coin_flip(probability=0.1)
#     size_resize = fn.random.uniform(range=(int(112 * 0.5), int(112 * 0.8)), dtype=types.FLOAT)
#     condition_blur = fn.random.coin_flip(probability=0.2)
#     window_size_blur = fn.random.uniform(range=(1, 2), dtype=types.INT32)
#     condition_flip = fn.random.coin_flip(probability=0.5)
#     condition_hsv = fn.random.coin_flip(probability=0.2)
#     hsv_hue = fn.random.uniform(range=(0., 20.), dtype=types.FLOAT)
#     hsv_saturation = fn.random.uniform(range=(1., 1.2), dtype=types.FLOAT)
#
#     pipe = Pipeline(
#         batch_size=batch_size, num_threads=num_threads,
#         device_id=local_rank, prefetch_queue_depth=prefetch_queue_depth)
#     with pipe:
#         jpegs, labels = fn.readers.mxnet(
#             path=rec_file, index_path=idx_file, initial_fill=initial_fill,
#             num_shards=world_size, shard_id=rank,
#             random_shuffle=random_shuffle, pad_last_batch=False, name=name)
#         images = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB)
#
#         if dali_aug:  # If augmentation is enabled, apply it
#             images = fn.cast(images, dtype=types.UINT8)
#             resized_images = dali_resize(images, 112, 112)  # Forced resizing to 112x112
#             images = multiplexing(condition_resize, dali_random_resize(images, size_resize, image_size=112),
#                                   resized_images)
#             images = multiplexing(condition_blur, dali_random_gaussian_blur(images, window_size_blur), images)
#             images = multiplexing(condition_hsv, dali_random_hsv(images, hsv_hue, hsv_saturation), images)
#
#         images = fn.crop_mirror_normalize(
#             images, dtype=types.FLOAT, mean=mean, std=std, mirror=condition_flip)
#         pipe.set_outputs(images, labels)
#
#     pipe.build()
#     return DALIWarper(DALIClassificationIterator(pipelines=[pipe], reader_name=name))
#
#
# class DALIWarper:
#     def __init__(self, iterator):
#         self.iterator = iterator
#
#     def __iter__(self):
#         return self
#
#     def __next__(self):
#         return next(self.iterator)


import numbers
import os
import queue as Queue
import threading
from typing import Iterable
import mxnet as mx
import numpy as np
import torch
from functools import partial
from torch import distributed
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from utils.utils_distributed_sampler import DistributedSampler
from utils.utils_distributed_sampler import get_dist_info, worker_init_fn


def get_dataloader(
        root_dir,
        local_rank,
        batch_size,
        dali=False,
        dali_aug=False,
        seed=2048,
        num_workers=2,
) -> Iterable:
    rec = os.path.join(root_dir, 'augment_test.rec')
    idx = os.path.join(root_dir, 'augment_test.idx')

    train_set = None

    # Synthetic Dataset
    if root_dir == "synthetic":
        train_set = SyntheticDataset()
        dali = False

    # MXNet RecordIO Dataset
    elif os.path.exists(rec) and os.path.exists(idx):
        train_set = MXFaceDataset(root_dir=root_dir, local_rank=local_rank, mode='train')

    # Image Folder Dataset
    else:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        train_set = ImageFolder(root_dir, transform)

    # DALI
    if dali:
        return dali_data_iter(
            batch_size=batch_size, rec_file=rec, idx_file=idx,
            num_threads=2, local_rank=local_rank, dali_aug=dali_aug)

    rank, world_size = get_dist_info()
    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)

    if seed is None:
        init_fn = None
    else:
        init_fn = partial(worker_init_fn, num_workers=num_workers, rank=rank, seed=seed)

    train_loader = DataLoaderX(
        local_rank=local_rank,
        dataset=train_set,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=init_fn,
    )

    return train_loader


def get_test_dataloader(
        root_dir,
        batch_size=128,
        num_workers=2,
        local_rank=0,
        dali_aug=False,
):
    test_set = MXFaceDataset(root_dir=root_dir, local_rank=local_rank, mode='test')
    print(f"Test dataset size: {len(test_set)}")
    if len(test_set) == 0:
        raise ValueError("Test dataset is empty. Check test.rec and test.idx files.")

    rank, world_size = get_dist_info()
    test_sampler = DistributedSampler(
        test_set, num_replicas=world_size, rank=rank, shuffle=False, seed=2048)
    print(f"Rank {rank}/{world_size}, Samples assigned: {len(test_sampler)}")

    # Enforce minimum batch size
    batch_size = max(batch_size, 16)

    test_loader = DataLoaderX(
        local_rank=local_rank,
        dataset=test_set,
        batch_size=batch_size,
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=partial(worker_init_fn, num_workers=num_workers, rank=rank, seed=2048),
    )

    print(f"Test loader batch size: {test_loader.batch_size}")
    return test_loader


class BackgroundGenerator(threading.Thread):
    def __init__(self, generator, local_rank, max_prefetch=6):
        super(BackgroundGenerator, self).__init__()
        self.queue = Queue.Queue(max_prefetch)
        self.generator = generator
        self.local_rank = local_rank
        self.daemon = True
        self.start()

    def run(self):
        torch.cuda.set_device(self.local_rank)
        for item in self.generator:
            self.queue.put(item)
        self.queue.put(None)

    def next(self):
        next_item = self.queue.get()
        if next_item is None:
            raise StopIteration
        return next_item

    def __next__(self):
        return self.next()

    def __iter__(self):
        return self


class DataLoaderX(DataLoader):
    def __init__(self, local_rank, **kwargs):
        super(DataLoaderX, self).__init__(**kwargs)
        self.stream = torch.cuda.Stream(local_rank)
        self.local_rank = local_rank

    def __iter__(self):
        self.iter = super(DataLoaderX, self).__iter__()
        self.iter = BackgroundGenerator(self.iter, self.local_rank)
        self.preload()
        return self

    def preload(self):
        self.batch = next(self.iter, None)
        if self.batch is None:
            return None
        with torch.cuda.stream(self.stream):
            for k in range(len(self.batch)):
                self.batch[k] = self.batch[k].to(device=self.local_rank, non_blocking=True)

    def __next__(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.batch
        if batch is None:
            raise StopIteration
        self.preload()
        return batch


class MXFaceDataset(Dataset):
    def __init__(self, root_dir, local_rank, mode='train'):
        super(MXFaceDataset, self).__init__()
        if mode == 'train':
            self.transform = transforms.Compose(
                [transforms.ToPILImage(),
                 transforms.Resize((112, 112)),
                 transforms.RandomHorizontalFlip(),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                 ])
        elif mode == 'test':
            self.transform = transforms.Compose(
                [transforms.ToPILImage(),
                 transforms.Resize((112, 112)),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                 ])
        else:
            raise ValueError(f"Unknown mode: {mode}")
        self.root_dir = root_dir
        self.local_rank = local_rank
        if mode == 'train':
            path_imgrec = os.path.join(root_dir, 'augment_train.rec')
            path_imgidx = os.path.join(root_dir, 'augment_train.idx')
        elif mode == 'test':
            path_imgrec = os.path.join(root_dir, 'augment_test.rec')
            path_imgidx = os.path.join(root_dir, 'augment_test.idx')

        if not os.path.exists(path_imgrec) or not os.path.exists(path_imgidx):
            raise FileNotFoundError(f"RecordIO files not found: {path_imgrec}, {path_imgidx}")

        self.imgrec = mx.recordio.MXIndexedRecordIO(path_imgidx, path_imgrec, 'r')
        s = self.imgrec.read_idx(0)
        header, _ = mx.recordio.unpack(s)
        if header.flag > 0:
            self.header0 = (int(header.label[0]), int(header.label[1]))
            self.imgidx = np.array(range(1, int(header.label[0])))
        else:
            self.imgidx = np.array(list(self.imgrec.keys))

        print(f"Dataset mode: {mode}, Number of samples: {len(self.imgidx)}")
        if len(self.imgidx) == 0:
            raise ValueError(f"No images found in {path_imgrec}")

    def __getitem__(self, index):
        idx = self.imgidx[index]
        s = self.imgrec.read_idx(idx)
        header, img = mx.recordio.unpack(s)
        label = header.label
        if not isinstance(label, numbers.Number):
            print(f"Sample {index}: Label is not a number, selecting first element: {label}")
            label = label[0]
        if not isinstance(label, (int, float)):
            raise ValueError(f"Invalid label at index {index}: {label}")
        label = int(label)  # Convert float to int
        if label < 0:
            raise ValueError(f"Negative label at index {index}: {label}")
        label_tensor = torch.tensor(label, dtype=torch.long)
        print(f"Sample {index}: Label={label}, Label tensor shape={label_tensor.shape}")  # Debug
        sample = mx.image.imdecode(img).asnumpy()
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, label_tensor

    def __len__(self):
        return len(self.imgidx)


class SyntheticDataset(Dataset):
    def __init__(self):
        super(SyntheticDataset, self).__init__()
        img = np.random.randint(0, 255, size=(112, 112, 3), dtype=np.int32)
        img = np.transpose(img, (2, 0, 1))
        img = torch.from_numpy(img).squeeze(0).float()
        img = ((img / 255) - 0.5) / 0.5
        self.img = img
        self.label = 1

    def __getitem__(self, index):
        return self.img, self.label

    def __len__(self):
        return 1000000


def dali_data_iter(
        batch_size: int, rec_file: str, idx_file: str, num_threads: int,
        initial_fill=32768, random_shuffle=True,
        prefetch_queue_depth=1, local_rank=0, name="reader",
        mean=(127.5, 127.5, 127.5),
        std=(127.5, 127.5, 127.5),
        dali_aug=False
):
    rank: int = distributed.get_rank()
    world_size: int = distributed.get_world_size()
    import nvidia.dali.fn as fn
    import nvidia.dali.types as types
    from nvidia.dali.pipeline import Pipeline
    from nvidia.dali.plugin.pytorch import DALIClassificationIterator

    def dali_random_resize(img, resize_size, image_size=112):
        img = fn.resize(img, resize_x=resize_size, resize_y=resize_size)
        img = fn.resize(img, size=(image_size, image_size))
        return img

    def dali_random_gaussian_blur(img, window_size):
        img = fn.gaussian_blur(img, window_size=window_size * 2 + 1)
        return img

    def dali_random_gray(img, prob_gray):
        saturate = fn.random.coin_flip(probability=1 - prob_gray)
        saturate = fn.cast(saturate, dtype=types.FLOAT)
        img = fn.hsv(img, saturation=saturate)
        return img

    def dali_random_hsv(img, hue, saturation):
        img = fn.hsv(img, hue=hue, saturation=saturation)
        return img

    def multiplexing(condition, true_case, false_case):
        neg_condition = condition ^ True
        return condition * true_case + neg_condition * false_case

    def dali_resize(images, height, width):
        return fn.resize(images, resize_x=width, resize_y=height)

    condition_resize = fn.random.coin_flip(probability=0.1)
    size_resize = fn.random.uniform(range=(int(112 * 0.5), int(112 * 0.8)), dtype=types.FLOAT)
    condition_blur = fn.random.coin_flip(probability=0.2)
    window_size_blur = fn.random.uniform(range=(1, 2), dtype=types.INT32)
    condition_flip = fn.random.coin_flip(probability=0.5)
    condition_hsv = fn.random.coin_flip(probability=0.2)
    hsv_hue = fn.random.uniform(range=(0., 20.), dtype=types.FLOAT)
    hsv_saturation = fn.random.uniform(range=(1., 1.2), dtype=types.FLOAT)

    pipe = Pipeline(
        batch_size=batch_size, num_threads=num_threads,
        device_id=local_rank, prefetch_queue_depth=prefetch_queue_depth)
    with pipe:
        jpegs, labels = fn.readers.mxnet(
            path=rec_file, index_path=idx_file, initial_fill=initial_fill,
            num_shards=world_size, shard_id=rank,
            random_shuffle=random_shuffle, pad_last_batch=False, name=name)
        images = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB)

        if dali_aug:
            images = fn.cast(images, dtype=types.UINT8)
            resized_images = dali_resize(images, 112, 112)
            images = multiplexing(condition_resize, dali_random_resize(images, size_resize, image_size=112),
                                  resized_images)
            images = multiplexing(condition_blur, dali_random_gaussian_blur(images, window_size_blur), images)
            images = multiplexing(condition_hsv, dali_random_hsv(images, hsv_hue, hsv_saturation), images)

        images = fn.crop_mirror_normalize(
            images, dtype=types.FLOAT, mean=mean, std=std, mirror=condition_flip)
        pipe.set_outputs(images, labels)

    pipe.build()
    return DALIWarper(DALIClassificationIterator(pipelines=[pipe], reader_name=name))


class DALIWarper:
    def __init__(self, iterator):
        self.iterator = iterator

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.iterator)