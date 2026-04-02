# encoding: utf-8
"""
Ship ReID Dataset
"""
import os
import warnings
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.bases import ImageDataset

@DATASET_REGISTRY.register()
class Ship(ImageDataset):
    dataset_name = "ship"
    dataset_dir = "Warships-ReID"

    def __init__(self, root='../../../datasets', **kwargs):
        self.root = root
        self.dataset_dir = os.path.join(self.root, self.dataset_dir)

        self.train_dir = os.path.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = os.path.join(self.dataset_dir, 'query')
        self.gallery_dir = os.path.join(self.dataset_dir, 'bounding_box_test')

        required_files = [
            self.dataset_dir,
            self.train_dir,
            self.query_dir,
            self.gallery_dir,
        ]
        self.check_before_run(required_files)

        train = self.process_dir(self.train_dir)
        query = self.process_dir(self.query_dir, is_train=False)
        gallery = self.process_dir(self.gallery_dir, is_train=False)

        super(Ship, self).__init__(train, query, gallery, **kwargs)

    def process_dir(self, dir_path, is_train=True):
        img_paths = os.listdir(dir_path)
        dataset = []

        for img_path in img_paths:
            parts = img_path.split('_')
            pid = parts[0]
            camid = parts[1][1:2]

            if is_train:
                pid = f"{self.dataset_name}_{pid}"
                camid = f"{self.dataset_name}_{camid}"
            else:
                pid = int(pid)
                camid = int(camid)

            img_full_path = os.path.join(dir_path, img_path)
            dataset.append((img_full_path, pid, camid))

        return dataset