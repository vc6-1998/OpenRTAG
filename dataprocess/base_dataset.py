import os
import os.path as osp

from utils.path import resolve_data_root


class NodeDataset:
    def __init__(self, root, name, k):
        self.k = k
        self.name = name.lower() if name != "papers100m" else "papers100M"
        root = str(resolve_data_root(root))
        self.root = osp.join(root, self.name)
        self.raw_dir = osp.join(self.root, "raw")
        self.processed_dir = osp.join(self.root, "processed")
        self.data = None
        self.train_idx, self.val_idx, self.test_idx, self.seed_idx, self.stopping_idx = None, None, None, None, None
        self.preprocess()

    @property
    def processed_file_paths(self):
        raise NotImplementedError

    def process(self):
        raise NotImplementedError

    def preprocess(self):
        if not osp.exists(self.processed_file_paths):
            print("Processing...")
            os.makedirs(self.processed_dir, exist_ok=True)
            self.process()
            print("Processing done!")
