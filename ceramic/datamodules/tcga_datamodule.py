from ceramic.datasets.tcga_dataset import TCGADataset
from .datamodule_base import BaseDataModule
from collections import defaultdict


class TCGADataModule(BaseDataModule):
    def __init__(self, _config):
        super().__init__(_config)
        # TCGA specific configurations
        self.omics_dim = _config.get("omics_dim", 1000)

    @property
    def dataset_cls(self):
        return TCGADataset

    @property
    def dataset_name(self):
        return "tcga"

    def set_train_dataset(self):
        self.train_dataset = self.dataset_cls(
            data_dir=self.data_dir,
            transform_keys=self.train_transform_keys,
            split="train",
            text_column_name="text",
            remove_duplicate=True,
            max_text_len=self.max_text_len,
            draw_false_text=self.draw_false_text,
            missing_info=self.missing_info
        )

    def set_val_dataset(self):
        self.val_dataset = self.dataset_cls(
            data_dir=self.data_dir,
            transform_keys=self.val_transform_keys,
            split="val",
            text_column_name="text",
            remove_duplicate=True,
            max_text_len=self.max_text_len,
            draw_false_text=self.draw_false_text,
            missing_info=self.missing_info
        )

    def set_test_dataset(self):
        self.test_dataset = self.dataset_cls(
            data_dir=self.data_dir,
            transform_keys=self.val_transform_keys,
            split="test",
            text_column_name="text",
            remove_duplicate=True,
            max_text_len=self.max_text_len,
            draw_false_text=self.draw_false_text,
            missing_info=self.missing_info
        )

    def setup(self, stage):
        super().setup(stage)
