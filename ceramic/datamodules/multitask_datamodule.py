import functools

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torch.utils.data.dataset import ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import WeightedRandomSampler
import torch
from . import _datamodules


class MTDataModule(LightningDataModule):
    def __init__(self, _config, dist=False):
        datamodule_keys = _config["datasets"]
        assert len(datamodule_keys) > 0
        super().__init__()
        self.dm_keys = datamodule_keys
        self.dm_dicts = {key: _datamodules[key](
            _config) for key in datamodule_keys}
        self.dms = [v for k, v in self.dm_dicts.items()]

        self.batch_size = self.dms[0].batch_size
        # Set batch size to 64 for better performance
        self.batch_size =16
        print('BATCH SIZE multitask_datamodule: ', self.batch_size)
        self.vocab_size = self.dms[0].vocab_size
        self.num_workers = self.dms[0].num_workers

        self.dist = dist
        self.dist = False

    def prepare_data(self):
        for dm in self.dms:
            dm.prepare_data()

    def setup(self, stage):
        for dm in self.dms:
            dm.setup(stage)
        self.train_dataset = ConcatDataset(
            [dm.train_dataset for dm in self.dms])
        self.val_dataset = ConcatDataset([dm.val_dataset for dm in self.dms])
        self.test_dataset = ConcatDataset([dm.test_dataset for dm in self.dms])
        self.tokenizer = self.dms[0].tokenizer

        self.collate = functools.partial(
            self.dms[0].train_dataset.collate, mlm_collator=self.dms[0].mlm_collator,
        )

    def train_dataloader(self):
        print('train dataset size: ', len(self.train_dataset))
        # Print a sample from the train_dataset
        try:
            sample = self.train_dataset[0]
            print("Sample from train_dataset[0]:")
            print({k: (v.shape if hasattr(v, 'shape') else type(v)) for k, v in sample.items()})
        except Exception as e:
            print(f"Error accessing train_dataset[0]: {e}")
            import traceback
            traceback.print_exc()

        loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            # num_workers=self.num_workers,
            num_workers=0,
            persistent_workers=False,
            pin_memory=True,
            collate_fn=self.collate,
        )
        print("\nTesting DataLoader iteration MTDM...")
        try:
            print("Getting iterator...")
            iterator = iter(loader)
            print("Getting first batch...")
            first_batch = next(iterator)
            print("Successfully loaded first batch")
            print(f"First batch keys: {first_batch.keys()}")
            print(f"First batch shapes: {[(k, v.shape if torch.is_tensor(v) else type(v)) for k, v in first_batch.items()]}")
            print("Full first batch (after collation):")
            for k, v in first_batch.items():
                if torch.is_tensor(v):
                    print(f"  {k}: shape={v.shape}, dtype={v.dtype}, device={v.device}, first elem={v.flatten()[0] if v.numel() > 0 else 'empty'}")
                else:
                    print(f"  {k}: type={type(v)}, value={v if isinstance(v, (int, float, str)) else str(v)[:200]}")
        except Exception as e:
            print(f"Error in DataLoader iteration: {str(e)}")
            import traceback
            traceback.print_exc()
            raise  # Re-raise the exception to see the full error

        return loader

    def val_dataloader(self, batch_size=None):
        loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size if batch_size is not None else self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True,
            pin_memory=True,
            collate_fn=self.collate,
        )
        return loader

    def test_dataloader(self):
        loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True,
            pin_memory=True,
            collate_fn=self.collate,
        )
        return loader
