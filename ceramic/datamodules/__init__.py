from .tcga_datamodule import TCGADataModule

# Registry used by MTDataModule (TCGA entry points).
_datamodules = {"tcga": TCGADataModule}

__all__ = ["TCGADataModule", "_datamodules"]
