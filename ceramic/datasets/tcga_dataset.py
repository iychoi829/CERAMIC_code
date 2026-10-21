from .base_dataset_tcga import BaseDatasetTCGA
import pickle
import torch
import random
import os
import pandas as pd
import numpy as np
import pyarrow as pa
from transformers import AutoTokenizer


def get_pretrained_tokenizer(from_pretrained):
    # AutoTokenizer for any HF model (ModernBERT uses BPE, not WordPiece)
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            AutoTokenizer.from_pretrained(from_pretrained, use_fast=True)
        torch.distributed.barrier()
    return AutoTokenizer.from_pretrained(from_pretrained, use_fast=True)

class TCGADataset(BaseDatasetTCGA):
    def __init__(
        self,
        data_dir: str,
        transform_keys: list,
        split: str = "",
        text_column_name: str = "text",
        remove_duplicate: bool = True,
        max_text_len: int = 1024,
        draw_false_text: int = 0,
        missing_info: dict = {},
    ):
        assert split in ["train", "val", "test"]
        self.split = split

        # Per-cancer support: cancer_type in missing_info overrides CSV file naming
        cancer_type = missing_info.get('cancer_type', None)
        if cancer_type:
            prefix = f"tcga_{cancer_type}"
        else:
            prefix = "tcga"

        if split == "train":
            names = [f"{prefix}_train"]
        elif split == "val":
            names = [f"{prefix}_val"]
        elif split == "test":
            names = [f"{prefix}_test"]

        super().__init__(
            data_dir=data_dir,
            transform_keys=transform_keys,
            text_column_name=text_column_name,
            remove_duplicate=remove_duplicate,
            max_text_len=max_text_len,
            draw_false_text=draw_false_text,
            names=names,
        )

        # --- Iter2: cached text embeddings from PubMedBERT (or other encoder) ---
        # If cache/tcga_text_embeds_{encoder}.pt exists, load it once into memory
        # and serve via patient_id → Tensor[768] lookup in __getitem__.
        self.text_embed_cache = None
        text_encoder = missing_info.get("text_encoder", "pubmedbert") if isinstance(missing_info, dict) else "pubmedbert"
        self.text_encoder_key = text_encoder
        self.text_embed_dim = 768
        cache_path = os.path.join(os.environ.get("CERAMIC_ROOT", os.getcwd()), "cache", f"tcga_text_embeds_{text_encoder}.pt")
        if os.path.exists(cache_path):
            try:
                self.text_embed_cache = torch.load(
                    cache_path, map_location="cpu", weights_only=False
                )
                print(f"[TCGA] Loaded cached {text_encoder} text embeddings: {len(self.text_embed_cache)} entries")
            except Exception as e:
                print(f"[TCGA] Could not load {cache_path}: {e}")

        # --- WSI embedding loading via index ---
        self.wsi_index = None       # patient_id -> {file_idx, row_idx, embedding_shape}
        self.wsi_arrow_tables = {}  # file_idx -> pa.Table (lazy loaded)
        self.wsi_arrow_dir = None
        self.image_feature_dim = 1024  # UNI default

        # Try to find wsi_embedding_index.pkl relative to data_dir
        # data_dir is e.g. .../assembled/pan_cancer, index is at .../assembled/
        assembled_dir = os.path.dirname(data_dir.rstrip('/'))
        wsi_index_path = os.path.join(assembled_dir, 'wsi_embedding_index.pkl')
        if not os.path.exists(wsi_index_path):
            # Also try data_dir's parent's parent (in case per_cancer/<TYPE>)
            wsi_index_path = os.path.join(os.path.dirname(assembled_dir), 'wsi_embedding_index.pkl')

        if os.path.exists(wsi_index_path):
            with open(wsi_index_path, 'rb') as f:
                self.wsi_index = pickle.load(f)
            print(f"[WSI] Loaded embedding index: {len(self.wsi_index)} patients")
            # Infer arrow dir: go up from assembled to data/tcga/wsi_features/lab_rasool_uni
            tcga_root = assembled_dir
            # Walk up until we find wsi_features
            for _ in range(5):
                candidate = os.path.join(tcga_root, 'wsi_features', 'lab_rasool_uni')
                if os.path.isdir(candidate):
                    self.wsi_arrow_dir = candidate
                    break
                tcga_root = os.path.dirname(tcga_root)
            if self.wsi_arrow_dir:
                print(f"[WSI] Arrow dir: {self.wsi_arrow_dir}")
            else:
                print("[WSI] Warning: Could not find wsi_features/lab_rasool_uni directory")
        else:
            print(f"[WSI] No embedding index found at {wsi_index_path}")

        # Build patient_id -> df row index mapping for WSI lookup
        self.pid_column = None
        if not self.df.empty and 'patient_id' in self.df.columns:
            self.pid_column = 'patient_id'

        # Identify omics columns - all columns except known non-omics ones
        excluded_cols = ['patient_filename', 'text', 'patient_id', 'patient_id_clean',
                        'tumor_type', 'image_count', 'image_path', 'cancer_type_from_image',
                        'days_to_death', 'days_to_last_followup', 'tumor_type_match', 'time', 'event',
                        'OS', 'OS.time', 'PFI', 'PFI.time', 'has_wsi',
                        'age_at_initial_pathologic_diagnosis', 'gender']

        if not self.df.empty:
            self.omics_cols = [col for col in self.df.columns if col not in excluded_cols]

            # Create label mapping for cancer types
            self.df['tumor_type'] = self.df['tumor_type'].astype(str)
            unique_cancer_types = sorted(self.df['tumor_type'].unique())
            self.label_to_idx = {label: idx for idx, label in enumerate(unique_cancer_types)}
            self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}

            # Extract survival information
            if 'time' in self.df.columns and 'event' in self.df.columns:
                print("Survival data available for analysis")
                self.has_survival = True
            else:
                print("Survival data not available")
                self.has_survival = False
        else:
            self.omics_cols = []
            self.has_survival = False

        # Use BERT for text processing
        self.tokenizer = get_pretrained_tokenizer(
            "thomas-sounack/BioClinical-ModernBERT-base"
        )

        # missing modality control
        self.simulate_missing = missing_info.get('simulate_missing', False)
        missing_ratio = missing_info.get('ratio', {}).get(split, 0)
        mratio = str(missing_ratio).replace('.', '')
        missing_type = missing_info.get('type', {}).get(split, 'none')
        missing_table_root = missing_info.get('missing_table_root', '.')
        missing_table_name = f'{names[0]}_missing_{missing_type}_{mratio}.pt'
        missing_table_path = os.path.join(
            missing_table_root, missing_table_name)

        # Use total count to formulate missing table
        total_num = len(self.df)

        if os.path.exists(missing_table_path):
            missing_table = torch.load(missing_table_path)
            if len(missing_table) != total_num:
                print('missing table mismatched!')
                exit()
        else:
            print('missing table does not exist, creating one')
            missing_table = torch.zeros(total_num)

            if missing_ratio > 0:
                missing_index = random.sample(
                    range(total_num), int(total_num * missing_ratio))

                if missing_type == 'text':
                    missing_table[missing_index] = 1
                elif missing_type == 'omics':
                    missing_table[missing_index] = 2
                elif missing_type == 'image':
                    missing_table[missing_index] = 3
                elif missing_type == 'both':
                    # Randomly assign 1 (text missing), 2 (omics missing), or 3 (image missing)
                    random_values = torch.randint(1, 4, (len(missing_index),))
                    missing_table[missing_index] = random_values.float()

                torch.save(missing_table, missing_table_path)
            else:
                torch.save(missing_table, missing_table_path)

        self.missing_table = missing_table

    def _load_wsi_arrow_table(self, file_idx: int):
        """Lazy-load an Arrow shard and cache it."""
        if file_idx not in self.wsi_arrow_tables and self.wsi_arrow_dir:
            arrow_path = os.path.join(
                self.wsi_arrow_dir, f"data-{file_idx:05d}-of-00004.arrow"
            )
            if os.path.exists(arrow_path):
                self.wsi_arrow_tables[file_idx] = pa.ipc.open_stream(arrow_path).read_all()
        return self.wsi_arrow_tables.get(file_idx)

    def _get_wsi_embedding(self, patient_id: str) -> torch.Tensor:
        """Load UNI WSI embedding for a patient, mean-pool patches to [1024]."""
        if self.wsi_index is None or patient_id not in self.wsi_index:
            return torch.zeros(self.image_feature_dim, dtype=torch.float32)

        info = self.wsi_index[patient_id]
        table = self._load_wsi_arrow_table(info["file_idx"])
        if table is None:
            return torch.zeros(self.image_feature_dim, dtype=torch.float32)

        emb_bytes = table.column("embedding")[info["row_idx"]].as_py()
        shape = info["embedding_shape"]  # [num_patches, 1024]
        patches = np.frombuffer(emb_bytes, dtype=np.float32).reshape(shape)
        # Mean-pool across patches -> [1024]
        pooled = patches.mean(axis=0)
        return torch.tensor(pooled, dtype=torch.float32)

    def get_image(self, index):
        """Get WSI embedding for a specific index (UNI 1024d, mean-pooled)."""
        data_index, _ = self.index_mapper[index]

        if data_index >= len(self.df):
            return {"image": torch.zeros(self.image_feature_dim, dtype=torch.float32)}

        # Get patient_id and look up WSI embedding
        if self.pid_column and self.wsi_index is not None:
            patient_id = self.df.iloc[data_index][self.pid_column]
            emb = self._get_wsi_embedding(patient_id)
            return {"image": emb, "img_index": data_index}

        # Fallback: no WSI available
        return {"image": torch.zeros(self.image_feature_dim, dtype=torch.float32)}

    def get_omics_features(self, index):
        """Extract omics features from the DataFrame"""
        data_index, _ = self.index_mapper[index]

        if data_index >= len(self.df) or not self.omics_cols:
            # Return zeros if index is out of bounds or no omics columns
            return torch.zeros(1000)  # Default size, adjust as needed

        try:
            # Extract omics features
            omics_data = self.df.iloc[data_index][self.omics_cols].values

            # Handle numpy.object_ dtype by converting to float
            if omics_data.dtype == np.dtype('O'):
                # Convert each value to float, with NaN for non-convertible values
                float_omics = np.array([float(x) if isinstance(x, (int, float, str)) and not pd.isna(x) else np.nan for x in omics_data], dtype=np.float32)

                # Replace NaNs with zeros
                float_omics = np.nan_to_num(float_omics, nan=0.0)
                omics_tensor = torch.tensor(float_omics, dtype=torch.float32)
            else:
                # Already numeric data
                omics_tensor = torch.tensor(omics_data, dtype=torch.float32)

            return omics_tensor
        except Exception as e:
            print(f"Error processing omics data: {e}")
            print(f"Data index: {data_index}, Omics data shape: {omics_data.shape if hasattr(omics_data, 'shape') else 'unknown'}")
            print(f"Omics data dtype: {omics_data.dtype if hasattr(omics_data, 'dtype') else 'unknown'}")
            # Fallback to zeros
            return torch.zeros(len(self.omics_cols), dtype=torch.float32)

    def get_survival_data(self, index):
        """Extract survival data (time and event) for a sample"""
        data_index, _ = self.index_mapper[index]

        if not self.has_survival or data_index >= len(self.df):
            # Return default values if survival data not available
            return torch.tensor(0.0), torch.tensor(0)

        # Extract time and event
        time = float(self.df.iloc[data_index]['time'])
        event = int(self.df.iloc[data_index]['event'])

        return torch.tensor(time, dtype=torch.float32), torch.tensor(event, dtype=torch.long)

    def __getitem__(self, index):
        # Get the index for the raw data
        # print('tcga_datset.py line 310 getitem')
        # print('fetching index: ', index)
        data_index, _ = self.index_mapper[index]

        # Get the omics data
        omics_data = self.get_omics_features(index)

        # Get the image data
        image_data = self.get_image(index)["image"]

        # Handle text data with missing values
        if self.simulate_missing and self.missing_table[data_index] == 1:
            # print('missing text')
            # Text is missing
            text = ''
            encoding = self.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=self.max_text_len,
                return_special_tokens_mask=True,
            )
            text = (text, encoding)
        else:
            # Text is present
            text = self.get_text(index)["text"]

        # Handle omics data with missing values
        if self.simulate_missing and self.missing_table[data_index] == 2:
            # Omics is missing, replace with zeros
            # print('missing omics')
            omics_data = torch.zeros_like(omics_data)

        # Handle image data with missing values
        if self.simulate_missing and self.missing_table[data_index] == 3:
            # Image is missing, replace with zeros
            # print('missing image')
            image_data = torch.zeros_like(image_data)

        # Get the label (convert cancer type to index)
        if not self.df.empty and 'tumor_type' in self.df.columns:
            cancer_type = self.df.iloc[data_index]['tumor_type']
            label_idx = self.label_to_idx[cancer_type]
            labels = torch.tensor(label_idx, dtype=torch.long)
        else:
            labels = torch.tensor(0, dtype=torch.long)

        # Get survival data if available
        if self.has_survival:
            time, event = self.get_survival_data(index)
            survival_data = {"time": time, "event": event}
        else:
            survival_data = {"time": torch.tensor(0.0), "event": torch.tensor(0)}

        # Iter2: attach cached text embedding ONLY if cache file exists.
        # If no cache, do NOT add text_embed key so model falls back to
        # live text_encoder (via text_ids).
        result = {
            "omics": omics_data,
            "text": text,
            "image": image_data,
            "label": labels,
            "missing_type": self.missing_table[data_index].item(),
            **survival_data,
        }
        if self.text_embed_cache is not None:
            try:
                pid = str(self.df.iloc[data_index]["patient_id"])
                if pid in self.text_embed_cache:
                    te = self.text_embed_cache[pid]
                    if self.simulate_missing and self.missing_table[data_index] == 1:
                        te = torch.zeros_like(te)
                    result["text_embed"] = te.to(torch.float32)
            except Exception:
                pass
        return result
