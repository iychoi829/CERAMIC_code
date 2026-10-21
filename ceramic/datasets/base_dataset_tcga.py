import random
import torch
import io
import os
import numpy as np
import pandas as pd
from PIL import Image


class BaseDatasetTCGA(torch.utils.data.Dataset):
    def __init__(
        self,
        data_dir: str,
        transform_keys: list,
        text_column_name: str = "text",
        remove_duplicate=True,
        max_text_len=1024,
        draw_false_text=0,
        names: list = [],
        missing_ratio={},
        missing_type={},
    ):
        """
        data_dir : where dataset file (CSV) lives
        transform_keys : keys for generating augmented views of omics data (if needed)
        text_column_name : column name for text data
        """
        super().__init__()

        self.transform_keys = transform_keys
        self.text_column_name = text_column_name
        self.names = names
        self.max_text_len = max_text_len
        self.draw_false_text = draw_false_text

        if len(names) != 0:
            # Load CSV files and concatenate them
            dataframes = []
            self.table_names = []
            print('names: ', names)
            for name in names:
                if not (data_dir and os.path.isdir(data_dir)):
                    raise FileNotFoundError(
                        f"data_root must point at the assembled TCGA CSV directory (got {data_dir!r})")
                csv_path = os.path.join(data_dir, f"{name}.csv")
                print(f"Looking for CSV file at: {csv_path}")
                if os.path.isfile(csv_path):
                    print(f"Found CSV file: {csv_path}")
                    df = pd.read_csv(csv_path)
                    dataframes.append(df)
                    self.table_names += [name] * len(df)
                else:
                    print(f"CSV file not found: {csv_path}")

            if dataframes:
                self.df = pd.concat(dataframes, ignore_index=True)
                print(f"Loaded DataFrame with shape: {self.df.shape}")

                # Extract text data
                if text_column_name in self.df.columns:
                    print(f"Found text column: {text_column_name}")
                    self.all_texts = self.df[text_column_name].fillna("").tolist()
                    self.all_texts = [
                        np.array([text], dtype=object) for text in self.all_texts
                    ]
                    if remove_duplicate:
                        self.all_texts = [list(set(texts)) for texts in self.all_texts]
                else:
                    print(f"Text column '{text_column_name}' not found in DataFrame")
                    print(f"Available columns: {self.df.columns.tolist()}")
                    self.all_texts = []

                # Extract and preprocess omics data
                # Exclude known non-omics columns; everything else is a protein/omics feature
                non_omics_cols = {'patient_filename', 'text', 'patient_id', 'patient_id_clean',
                                  'tumor_type', 'image_count', 'image_path', 'cancer_type_from_image',
                                  'days_to_death', 'days_to_last_followup', 'tumor_type_match',
                                  'time', 'event', 'OS', 'OS.time', 'PFI', 'PFI.time', 'has_wsi',
                                  'age_at_initial_pathologic_diagnosis', 'gender'}
                omics_columns = [c for c in self.df.columns if c not in non_omics_cols]
                print(f"Processing {len(omics_columns)} omics columns")

                # Create a copy of the omics data for preprocessing
                omics_df = self.df[omics_columns].copy()

                # Print data types of columns
                print("Column data types before conversion:")
                print(omics_df.dtypes.value_counts())

                # Convert all columns to numeric, coercing errors to NaN
                for col in omics_columns:
                    omics_df[col] = pd.to_numeric(omics_df[col], errors='coerce')

                # Fill NaN values with 0
                omics_df = omics_df.fillna(0)

                # Convert to float32 to save memory
                self.omics_data = omics_df.astype(np.float32).values

                print("Omics data shape:", self.omics_data.shape)
                print("Omics data type:", self.omics_data.dtype)

            else:
                self.df = pd.DataFrame()
                self.all_texts = []
                self.omics_data = np.array([])

        else:
            self.df = pd.DataFrame()
            self.all_texts = []
            self.omics_data = np.array([])

        self.index_mapper = dict()

        if text_column_name != "":
            for i, texts in enumerate(self.all_texts):
                self.index_mapper[i] = (i, 0) if texts else (i, None)
        else:
            for i in range(len(self.df)):
                self.index_mapper[i] = (i, None)

        print(f"Length of index_mapper: {len(self.index_mapper)}")

    @property
    def corpus(self):
        return [text for texts in self.all_texts for text in texts]

    def __len__(self):
        return len(self.index_mapper)

    def get_omics(self, index):
        """Get omics data for a specific index"""
        index, _ = self.index_mapper[index]

        if index >= len(self.omics_data):
            # Return zeros if index is out of bounds
            return {"omics": torch.zeros(self.omics_data.shape[1], dtype=torch.float32)}

        # Get preprocessed omics data
        omics_features = self.omics_data[index]
        omics_tensor = torch.tensor(omics_features, dtype=torch.float32)

        return {
            "omics": omics_tensor,
            "img_index": index,  # keep naming consistent with BaseDataset
            "cap_index": self.index_mapper[index][1],
            "raw_index": index,
        }

    def get_text(self, raw_index):
        index, caption_index = self.index_mapper[raw_index]
        try:
            text = self.all_texts[index][caption_index]
            if not isinstance(text, str):  # Ensure text is a string
                raise ValueError("Invalid text type")
        except (IndexError, ValueError, TypeError):
            print('text is empty')
            text = ""

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_special_tokens_mask=True,
        )

        return {
            "text": (text, encoding),
            "img_index": index,
            "cap_index": caption_index,
            "raw_index": raw_index,
        }

    def collate(self, batch, mlm_collator=None):
        batch_size = len(batch)
        keys = set([key for b in batch for key in b.keys()])
        dict_batch = {k: [dic[k] if k in dic else None for dic in batch] for k in keys}

        # Handle omics data
        if "omics" in dict_batch:
            omics_tensors = dict_batch["omics"]
            # Get the dimensionality of omics features
            omics_dim = omics_tensors[0].shape[0] if omics_tensors[0] is not None else 0

            # Create a tensor to hold all omics data
            omics_batch = torch.zeros(batch_size, omics_dim, dtype=torch.float32)

            for i, omics in enumerate(omics_tensors):
                if omics is not None:
                    omics_batch[i] = omics

            dict_batch["omics"] = omics_batch

        # Handle image data (stack feature vectors into [B, D])
        if "image" in dict_batch:
            images = dict_batch["image"]
            if all(torch.is_tensor(img) for img in images):
                dict_batch["image"] = torch.stack(images)

        # Handle numeric data (label, time, event, missing_type)
        if "label" in dict_batch:
            labels = dict_batch["label"]
            if all(torch.is_tensor(l) for l in labels):
                dict_batch["label"] = torch.stack(labels)

        if "time" in dict_batch:
            times = dict_batch["time"]
            if all(torch.is_tensor(t) for t in times):
                dict_batch["time"] = torch.stack(times)

        if "event" in dict_batch:
            events = dict_batch["event"]
            if all(torch.is_tensor(e) for e in events):
                dict_batch["event"] = torch.stack(events)

        if "missing_type" in dict_batch:
            missing_types = dict_batch["missing_type"]
            # Handle both tensor and numeric types
            if all(isinstance(m, (int, float)) for m in missing_types):
                dict_batch["missing_type"] = torch.tensor(missing_types, dtype=torch.float)
            elif all(torch.is_tensor(m) for m in missing_types):
                dict_batch["missing_type"] = torch.stack(missing_types)

        # Iter2: text_embed is a plain tensor, stack separately and exclude from txt_keys.
        if "text_embed" in dict_batch:
            tes = dict_batch["text_embed"]
            if all(torch.is_tensor(t) for t in tes):
                dict_batch["text_embed"] = torch.stack(tes)

        # Handle text data (tokenized tuples) — exclude text_embed
        txt_keys = [
            k for k in list(dict_batch.keys())
            if "text" in k and k != "text_embed"
        ]
        if len(txt_keys) != 0:
            for txt_key in txt_keys:
                texts = [d[0] for d in dict_batch[txt_key]]
                encodings = [d[1] for d in dict_batch[txt_key]]
                input_ids_list = []
                attention_mask_list = []
                for encoding in encodings:
                    _input_ids = torch.tensor(encoding["input_ids"])
                    _attention_mask = torch.tensor(encoding["attention_mask"])
                    input_ids_list.append(_input_ids)
                    attention_mask_list.append(_attention_mask)

                max_len = max([ids.size(0) for ids in input_ids_list])
                padded_ids = torch.zeros(len(input_ids_list), max_len, dtype=torch.long)
                padded_attention = torch.zeros(len(attention_mask_list), max_len, dtype=torch.long)
                for idx, (ids, mask) in enumerate(zip(input_ids_list, attention_mask_list)):
                    padded_ids[idx, :ids.size(0)] = ids
                    padded_attention[idx, :mask.size(0)] = mask

                dict_batch[txt_key] = texts
                dict_batch[f"{txt_key}_ids"] = padded_ids
                dict_batch[f"{txt_key}_masks"] = padded_attention
                dict_batch[f"{txt_key}_labels"] = torch.full_like(padded_ids, -100)

        return dict_batch
