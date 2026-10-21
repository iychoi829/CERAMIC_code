from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class Projector(nn.Module):
    """Iter1: 3-layer MLP with LayerNorm+GELU+Dropout (was 2-layer Linear+ReLU).

    Must match the Stage 1 Projector architecture so ckpt loads cleanly.
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OmicsEncoder(nn.Module):
    """Encodes omics data using MLP .

    Iter3 upgrade (ResidualMLP) is implemented as OmicsEncoderV3 below.
    """

    def __init__(self, input_dim: int, output_dim: int = 768):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OmicsEncoderV3(nn.Module):
    """Iter3: Residual MLP with N blocks for tabular/omics data.

    Uses pre-norm residual blocks with LayerNorm+GELU+Dropout. RealMLP-style
    tabular MLP (ICLR 2025). Default: 3 residual blocks.

    Incompatible with  checkpoints — requires fresh Stage 1.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 768,
        num_blocks: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.proj_in = nn.Linear(input_dim, output_dim)
        self.input_norm = nn.LayerNorm(output_dim)

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(output_dim),
                    nn.Linear(output_dim, output_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(output_dim * 2, output_dim),
                    nn.Dropout(dropout),
                )
                for _ in range(num_blocks)
            ]
        )
        self.out_norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(self.proj_in(x))
        for block in self.blocks:
            h = h + block(h)
        return self.out_norm(h)


class TextEncoder(nn.Module):
    """Generic HF text encoder for CERAMIC (BERT, ModernBERT, MedCPT, ...).

    switched from BertModel/BertTokenizer to AutoModel/AutoTokenizer so
    we can plug in any HuggingFace model (BioClinical-ModernBERT, MedCPT, etc.)
    via config.text_encoder_name. The pooled output matches the original
    attention-mask-weighted mean. Stage 1 must use the same model name.
    """

    def __init__(self, config: dict, device: Optional[torch.device] = None):
        super().__init__()
        # Prefer text_encoder_name ; fall back to bert_model (legacy) then default.
        model_name = (
            config.get("text_encoder_name")
            or config.get("bert_model")
            or config.get("tokenizer")
            or "bert-base-uncased"
        )
        self.model_name = model_name

        self.model = AutoModel.from_pretrained(model_name)
        if device is not None:
            self.model = self.model.to(device)

        # use_fast=True picks the model's native tokenizer (BPE for ModernBERT,
        # WordPiece for BERT, etc.) without us needing to special-case.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.max_text_len = config.get("max_text_len", 512)
        self.hidden_size = getattr(self.model.config, "hidden_size", 768)

    def forward(self, texts):
        """Encode raw text list into [B, hidden_size] pooled embeddings."""
        if not isinstance(texts, (list, tuple)):
            raise ValueError(
                "TextEncoder.forward expects a list/tuple of raw strings."
            )

        tokenizer_outputs = self.tokenizer(
            list(texts),
            padding="max_length",
            max_length=self.max_text_len,
            truncation=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        text_ids = tokenizer_outputs["input_ids"].to(device)
        attention_mask = tokenizer_outputs["attention_mask"].to(device)

        outputs = self.model(
            input_ids=text_ids,
            attention_mask=attention_mask,
            return_dict=True,
        ).last_hidden_state

        mask = attention_mask.unsqueeze(-1).to(outputs.dtype)
        pooled = (outputs * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        return pooled


