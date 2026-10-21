#!/usr/bin/env python
"""Run a fixed-checkpoint, pre-specified 30-patient TCGA case-study audit.

The cohort is selected without using model outputs: three patients from each
of the four largest eligible cancer cohorts and two from each of the next nine,
with deterministic event-status balancing (seed 20260725).  The existing main
case TCGA-E2-A1B4 is retained as a pre-specified anchor.  All cases use the same
optimizer-fixed Stage-2 checkpoint; no per-patient fitting is performed.
"""

from __future__ import annotations

import copy
import json
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr, wilcoxon


ROOT = Path(os.environ.get("CERAMIC_ROOT", Path(__file__).resolve().parents[2]))
CODE_DIR = ROOT
DATA_ROOT = Path(os.environ.get("CERAMIC_DATA", ROOT / "data"))
DATA_DIR = DATA_ROOT / "tcga/assembled/pan_cancer"
CASE_DIR = ROOT / "outputs/case_study"
OUT_DIR = CASE_DIR / "batch_30"
CHECKPOINT = CASE_DIR / "tcga_stage2_casestudy.pt"
TRAIN_PROFILE = DATA_DIR / "tcga_train.csv"
ASSIGNMENTS = ROOT / "outputs/interpretability/gsea_results/omics_codebook_assignments.npy"
MEANINGS = CASE_DIR / "archetype_meanings.json"
WSI_INDEX = DATA_ROOT / "tcga/assembled/wsi_embedding_index.pkl"
WSI_ARROW_DIR = DATA_ROOT / "tcga/wsi_features/lab_rasool_uni"
ANCHOR = "TCGA-E2-A1B4"
SEED = 20260725
BATCH_SIZE = int(os.environ.get("CASE_BATCH_SIZE", "24"))

OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE_DIR))
os.chdir(CODE_DIR)

from ceramic.config import ex  # noqa: E402
from ceramic.models.model_tcga import CeramicTCGAModuleV2  # noqa: E402


def build_config() -> dict:
    @ex.main
    def _capture(_config, image_input_dim=1024, omics_input_dim=216,
                 cancer_type=None, fusion_type="transformer"):
        return copy.deepcopy(_config)

    run = ex.run(
        named_configs=["task_tcga"],
        config_updates={
            "path_prefix": str(CODE_DIR),
            "data_root": str(DATA_DIR),
            "log_dir": "/tmp/ceramic-batch-case-study",
            "num_gpus": 1,
            "num_nodes": 1,
            "per_gpu_batchsize": BATCH_SIZE,
            "num_workers": 2,
            "precision": 32,
            "seed": 0,
            "max_epoch": 1,
            "max_steps": None,
            "fusion_type": "gated_xattn",
            "imputation_type": "gated",
            "text_encoder_name": "thomas-sounack/BioClinical-ModernBERT-base",
            "tokenizer": "thomas-sounack/BioClinical-ModernBERT-base",
            "omics_input_dim": 216,
            "image_input_dim": 1024,
            "max_text_len": 256,
            "ckpt_dir_name": os.environ.get("CASE_CKPT_DIR", "stage1"),
        },
    )
    return dict(run.result)


def load_fixed_checkpoint(model: torch.nn.Module) -> dict:
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    for name in (
        "fusion",
        "survival_head",
        "imputation_module",
        "text_projector",
        "img_projector",
        "omics_projector",
        "omics_encoder",
    ):
        getattr(model, name).load_state_dict(state[name])
    return {"val_cindex": float(state["val_cindex"]), "epoch": int(state["epoch"])}


class WSIStore:
    def __init__(self) -> None:
        with open(WSI_INDEX, "rb") as handle:
            self.index = pickle.load(handle)
        self.tables: dict[int, pa.Table] = {}

    def _table(self, file_idx: int) -> pa.Table:
        if file_idx not in self.tables:
            path = WSI_ARROW_DIR / f"data-{file_idx:05d}-of-00004.arrow"
            self.tables[file_idx] = pa.ipc.open_stream(path).read_all()
        return self.tables[file_idx]

    def embedding_and_metadata(self, patient_id: str) -> tuple[np.ndarray, dict]:
        info = self.index[patient_id]
        table = self._table(int(info["file_idx"]))
        row_idx = int(info["row_idx"])
        raw = table.column("embedding")[row_idx].as_py()
        shape = tuple(info["embedding_shape"])
        patches = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        metadata = {
            "gdc_file_id": table.column("id")[row_idx].as_py(),
            "slide_file_name": table.column("file_name")[row_idx].as_py(),
            "n_wsi_patches": int(shape[0]),
        }
        return patches.mean(axis=0).astype(np.float32), metadata


def choose_cases(test: pd.DataFrame, protein_columns: list[str], wsi_store: WSIStore) -> pd.DataFrame:
    eligible = (
        test["patient_id"].isin(wsi_store.index)
        & test["text"].fillna("").str.len().gt(100)
        & test[protein_columns].notna().all(axis=1)
    )
    pool = test.loc[eligible].copy()
    counts = pool["tumor_type"].value_counts()
    cancer_types = counts.head(13).index.tolist()
    targets = {cancer: (3 if rank < 4 else 2) for rank, cancer in enumerate(cancer_types)}
    rng = np.random.default_rng(SEED)
    chosen: list[pd.Series] = []

    for cancer in cancer_types:
        group = pool[pool["tumor_type"].eq(cancer)].copy()
        target = targets[cancer]
        picked_ids: list[str] = []
        if cancer == str(test.loc[test["patient_id"].eq(ANCHOR), "tumor_type"].iloc[0]):
            picked_ids.append(ANCHOR)

        # Event-balanced selection is based only on observed outcome status, not
        # on any model score or case-study validation metric.
        for event_value in (1, 0):
            if len(picked_ids) >= target:
                break
            candidates = group[
                group["OS"].eq(event_value) & ~group["patient_id"].isin(picked_ids)
            ]["patient_id"].to_numpy()
            if len(candidates):
                picked_ids.append(str(rng.choice(candidates)))

        remaining = group[~group["patient_id"].isin(picked_ids)]["patient_id"].to_numpy()
        if len(picked_ids) < target:
            extras = rng.choice(remaining, size=target - len(picked_ids), replace=False)
            picked_ids.extend(map(str, extras.tolist()))
        chosen.extend(group.set_index("patient_id").loc[picked_ids].reset_index().itertuples(index=False, name=None))

    columns = pool.columns.tolist()
    selected = pd.DataFrame(chosen, columns=columns)
    assert len(selected) == 30, len(selected)
    assert selected["patient_id"].nunique() == 30
    selected.insert(0, "selection_order", np.arange(1, 31))
    selected["selection_rule"] = selected["tumor_type"].map(
        lambda value: f"deterministic event-balanced sample; target n={targets[value]}"
    )
    return selected


@torch.no_grad()
def encode_texts(model: CeramicTCGAModuleV2, texts: list[str], device: torch.device) -> torch.Tensor:
    cache_path = OUT_DIR / "test_text_embeddings_bioclinical_modernbert.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.shape == (len(texts), 768):
            print("[cache] loaded", cache_path)
            return cached.float()

    outputs = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        outputs.append(model.text_encoder(batch).detach().cpu().float())
        print(f"[text] {min(start + len(batch), len(texts))}/{len(texts)}")
    result = torch.cat(outputs, dim=0)
    torch.save(result, cache_path)
    return result


@torch.no_grad()
def project_all(
    model: CeramicTCGAModuleV2,
    text_embeddings: torch.Tensor,
    image_embeddings: torch.Tensor,
    omics_values: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    text_projected, image_projected, omics_projected, hazards = [], [], [], []
    for start in range(0, len(text_embeddings), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(text_embeddings))
        text_p = model.text_projector(text_embeddings[start:stop].to(device))
        image_p = model.img_projector(image_embeddings[start:stop].to(device))
        omics_p = model.omics_projector(model.omics_encoder(omics_values[start:stop].to(device)))
        fused, _ = model.fusion(text_p, image_p, omics_p)
        hazard = model.survival_head(fused).reshape(-1)
        text_projected.append(text_p.cpu())
        image_projected.append(image_p.cpu())
        omics_projected.append(omics_p.cpu())
        hazards.append(hazard.cpu())
        print(f"[project] {stop}/{len(text_embeddings)}")
    return (
        torch.cat(text_projected),
        torch.cat(image_projected),
        torch.cat(omics_projected),
        torch.cat(hazards).numpy(),
    )


def archetype_protein_profiles(
    protein_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    train = pd.read_csv(TRAIN_PROFILE)
    values = train[protein_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    mean = np.nanmean(values, axis=0)
    sd = np.nanstd(values, axis=0)
    sd[sd == 0] = 1.0
    train_z = (values - mean) / sd
    assignments = np.load(ASSIGNMENTS)
    assert len(assignments) == len(train_z)
    profiles = np.full((256, len(protein_columns)), np.nan, dtype=float)
    for code_id in np.unique(assignments):
        profiles[int(code_id)] = np.nanmean(train_z[assignments == code_id], axis=0)
    cancer_profiles = {
        str(cancer): np.nanmean(train_z[train["tumor_type"].eq(cancer).to_numpy()], axis=0)
        for cancer in sorted(train["tumor_type"].unique())
    }
    return profiles, mean, sd, cancer_profiles


def fusion_diagnostics(model: CeramicTCGAModuleV2, modalities: list[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
    fusion = model.fusion
    matrix = np.zeros((3, 3), dtype=float)
    gate_means = []
    tokens = [value.unsqueeze(1) for value in modalities]
    with torch.no_grad():
        for query_idx in range(3):
            other_idx = [idx for idx in range(3) if idx != query_idx]
            others = torch.cat([tokens[idx] for idx in other_idx], dim=1)
            attn_out, attn_weight = fusion.cross_attns[query_idx](
                tokens[query_idx], others, others, need_weights=True
            )
            for local_idx, target_idx in enumerate(other_idx):
                matrix[query_idx, target_idx] = float(attn_weight[0, 0, local_idx])
            gate_input = torch.cat([tokens[query_idx], attn_out], dim=-1)
            gate_means.append(float(torch.sigmoid(fusion.gates[query_idx](gate_input)).mean()))
    received = matrix.sum(axis=0)
    received /= received.sum()
    return received, np.asarray(gate_means)


def compact_descriptor(item: dict) -> str | None:
    value = item.get("descriptor")
    return None if value is None else str(value)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "visible", os.environ.get("CUDA_VISIBLE_DEVICES", "all"))
    config = build_config()
    model = CeramicTCGAModuleV2(config)
    model.path_prefix = str(CODE_DIR)
    checkpoint_meta = load_fixed_checkpoint(model)
    model.to(device).eval()
    model.text_encoder.requires_grad_(False)

    test = pd.read_csv(DATA_DIR / "tcga_test.csv")
    train_for_columns = pd.read_csv(TRAIN_PROFILE, nrows=1)
    protein_columns = train_for_columns.columns[8:-5].tolist()
    assert len(protein_columns) == 216
    assert all(column in test.columns for column in protein_columns)

    wsi_store = WSIStore()
    selected = choose_cases(test, protein_columns, wsi_store)
    selection_columns = [
        "selection_order", "patient_id", "tumor_type", "OS", "OS.time",
        "PFI", "PFI.time", "selection_rule",
    ]
    selected[selection_columns].to_csv(OUT_DIR / "selection.csv", index=False)
    print(selected.groupby("tumor_type").size().to_string())

    # Encode/project the full test cohort once so every selected patient's risk
    # percentile is referenced to the same fixed model and cohort distribution.
    texts = test["text"].fillna("").astype(str).tolist()
    text_embeddings = encode_texts(model, texts, device)
    image_values, wsi_metadata = [], {}
    for patient_id in test["patient_id"]:
        if patient_id in wsi_store.index:
            embedding, metadata = wsi_store.embedding_and_metadata(patient_id)
        else:
            embedding = np.zeros(1024, dtype=np.float32)
            metadata = {"gdc_file_id": None, "slide_file_name": None, "n_wsi_patches": 0}
        image_values.append(embedding)
        wsi_metadata[patient_id] = metadata
    image_embeddings = torch.from_numpy(np.stack(image_values)).float()
    omics_values = torch.from_numpy(
        test[protein_columns].fillna(0).to_numpy(np.float32)
    )
    text_p, image_p, omics_p, complete_hazards = project_all(
        model, text_embeddings, image_embeddings, omics_values, device
    )

    profiles, train_mean, train_sd, cancer_profiles = archetype_protein_profiles(protein_columns)
    with open(MEANINGS, encoding="utf-8") as handle:
        meanings = json.load(handle)["omics_archetypes"]
    codebook = model.omics_codebook.detach().to(device).float()
    codebook_normalized = F.normalize(codebook, dim=-1, eps=1e-8)

    metric_rows: list[dict] = []
    protein_rows: list[dict] = []
    traces: dict[str, dict] = {}
    patient_to_index = {patient_id: idx for idx, patient_id in enumerate(test["patient_id"])}

    for case_number, selection in selected.iterrows():
        patient_id = selection["patient_id"]
        idx = patient_to_index[patient_id]
        tp = text_p[idx:idx + 1].to(device)
        ip = image_p[idx:idx + 1].to(device)
        actual_op = omics_p[idx:idx + 1].to(device)

        weights_per_modality = []
        for feature in (tp, ip):
            weights_per_modality.append(
                F.softmax((F.normalize(feature, dim=-1, eps=1e-8) @ codebook_normalized.T) / 0.1, dim=-1)
            )
        weights = torch.stack(weights_per_modality).mean(0)
        retrieved = weights @ codebook
        aggregate = torch.stack([tp, ip]).mean(0)
        gate = model.imputation_module.gate(aggregate)
        correction = model.imputation_module.residual(aggregate)
        imputed = gate * retrieved + (1 - gate) * correction

        masked_fused, _ = model.fusion(tp, ip, imputed)
        masked_hazard = float(model.survival_head(masked_fused).item())
        complete_hazard = float(complete_hazards[idx])
        masked_percentile = float(np.mean(complete_hazards < masked_hazard) * 100)
        complete_percentile = float(np.mean(complete_hazards < complete_hazard) * 100)

        received, fusion_gate_means = fusion_diagnostics(model, [tp, ip, imputed])
        top_values, top_indices = weights[0].topk(5)
        top_ids = top_indices.detach().cpu().numpy().astype(int)
        top_weights = top_values.detach().cpu().numpy().astype(float)
        valid = np.asarray([np.isfinite(profiles[code_id]).all() for code_id in top_ids])
        if not valid.all():
            raise RuntimeError(f"inactive retrieved code for {patient_id}: {top_ids[~valid].tolist()}")
        normalized_top_weights = top_weights / top_weights.sum()
        derived_profile = np.average(profiles[top_ids], axis=0, weights=normalized_top_weights)
        measured_profile = (
            test.loc[idx, protein_columns].to_numpy(float) - train_mean
        ) / train_sd
        pearson_r, pearson_p = pearsonr(measured_profile, derived_profile)
        spearman_rho, spearman_p = spearmanr(measured_profile, derived_profile)
        cancer_profile = cancer_profiles[str(selection["tumor_type"])]
        cancer_pearson_r, cancer_pearson_p = pearsonr(measured_profile, cancer_profile)
        codebook_rmse = float(np.sqrt(np.mean((measured_profile - derived_profile) ** 2)))
        cancer_mean_rmse = float(np.sqrt(np.mean((measured_profile - cancer_profile) ** 2)))
        zero_mean_rmse = float(np.sqrt(np.mean(measured_profile ** 2)))

        gate_value = float(gate.item())
        retrieved_norm = float(retrieved.norm().item())
        correction_norm = float(correction.norm().item())
        retrieved_component_norm = gate_value * retrieved_norm
        correction_component_norm = (1 - gate_value) * correction_norm
        correction_share = correction_component_norm / (
            retrieved_component_norm + correction_component_norm + 1e-12
        )
        retrieval_entropy = float(
            -(weights * torch.log(weights.clamp_min(1e-12))).sum().item() / math.log(weights.shape[1])
        )
        latent_cosine_retrieved = float(F.cosine_similarity(retrieved, actual_op).item())
        latent_cosine_imputed = float(F.cosine_similarity(imputed, actual_op).item())

        # Display markers are chosen from the model-derived profile only: the
        # three largest positive and three largest negative entries. Measured
        # values are not used for marker selection.
        high_idx = np.argsort(derived_profile)[-3:][::-1]
        low_idx = np.argsort(derived_profile)[:3]
        displayed_idx = np.concatenate([high_idx, low_idx])

        top5 = []
        for code_id, value in zip(top_ids, top_weights):
            meaning = meanings.get(str(code_id), {})
            top5.append(
                {
                    "index": int(code_id),
                    "weight": float(value),
                    "descriptor": compact_descriptor(meaning),
                    "n_train_patients": meaning.get("n_patients"),
                }
            )

        metadata = wsi_metadata[patient_id]
        metric = {
            "selection_order": int(selection["selection_order"]),
            "patient_id": patient_id,
            "tumor_type": selection["tumor_type"],
            "os_event": int(selection["OS"]),
            "os_time_days": float(selection["OS.time"]),
            "top1_weight": float(top_weights[0]),
            "top3_mass": float(top_weights[:3].sum()),
            "top5_mass": float(top_weights.sum()),
            "retrieval_entropy_normalized": retrieval_entropy,
            "gate": gate_value,
            "retrieved_norm": retrieved_norm,
            "correction_norm": correction_norm,
            "retrieved_component_norm": retrieved_component_norm,
            "correction_component_norm": correction_component_norm,
            "correction_component_share": correction_share,
            "protein_pearson_r": float(pearson_r),
            "protein_pearson_p": float(pearson_p),
            "protein_spearman_rho": float(spearman_rho),
            "protein_spearman_p": float(spearman_p),
            "cancer_mean_pearson_r": float(cancer_pearson_r),
            "cancer_mean_pearson_p": float(cancer_pearson_p),
            "codebook_profile_rmse": codebook_rmse,
            "cancer_mean_profile_rmse": cancer_mean_rmse,
            "zero_profile_rmse": zero_mean_rmse,
            "latent_cosine_retrieved": latent_cosine_retrieved,
            "latent_cosine_final_imputed": latent_cosine_imputed,
            "risk_log_hazard_complete": complete_hazard,
            "risk_log_hazard_omics_withheld": masked_hazard,
            "risk_percentile_complete": complete_percentile,
            "risk_percentile_omics_withheld": masked_percentile,
            "risk_percentile_delta": masked_percentile - complete_percentile,
            "fusion_received_text": float(received[0]),
            "fusion_received_image": float(received[1]),
            "fusion_received_imputed_omics": float(received[2]),
            "gdc_file_id": metadata["gdc_file_id"],
            "slide_file_name": metadata["slide_file_name"],
            "n_wsi_patches": metadata["n_wsi_patches"],
        }
        metric_rows.append(metric)
        traces[patient_id] = {
            **metric,
            "top5_archetypes": top5,
            "displayed_proteins": [protein_columns[index] for index in displayed_idx],
            "fusion_gate_means": fusion_gate_means.tolist(),
            "selection_rule": selection["selection_rule"],
        }
        for protein_idx, protein in enumerate(protein_columns):
            protein_rows.append(
                {
                    "patient_id": patient_id,
                    "tumor_type": selection["tumor_type"],
                    "protein": protein,
                    "measured_rppa_z": float(measured_profile[protein_idx]),
                    "codebook_derived_z": float(derived_profile[protein_idx]),
                    "displayed": bool(protein_idx in displayed_idx),
                    "display_selection": (
                        "top3_codebook_positive" if protein_idx in high_idx
                        else "top3_codebook_negative" if protein_idx in low_idx
                        else "not_displayed"
                    ),
                }
            )
        print(
            f"[case {len(metric_rows):02d}/30] {patient_id} {selection['tumor_type']} "
            f"r={pearson_r:+.3f} gate={gate_value:.3f} "
            f"latent={latent_cosine_imputed:+.3f} risk_delta={masked_percentile-complete_percentile:+.1f}"
        )

    metrics = pd.DataFrame(metric_rows).sort_values("selection_order")
    proteins = pd.DataFrame(protein_rows)
    metrics.to_csv(OUT_DIR / "case_metrics.csv", index=False)
    proteins.to_csv(OUT_DIR / "protein_profiles.csv", index=False)
    with open(OUT_DIR / "case_traces.json", "w", encoding="utf-8") as handle:
        json.dump(traces, handle, indent=2)
    np.save(OUT_DIR / "complete_test_hazards.npy", complete_hazards)

    summary = {
        "n_cases": int(len(metrics)),
        "selection_seed": SEED,
        "selection_anchor": ANCHOR,
        "selection_cancer_types": selected["tumor_type"].value_counts().to_dict(),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_val_cindex": checkpoint_meta["val_cindex"],
        "checkpoint_epoch": checkpoint_meta["epoch"],
        "no_per_patient_training": True,
        "protein_pearson_r_median": float(metrics["protein_pearson_r"].median()),
        "protein_pearson_r_iqr": [
            float(metrics["protein_pearson_r"].quantile(0.25)),
            float(metrics["protein_pearson_r"].quantile(0.75)),
        ],
        "protein_positive_r_fraction": float((metrics["protein_pearson_r"] > 0).mean()),
        "distinct_top1_codes": int(len({
            trace["top5_archetypes"][0]["index"] for trace in traces.values()
        })),
        "retrieval_entropy_median": float(metrics["retrieval_entropy_normalized"].median()),
        "top3_mass_median": float(metrics["top3_mass"].median()),
        "cancer_mean_pearson_r_median": float(metrics["cancer_mean_pearson_r"].median()),
        "codebook_profile_rmse_median": float(metrics["codebook_profile_rmse"].median()),
        "cancer_mean_profile_rmse_median": float(metrics["cancer_mean_profile_rmse"].median()),
        "zero_profile_rmse_median": float(metrics["zero_profile_rmse"].median()),
        "codebook_r_exceeds_cancer_mean_fraction": float(
            (metrics["protein_pearson_r"] > metrics["cancer_mean_pearson_r"]).mean()
        ),
        "codebook_rmse_better_than_cancer_mean_fraction": float(
            (metrics["codebook_profile_rmse"] < metrics["cancer_mean_profile_rmse"]).mean()
        ),
        "codebook_rmse_better_than_zero_fraction": float(
            (metrics["codebook_profile_rmse"] < metrics["zero_profile_rmse"]).mean()
        ),
        "gate_median": float(metrics["gate"].median()),
        "correction_share_median": float(metrics["correction_component_share"].median()),
        "latent_cosine_retrieved_median": float(metrics["latent_cosine_retrieved"].median()),
        "latent_cosine_final_median": float(metrics["latent_cosine_final_imputed"].median()),
        "retrieval_latent_closer_than_final_fraction": float(
            (metrics["latent_cosine_retrieved"] > metrics["latent_cosine_final_imputed"]).mean()
        ),
        "wilcoxon_codebook_r_vs_cancer_mean_p": float(
            wilcoxon(metrics["protein_pearson_r"], metrics["cancer_mean_pearson_r"]).pvalue
        ),
        "wilcoxon_retrieval_vs_final_latent_p": float(
            wilcoxon(metrics["latent_cosine_retrieved"], metrics["latent_cosine_final_imputed"]).pvalue
        ),
        "absolute_risk_percentile_delta_median": float(metrics["risk_percentile_delta"].abs().median()),
    }
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print("SAVED", OUT_DIR)


if __name__ == "__main__":
    main()
