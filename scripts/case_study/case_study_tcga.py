"""CERAMIC TCGA case-study master trace.

For ONE real patient (default TCGA-E2-A1B4, BRCA, missing=omics, available=image+text)
produce the FULL real trace of the production CERAMIC pipeline:

  input (WSI UNI 1024d + pathology report)
    -> Stage-1 projectors (frozen)
    -> omics codebook retrieval (top-k archetypes)
    -> GatedImputation (gate * retrieved + (1-gate) * correction)
    -> GatedCrossAttention fusion (per-modality attention)
    -> SurvivalHead -> log hazard -> risk percentile among all TEST patients.

Because the Stage-2 head/fusion/imputation are NOT saved on disk (save_top_k=0),
this script TRAINS a fresh Stage-2 model with the production config (gated_xattn
fusion + gated imputation + BioClinical-ModernBERT-base text encoder),
under missing-modality simulation so the gate/residual actually learn, picks the
best val C-index epoch, and saves the trained submodule weights to
outputs/case_study/tcga_stage2_casestudy.pt for reproducibility.

Every number written to case_study_results.json is computed from the real model
and real TCGA data. Nothing is fabricated.

Usage:
  python scripts/case_study_tcga.py            # train then trace
  CASE_SKIP_TRAIN=1 python scripts/case_study_tcga.py   # reuse saved ckpt
"""

import os
import sys
import copy
import json
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import pytorch_lightning as pl

CODE_DIR = os.environ.get("CERAMIC_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(os.environ.get("CERAMIC_DATA", os.path.join(CODE_DIR, "data")), "tcga", "assembled", "pan_cancer")
OUT_DIR = os.path.join(CODE_DIR, "outputs", "case_study")
SCRATCH = os.path.join(OUT_DIR, "logs")
# Stage-1 checkpoint directory name under <CERAMIC_ROOT>/checkpoints/.
CKPT_DIR = os.environ.get("CASE_CKPT_DIR", "stage1")
RUN_TAG = os.environ.get("CASE_RUN_TAG", "").strip()
RUN_SUFFIX = f"_{RUN_TAG}" if RUN_TAG else ""
SAVE_PATH = f"{OUT_DIR}/tcga_stage2_casestudy{RUN_SUFFIX}.pt"
RESULTS_JSON = f"{OUT_DIR}/case_study_results{RUN_SUFFIX}.json"
# archetype descriptors must match the codebook source
MEANINGS_JSON = f"{OUT_DIR}/archetype_meanings.json"

BARCODE = os.environ.get("CASE_BARCODE", "TCGA-E2-A1B4")
MAX_EPOCH = int(os.environ.get("CASE_MAX_EPOCH", "10"))
MISS_RATIO = float(os.environ.get("CASE_MISS_RATIO", "0.7"))
SKIP_TRAIN = os.environ.get("CASE_SKIP_TRAIN", "0") == "1"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SCRATCH, exist_ok=True)

sys.path.insert(0, CODE_DIR)
os.chdir(CODE_DIR)

from ceramic.config import ex  # noqa: E402
from ceramic.models.model_tcga import CeramicTCGAModuleV2  # noqa: E402
from ceramic.datamodules.multitask_datamodule import MTDataModule  # noqa: E402
from ceramic.datasets.tcga_dataset import TCGADataset  # noqa: E402
from ceramic.models.metrics import calculate_survival_metrics  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ config
def build_config():
    @ex.main
    def _capture(_config, image_input_dim=1024, omics_input_dim=216,
                 cancer_type=None, fusion_type="transformer"):
        return copy.deepcopy(_config)

    run = ex.run(
        named_configs=["task_tcga"],
        config_updates={
            "path_prefix": CODE_DIR,
            "data_root": DATA,
            "log_dir": SCRATCH,
            "num_gpus": 1,
            "num_nodes": 1,
            "per_gpu_batchsize": 16,
            "num_workers": 4,
            "precision": 32,
            "seed": 0,
            "max_epoch": MAX_EPOCH,
            "max_steps": None,
            # production Stage-2 components
            "fusion_type": "gated_xattn",
            "imputation_type": "gated",
            "text_encoder_name": "thomas-sounack/BioClinical-ModernBERT-base",
            "tokenizer": "thomas-sounack/BioClinical-ModernBERT-base",
            "omics_input_dim": 216,
            "image_input_dim": 1024,
            "max_text_len": 256,
            "ckpt_dir_name": CKPT_DIR,
            # missing-modality simulation so the gate/residual actually train
            "simulate_missing": True,
            "missing_ratio": {"train": MISS_RATIO, "val": MISS_RATIO, "test": MISS_RATIO},
            "missing_type": {"train": "both", "val": "both", "test": "both"},
        },
    )
    return dict(run.result)


# ----------------------------------------------------- frozen-text speedup
def install_text_cache(model, texts):
    """Precompute frozen BioClinical-ModernBERT mean-pooled embeds for all unique
    report strings and override _process_text to a dict lookup. BERT is frozen
    (not in the optimizer), so this is exact, only faster."""
    model.text_encoder.requires_grad_(False)
    model.text_encoder.model.eval()
    uniq = sorted(set([("" if not isinstance(t, str) else t) for t in texts] + [""]))
    cache = {}
    B = 16
    with torch.no_grad():
        for i in range(0, len(uniq), B):
            chunk = uniq[i:i + B]
            emb = model.text_encoder(chunk).float().cpu()
            for s, e in zip(chunk, emb):
                cache[s] = e
    print(f"[text-cache] cached {len(cache)} unique report embeddings")

    def _process_text(batch):
        if "text_embed" in batch and torch.is_tensor(batch["text_embed"]):
            return batch["text_embed"].to(model.device)
        strs = batch.get("text", None)
        if strs is None:
            return torch.zeros(len(batch.get("time", [0])), model.TEXT_HIDDEN, device=model.device)
        out = []
        for s in strs:
            s = "" if not isinstance(s, str) else s
            if s in cache:
                out.append(cache[s])
            else:
                with torch.no_grad():
                    out.append(model.text_encoder([s]).float().cpu().squeeze(0))
        return torch.stack(out).to(model.device)

    model._process_text = _process_text
    return cache


# ----------------------------------------------------------- best-val saver
class BestValSaver(pl.Callback):
    def __init__(self, save_path):
        self.save_path = save_path
        self.best = -1.0
        self.best_epoch = -1
        self.best_state = None

    def on_validation_epoch_end(self, trainer, pl_module):
        c = trainer.callback_metrics.get("val/concordance_index", None)
        if c is None:
            return
        c = float(c)
        if c > self.best:
            self.best = c
            self.best_epoch = int(trainer.current_epoch)
            sd = {
                "fusion": pl_module.fusion.state_dict(),
                "survival_head": pl_module.survival_head.state_dict(),
                "imputation_module": pl_module.imputation_module.state_dict(),
                "text_projector": pl_module.text_projector.state_dict(),
                "img_projector": pl_module.img_projector.state_dict(),
                "omics_projector": pl_module.omics_projector.state_dict(),
                "omics_encoder": pl_module.omics_encoder.state_dict(),
                "val_cindex": c,
                "epoch": self.best_epoch,
            }
            self.best_state = {k: (v if not isinstance(v, dict)
                                   else {kk: vv.detach().cpu().clone() for kk, vv in v.items()})
                               for k, v in sd.items()}
            torch.save(self.best_state, self.save_path)
            print(f"[save] epoch {self.best_epoch} val_cindex={c:.4f} -> {self.save_path}")


def load_saved(model, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    model.fusion.load_state_dict(sd["fusion"])
    model.survival_head.load_state_dict(sd["survival_head"])
    model.imputation_module.load_state_dict(sd["imputation_module"])
    model.text_projector.load_state_dict(sd["text_projector"])
    model.img_projector.load_state_dict(sd["img_projector"])
    model.omics_projector.load_state_dict(sd["omics_projector"])
    model.omics_encoder.load_state_dict(sd["omics_encoder"])
    return float(sd.get("val_cindex", float("nan"))), int(sd.get("epoch", -1))


# --------------------------------------------------------- test dataset util
def make_test_dataset(config, ratio):
    missing_info = {
        "ratio": {"train": 0, "val": 0, "test": ratio},
        "type": {"train": "both", "val": "both", "test": "omics"},
        "both_ratio": 0,
        "missing_table_root": config["missing_table_root"],
        "simulate_missing": True,
        "cancer_type": None,
    }
    return TCGADataset(
        data_dir=DATA, transform_keys=["pixelbert_transform_centercrop"],
        split="test", text_column_name="text", remove_duplicate=False,
        max_text_len=256, draw_false_text=0, missing_info=missing_info,
    )


@torch.no_grad()
def hazards_over_dataset(model, ds):
    """Run model over a dataset (in df order) -> arrays of log_hazard/time/event."""
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2,
                    collate_fn=ds.collate)
    H, T, E = [], [], []
    for batch in dl:
        out = model.forward_and_loss(batch)
        H.append(out["log_hazard"].detach().cpu().float().reshape(-1))
        T.append(out["survival_time"].detach().cpu().float().reshape(-1))
        E.append(out["survival_event"].detach().cpu().float().reshape(-1))
    return (torch.cat(H).numpy(), torch.cat(T).numpy(), torch.cat(E).numpy())


# ------------------------------------------------ instrumented case forward
def instrumented_case_forward(model, text_str, img_feat_1024, omics_dim=216):
    """Run the chosen patient with omics MASKED, capturing every intermediate."""
    cap = {}
    model.eval()

    # ---- build the projected modality features (exactly as forward_and_loss) ----
    with torch.no_grad():
        batch = {"text": [text_str], "time": torch.zeros(1)}
        text_raw = model._process_text(batch)                 # [1, 768]
        text_proj = model.text_projector(text_raw)            # [1, 2048]
        img_proj = model.img_projector(img_feat_1024.to(model.device).unsqueeze(0))  # [1,2048]
        omics_zero = torch.zeros(1, omics_dim, device=model.device)
        omics_raw = model.omics_encoder(omics_zero)
        omics_proj = model.omics_projector(omics_raw)         # [1,2048] (masked, will be overwritten)

        # ---- omics codebook retrieval (GatedImputation internals) ----
        imp = model.imputation_module
        cb = model.omics_codebook.to(text_proj.dtype)
        available = {"text": text_proj, "image": img_proj}
        temp = 0.1
        mod_w = []
        avail_aggs = []
        for name, feat in available.items():
            fn = F.normalize(feat, dim=-1, eps=1e-8)
            cbn = F.normalize(cb, dim=-1, eps=1e-8)
            sim = fn @ cbn.T
            w = F.softmax(sim / temp, dim=-1)
            mod_w.append(w)
            avail_aggs.append(feat)
        avg_w = torch.stack(mod_w, 0).mean(0)                 # [1, K]
        retrieved = avg_w @ cb                                # [1, 2048]
        agg = torch.stack(avail_aggs, 0).mean(0)              # [1, 2048]
        gate = imp.gate(agg)                                  # [1, 1]
        correction = imp.residual(agg)                        # [1, 2048]
        imputed = gate * retrieved + (1 - gate) * correction  # [1, 2048]

        # sanity: the module's own weighted_imputation must match `imputed`
        ref = imp.weighted_imputation(torch.tensor([0], device=model.device),
                                      available, model.omics_codebook)
        cap["imputation_match_maxabs"] = float((ref - imputed).abs().max())

        omics_proj = imputed  # omics is missing -> replaced by imputed archetype mix

        top_v, top_i = avg_w.squeeze(0).topk(5)
        cap["top5_archetypes"] = [
            {"index": int(a), "weight": float(w)} for a, w in zip(top_i.tolist(), top_v.tolist())
        ]
        cap["top1_weight"] = float(top_v[0])
        cap["top3_mass"] = float(top_v[:3].sum())
        cap["gate_value"] = float(gate.squeeze())
        cap["retrieved_norm"] = float(retrieved.norm())
        cap["correction_norm"] = float(correction.norm())
        # per-modality top-1 archetype (text-only vs image-only retrieval)
        cap["text_top1_arch"] = int(mod_w[0].squeeze(0).argmax())
        cap["image_top1_arch"] = int(mod_w[1].squeeze(0).argmax())

        # ---- instrumented GatedCrossAttention fusion ----
        fu = model.fusion
        modalities = [text_proj.unsqueeze(1), img_proj.unsqueeze(1), omics_proj.unsqueeze(1)]
        names = ["text", "image", "omics"]
        A_full = np.zeros((3, 3), dtype=np.float64)  # A_full[i][j] = attn query i on key j
        gates_mean = []
        for i in range(3):
            self_mod = modalities[i]
            other_idx = [j for j in range(3) if j != i]
            others = torch.cat([modalities[j] for j in other_idx], dim=1)
            attn_out, attn_w = fu.cross_attns[i](self_mod, others, others, need_weights=True)
            # attn_w: [B, 1, 2] over the two 'other' modalities
            aw = attn_w.squeeze(0).squeeze(0).detach().cpu().numpy()  # [2]
            for k, j in enumerate(other_idx):
                A_full[i][j] = float(aw[k])
            gate_in = torch.cat([self_mod, attn_out], dim=-1)
            g = torch.sigmoid(fu.gates[i](gate_in))
            gates_mean.append(float(g.mean()))

        # attention RECEIVED by each modality (sum over the queries that attend to it),
        # normalized -> interpretable 'fusion attention over the 3 modalities'.
        received = A_full.sum(axis=0)  # length 3, order [text, image, omics]
        s = received.sum()
        received_norm = (received / s) if s > 0 else received
        cap["fusion_attention"] = [float(x) for x in received_norm.tolist()]
        cap["fusion_attention_order"] = names
        cap["fusion_crossattn_matrix"] = A_full.tolist()
        cap["fusion_gate_means"] = gates_mean

        # ---- final fused representation + survival head ----
        fused = torch.cat([
            _gated_out(fu, 0, modalities),
            _gated_out(fu, 1, modalities),
            _gated_out(fu, 2, modalities),
        ], dim=-1)
        log_hazard = model.survival_head(fused)
        cap["log_hazard"] = float(log_hazard.squeeze())

        # cross-check against the model's own fusion+head path
        fused_ref, _ = fu(text_proj, img_proj, omics_proj)
        lh_ref = model.survival_head(fused_ref)
        cap["log_hazard_check_maxabs"] = float((lh_ref - log_hazard).abs().max())
    return cap


def _gated_out(fu, i, modalities):
    self_mod = modalities[i]
    others = torch.cat([modalities[j] for j in range(3) if j != i], dim=1)
    attn_out, _ = fu.cross_attns[i](self_mod, others, others)
    attn_out = fu.dropout(attn_out)
    gate_in = torch.cat([self_mod, attn_out], dim=-1)
    g = torch.sigmoid(fu.gates[i](gate_in))
    fused = g * attn_out + (1 - g) * self_mod
    fused = fu.norms[i](fused)
    return fused.squeeze(1)


# ----------------------------------------------------------------------- main
def main():
    print(f"device={DEVICE}  barcode={BARCODE}  max_epoch={MAX_EPOCH}  miss_ratio={MISS_RATIO}")
    config = build_config()
    pl.seed_everything(config["seed"])

    model = CeramicTCGAModuleV2(config)
    model.path_prefix = config["path_prefix"]
    model.to(DEVICE)

    # gather all report strings (train+val+test) for the frozen-text cache
    all_texts = []
    for s in ["train", "val", "test"]:
        d = pd.read_csv(f"{DATA}/tcga_{s}.csv")["text"].fillna("").tolist()
        all_texts += d
    install_text_cache(model, all_texts)

    stage2_trained = False
    val_cindex = float("nan")
    best_epoch = -1

    if SKIP_TRAIN and os.path.exists(SAVE_PATH):
        val_cindex, best_epoch = load_saved(model, SAVE_PATH)
        stage2_trained = True
        print(f"[skip-train] loaded {SAVE_PATH}  val_cindex={val_cindex:.4f} epoch={best_epoch}")
    else:
        dm = MTDataModule(config, dist=False)
        saver = BestValSaver(SAVE_PATH)
        early = pl.callbacks.EarlyStopping(monitor="val/concordance_index",
                                           patience=5, mode="max", verbose=True)
        trainer = pl.Trainer(
            devices=1, num_nodes=1, precision=32, accelerator="cuda" if torch.cuda.is_available() else "cpu",
            benchmark=True, deterministic=False, max_epochs=MAX_EPOCH,
            enable_progress_bar=False, num_sanity_val_steps=0,
            gradient_clip_val=5.0, gradient_clip_algorithm="norm",
            callbacks=[saver, early], logger=False,
            accumulate_grad_batches=4, log_every_n_steps=20,
            enable_model_summary=False, enable_checkpointing=False,
        )
        trainer.fit(model, datamodule=dm)
        if saver.best_state is not None:
            val_cindex, best_epoch = load_saved(model, SAVE_PATH)
            stage2_trained = True
            print(f"[train done] best val_cindex={val_cindex:.4f} at epoch {best_epoch}")
        else:
            print("[warn] no val improvement captured; using final weights")
            torch.save({
                "fusion": model.fusion.state_dict(),
                "survival_head": model.survival_head.state_dict(),
                "imputation_module": model.imputation_module.state_dict(),
                "text_projector": model.text_projector.state_dict(),
                "img_projector": model.img_projector.state_dict(),
                "omics_projector": model.omics_projector.state_dict(),
                "omics_encoder": model.omics_encoder.state_dict(),
                "val_cindex": float("nan"), "epoch": -1,
            }, SAVE_PATH)
            stage2_trained = True

    model.eval()

    # ---- risk distribution over ALL test patients (complete data, no missing) ----
    test_full = make_test_dataset(config, ratio=0.0)
    H, T, E = hazards_over_dataset(model, test_full)
    test_metrics = calculate_survival_metrics(H, T, E)
    print(f"[test complete] n={len(H)} cindex={test_metrics.get('concordance_index')}")

    # ---- locate the chosen patient + its raw modalities ----
    df = test_full.df.reset_index(drop=True)
    ridx = df.index[df["patient_id"] == BARCODE]
    if len(ridx) == 0:
        raise RuntimeError(f"{BARCODE} not in test split")
    ridx = int(ridx[0])
    row = df.iloc[ridx]
    text_str = row["text"] if isinstance(row["text"], str) else ""
    img_feat = test_full._get_wsi_embedding(BARCODE)  # [1024]
    assert img_feat.abs().sum() > 0, "WSI feature is all-zero (patient not in WSI index)"

    # complete-data hazard for this patient (for reference / percentile source)
    case_complete_hazard = float(H[ridx])

    # ---- instrumented omics-MISSING forward ----
    cap = instrumented_case_forward(model, text_str, img_feat, omics_dim=216)
    case_missing_hazard = cap["log_hazard"]

    # percentile of the omics-missing risk among the complete-data test distribution
    pct = float((H < case_missing_hazard).mean() * 100.0)
    pct_complete = float((H < case_complete_hazard).mean() * 100.0)

    # ---- archetype meanings ----
    arch_meanings = {}
    try:
        with open(MEANINGS_JSON) as f:
            am = json.load(f)
        oa = am.get("omics_archetypes", {})
        for t in cap["top5_archetypes"]:
            k = str(t["index"])
            if k in oa:
                t2 = dict(t)
                t2["descriptor"] = oa[k].get("descriptor")
                t2["n_patients"] = oa[k].get("n_patients")
                arch_meanings[k] = t2
    except Exception as e:
        print(f"[warn] archetype meanings: {e}")

    top5 = []
    for t in cap["top5_archetypes"]:
        k = str(t["index"])
        m = arch_meanings.get(k, {})
        top5.append({
            "index": t["index"], "weight": t["weight"],
            "descriptor": m.get("descriptor"), "n_train_patients": m.get("n_patients"),
        })

    results = {
        "barcode": BARCODE,
        "cancer_type": str(row["tumor_type"]),
        "missing_modality": "omics",
        "available_modalities": ["image", "text"],
        "os_event": int(row["OS"]),
        "os_time_days": float(row["OS.time"]),
        "pfi_event": int(row["PFI"]) if not pd.isna(row.get("PFI")) else None,
        "pfi_time_days": float(row["PFI.time"]) if not pd.isna(row.get("PFI.time")) else None,
        "report_char_len": len(text_str),
        "wsi_feature_dim": int(img_feat.numel()),
        "wsi_feature_l2norm": float(img_feat.norm()),
        # step 3a: retrieval
        "top5_archetypes": top5,
        "top1_weight": cap["top1_weight"],
        "top3_mass": cap["top3_mass"],
        "text_only_top1_arch": cap["text_top1_arch"],
        "image_only_top1_arch": cap["image_top1_arch"],
        # step 3b: gate
        "gate_value": cap["gate_value"],
        "retrieved_norm": cap["retrieved_norm"],
        "correction_norm": cap["correction_norm"],
        # step 3c: fusion attention
        "fusion_attention": cap["fusion_attention"],
        "fusion_attention_order": cap["fusion_attention_order"],
        "fusion_crossattn_matrix": cap["fusion_crossattn_matrix"],
        "fusion_gate_means": cap["fusion_gate_means"],
        # step 3d: prediction + percentile
        "risk_log_hazard_omics_missing": case_missing_hazard,
        "risk_log_hazard_complete": case_complete_hazard,
        "risk_percentile_omics_missing": pct,
        "risk_percentile_complete": pct_complete,
        "n_test_patients": int(len(H)),
        # Stage-2 training provenance
        "stage2_trained": stage2_trained,
        "stage2_val_cindex": val_cindex,
        "stage2_best_epoch": best_epoch,
        "stage2_missing_ratio_train": MISS_RATIO,
        "stage2_ckpt_path": SAVE_PATH,
        "test_cindex_complete": test_metrics.get("concordance_index"),
        # config provenance
        "config": {
            "fusion_type": "gated_xattn",
            "imputation_type": "gated",
            "text_encoder_name": "thomas-sounack/BioClinical-ModernBERT-base",
            "omics_input_dim": 216, "image_input_dim": 1024, "proj_dim": 2048,
            "codebook_K": int(model.omics_codebook.shape[0]),
            "temperature": 0.1, "precision": 32,
            "ckpt_dir_name": CKPT_DIR,
            "archetype_meanings_source": os.path.basename(MEANINGS_JSON),
            "run_tag": RUN_TAG,
        },
        # integrity self-checks (should be ~0)
        "sanity_imputation_match_maxabs": cap["imputation_match_maxabs"],
        "sanity_loghazard_match_maxabs": cap["log_hazard_check_maxabs"],
        "notes": (
            "All numbers computed from the trained Stage-2 model + real TCGA data. "
            "Retrieval weights are the avg_weights (cosine->softmax(sim/0.1) "
            "averaged over image+text). gate_value and fusion_attention come from the "
            "trained GatedImputation and GatedCrossAttentionFusion. "
            "risk_percentile: fraction of the N test patients (complete data) with "
            "log_hazard below this patient's omics-missing log_hazard; higher = higher risk. "
            "fusion_attention is the attention RECEIVED by each modality (text,image,omics), "
            "row-normalized from the 3x3 cross-attention matrix."
        ),
    }

    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)

    print("\n===== CASE STUDY SUMMARY =====")
    print(f"patient        : {BARCODE}  ({results['cancer_type']})")
    print(f"OS             : event={results['os_event']} time={results['os_time_days']}d")
    print(f"missing        : omics   available: image+text")
    print(f"stage2 trained : {stage2_trained}  val_cindex={val_cindex:.4f} (epoch {best_epoch})")
    print(f"test cindex    : {results['test_cindex_complete']}")
    print(f"gate value     : {results['gate_value']:.4f}")
    print(f"top5 archetypes:")
    for t in top5:
        print(f"   arch {t['index']:>3}  w={t['weight']:.4f}  {t['descriptor']}")
    print(f"fusion attn (text,image,omics received): "
          + ", ".join(f"{x:.3f}" for x in results['fusion_attention']))
    print(f"log hazard     : {case_missing_hazard:.4f} (omics-missing)  "
          f"percentile={pct:.1f}%  (complete={case_complete_hazard:.4f} pct={pct_complete:.1f}%)")
    print(f"sanity imput match={results['sanity_imputation_match_maxabs']:.2e}  "
          f"loghazard match={results['sanity_loghazard_match_maxabs']:.2e}")
    print(f"\nwrote {RESULTS_JSON}")
    return results


if __name__ == "__main__":
    main()
