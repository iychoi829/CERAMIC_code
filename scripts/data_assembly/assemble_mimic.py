"""Assemble MIMIC-IV multimodal dataset for CERAMIC.

Combines:
  - MIMIC-IV 3.1: patients, admissions, labevents → clinical features + mortality labels
  - MIMIC-IV-Note 2.2: discharge summaries → text modality
  - image-embeddings-mimic-cxr: CXR embeddings (4096d) → image modality

Output:
  - assembled/mimic_multimodal.csv  (main table with lab features + metadata)
  - assembled/cxr_embeddings.pkl    (dict: hadm_id → np.array[4096])
  - assembled/train.csv, val.csv, test.csv (split files)

Usage:
  python scripts/assemble_mimic.py [--mimic_root /path/to/mimic] [--output_dir /path/to/output]
"""

import argparse
import gzip
import os
import pickle
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================================
# Default paths
# ============================================================================
DEFAULT_MIMIC_ROOT = os.path.join(os.environ.get("CERAMIC_DATA", "data"), "mimic")
DEFAULT_OUTPUT_DIR = os.path.join(DEFAULT_MIMIC_ROOT, "assembled")

# Subdirectories (wget -r creates physionet.org/files/... structure)
HOSP_DIR = "mimiciv-3.1/physionet.org/files/mimiciv/3.1/hosp"
ICU_DIR = "mimiciv-3.1/physionet.org/files/mimiciv/3.1/icu"
NOTE_DIR = "physionet.org/files/mimic-iv-note/2.2/note"
CXR_META_DIR = "physionet.org/files/mimic-cxr-jpg/2.1.0"
CXR_EMB_ZIP = "cxr-embeddings.zip"

# Top lab items to extract (most commonly ordered in MIMIC-IV)
# itemid → name mapping from d_labitems
TOP_LAB_ITEMS = [
    # Blood chemistry
    50912,  # Creatinine
    50971,  # Potassium
    50983,  # Sodium
    50902,  # Chloride
    50882,  # Bicarbonate
    50893,  # Calcium, Total
    50931,  # Glucose
    51006,  # Urea Nitrogen (BUN)
    50960,  # Magnesium
    50970,  # Phosphate
    # Liver
    50861,  # ALT (Alanine Aminotransferase)
    50878,  # AST (Aspartate Aminotransferase)
    50885,  # Bilirubin, Total
    50862,  # Albumin
    # Hematology
    51301,  # White Blood Cells
    51222,  # Hemoglobin
    51265,  # Platelet Count
    51279,  # Red Blood Cells
    51277,  # RDW (Red Cell Distribution Width)
    51237,  # INR (International Normalized Ratio)
    # Blood gas
    50820,  # pH
    50821,  # pO2
    50818,  # pCO2
    50802,  # Base Excess
    50813,  # Lactate
    # Cardiac
    51003,  # Troponin T
    50863,  # Alkaline Phosphatase
    # Renal
    51221,  # Hematocrit
    50868,  # Anion Gap
    51250,  # MCV (Mean Corpuscular Volume)
]

# Aggregate functions for each lab item
AGG_FUNCS = ["last", "mean", "min", "max", "std"]


def load_csv_gz(path, usecols=None, dtype=None):
    """Load a gzipped CSV file."""
    print(f"  Loading {os.path.basename(path)}...")
    return pd.read_csv(path, compression="gzip", usecols=usecols, dtype=dtype)


# ============================================================================
# Step 1: Build base cohort (patients + admissions → mortality labels)
# ============================================================================
def build_base_cohort(hosp_dir):
    """Build patient-admission cohort with 1-year mortality labels."""
    print("\n=== Step 1: Building base cohort ===")

    patients = load_csv_gz(
        os.path.join(hosp_dir, "patients.csv.gz"),
        usecols=["subject_id", "gender", "anchor_age", "anchor_year", "dod"],
    )
    admissions = load_csv_gz(
        os.path.join(hosp_dir, "admissions.csv.gz"),
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "hospital_expire_flag",
            "admission_type",
            "insurance",
            "race",
        ],
    )

    # Parse dates
    for col in ["admittime", "dischtime", "deathtime"]:
        admissions[col] = pd.to_datetime(admissions[col])
    patients["dod"] = pd.to_datetime(patients["dod"])

    # Merge
    cohort = admissions.merge(patients, on="subject_id", how="inner")

    # Compute 1-year mortality
    # For in-hospital deaths: days_to_death = 0
    # For out-of-hospital deaths: days from discharge to dod
    cohort["days_to_death"] = (cohort["dod"] - cohort["dischtime"]).dt.days

    # Mortality label: died within 365 days of discharge
    cohort["mortality_1yr"] = 0
    cohort.loc[cohort["hospital_expire_flag"] == 1, "mortality_1yr"] = 1
    cohort.loc[
        (cohort["days_to_death"] > 0) & (cohort["days_to_death"] <= 365),
        "mortality_1yr",
    ] = 1

    # Time-to-event for survival analysis
    # event=1 if died within 1yr, time = min(days_to_death, 365)
    cohort["time"] = 365.0  # default: censored at 1 year
    cohort["event"] = cohort["mortality_1yr"]

    died_mask = cohort["days_to_death"].notna() & (cohort["days_to_death"] >= 0)
    cohort.loc[died_mask, "time"] = cohort.loc[died_mask, "days_to_death"].clip(
        lower=1, upper=365
    )
    # In-hospital death: time = LOS or 1 day
    inhospital = cohort["hospital_expire_flag"] == 1
    los = (cohort["dischtime"] - cohort["admittime"]).dt.days
    cohort.loc[inhospital, "time"] = los[inhospital].clip(lower=1, upper=365)

    # Keep last admission per patient (most recent)
    cohort = cohort.sort_values("admittime").groupby("subject_id").last().reset_index()

    print(f"  Patients: {len(cohort)}")
    print(f"  1-year mortality rate: {cohort['mortality_1yr'].mean():.3f}")
    print(f"  Median time: {cohort['time'].median():.0f} days")

    return cohort[
        [
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "anchor_age",
            "gender",
            "time",
            "event",
            "mortality_1yr",
        ]
    ]


# ============================================================================
# Step 2: Extract lab features (first 48h per admission)
# ============================================================================
def extract_lab_features(hosp_dir, cohort):
    """Extract aggregated lab features for first 48 hours of each admission."""
    print("\n=== Step 2: Extracting lab features ===")

    # Load lab events in chunks (2.5GB compressed, ~160M rows — too large for memory)
    lab_path = os.path.join(hosp_dir, "labevents.csv.gz")
    valid_hadm = set(cohort["hadm_id"].values)
    top_items_set = set(TOP_LAB_ITEMS)
    print(f"  Reading labevents in chunks (cohort={len(valid_hadm)} hadm_ids, {len(top_items_set)} lab items)...")

    chunks = []
    rows_read = 0
    for chunk in pd.read_csv(
        lab_path, compression="gzip",
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"],
        dtype={"subject_id": "int64", "hadm_id": "float64", "itemid": "int64"},
        chunksize=2_000_000,
    ):
        rows_read += len(chunk)
        # Filter immediately: drop NaN, keep cohort + top items only
        chunk = chunk.dropna(subset=["valuenum", "hadm_id"])
        chunk["hadm_id"] = chunk["hadm_id"].astype(int)
        chunk = chunk[chunk["hadm_id"].isin(valid_hadm) & chunk["itemid"].isin(top_items_set)]
        if len(chunk) > 0:
            chunks.append(chunk)
        if rows_read % 20_000_000 == 0:
            kept = sum(len(c) for c in chunks)
            print(f"    ... {rows_read/1e6:.0f}M rows read, {kept:,} kept")

    labs = pd.concat(chunks, ignore_index=True)
    labs["charttime"] = pd.to_datetime(labs["charttime"])
    print(f"  Lab events (cohort + top items): {len(labs):,} from {rows_read:,} total")

    # Filter to first 48h of admission
    admit_times = cohort.set_index("hadm_id")["admittime"].to_dict()
    labs["admittime"] = labs["hadm_id"].map(admit_times)
    labs["hours_since_admit"] = (
        labs["charttime"] - labs["admittime"]
    ).dt.total_seconds() / 3600
    labs = labs[(labs["hours_since_admit"] >= 0) & (labs["hours_since_admit"] <= 48)]
    print(f"  Lab events (first 48h): {len(labs):,}")

    # Aggregate per (hadm_id, itemid)
    agg_dict = {
        "last": "last",
        "mean": "mean",
        "min": "min",
        "max": "max",
        "std": "std",
    }

    # Sort by time first so 'last' gives the most recent
    labs = labs.sort_values("charttime")

    pivot_frames = []
    for agg_name, agg_func in agg_dict.items():
        pivoted = (
            labs.groupby(["hadm_id", "itemid"])["valuenum"]
            .agg(agg_func)
            .unstack(level="itemid")
        )
        pivoted.columns = [f"lab_{col}_{agg_name}" for col in pivoted.columns]
        pivot_frames.append(pivoted)

    lab_features = pd.concat(pivot_frames, axis=1)
    lab_features = lab_features.reset_index()

    # Fill NaN with 0 (missing labs)
    feature_cols = [c for c in lab_features.columns if c.startswith("lab_")]
    lab_features[feature_cols] = lab_features[feature_cols].fillna(0)

    # Replace NaN std with 0
    std_cols = [c for c in feature_cols if c.endswith("_std")]
    lab_features[std_cols] = lab_features[std_cols].fillna(0)

    print(f"  Admissions with lab data: {len(lab_features)}")
    print(f"  Lab features: {len(feature_cols)} columns")

    return lab_features


# ============================================================================
# Step 3: Load discharge notes
# ============================================================================
def load_discharge_notes(note_dir, cohort):
    """Load discharge summaries and link to cohort."""
    print("\n=== Step 3: Loading discharge notes ===")

    notes_path = os.path.join(note_dir, "discharge.csv.gz")
    notes = load_csv_gz(
        notes_path, usecols=["subject_id", "hadm_id", "text"]
    )

    # Filter to our cohort
    valid_hadm = set(cohort["hadm_id"].values)
    notes = notes[notes["hadm_id"].isin(valid_hadm)]

    # Keep one note per admission (longest if multiple)
    notes["text_len"] = notes["text"].str.len()
    notes = notes.sort_values("text_len").groupby("hadm_id").last().reset_index()
    notes = notes[["hadm_id", "text"]]

    print(f"  Admissions with notes: {len(notes)}")
    print(f"  Median text length: {notes['text'].str.len().median():.0f} chars")

    return notes


# ============================================================================
# Step 4: Load CXR embeddings
# ============================================================================
def load_cxr_embeddings(mimic_root, cohort):
    """Load CXR embeddings from ZIP and link to admissions via subject_id + time."""
    print("\n=== Step 4: Loading CXR embeddings ===")

    import zipfile
    import io

    zip_path = os.path.join(mimic_root, CXR_EMB_ZIP)
    if not os.path.exists(zip_path):
        print(f"  WARNING: {zip_path} not found, skipping CXR embeddings")
        return pd.DataFrame(columns=["hadm_id", "cxr_embedding"])

    # Load CXR metadata to get subject_id → study mapping
    # Try to get from downloaded CXR-JPG metadata
    cxr_meta_dir = os.path.join(mimic_root, CXR_META_DIR)
    record_list_path = os.path.join(cxr_meta_dir, "mimic-cxr-2.0.0-metadata.csv.gz")

    cxr_to_subject = {}  # dicom_id → subject_id

    # Parse subject_id from file paths in the ZIP
    # Path format: files/p{group}/p{subject_id}/s{study_id}/{dicom_id}.tfrecord
    # Use extracted directory and TensorFlow for fast TFRecord parsing
    extracted_dir = os.path.join(mimic_root, "cxr_embeddings")
    if not os.path.isdir(extracted_dir):
        raise FileNotFoundError(f"CXR embeddings not extracted. Run: unzip cxr-embeddings.zip -d cxr_embeddings/")

    import glob
    import tensorflow as tf
    print(f"  Reading from extracted directory: {extracted_dir}")
    tfrecord_files = glob.glob(os.path.join(extracted_dir, "**/*.tfrecord"), recursive=True)
    print(f"  Found {len(tfrecord_files)} TFRecord files")

    # Group files by subject_id for batch processing
    from collections import defaultdict as dd
    subject_files = dd(list)
    for fpath in tfrecord_files:
        parts = fpath.split("/")
        for p in parts:
            if p.startswith("p") and len(p) == 9 and p[1:].isdigit():
                subject_files[int(p[1:])].append(fpath)
                break

    print(f"  Unique subjects with CXR files: {len(subject_files)}")

    # Parse embeddings using tf.io
    embeddings_by_subject = defaultdict(list)
    processed = 0
    for subj_id, files in subject_files.items():
        for fpath in files:
            try:
                dataset = tf.data.TFRecordDataset(fpath)
                for raw_record in dataset:
                    example = tf.train.Example()
                    example.ParseFromString(raw_record.numpy())
                    features = example.features.feature
                    # Find the embedding feature (usually 'embedding' or 'image/embedding')
                    for key in features:
                        fl = features[key].float_list.value
                        if len(fl) >= 512:  # embedding should be large
                            embeddings_by_subject[subj_id].append(np.array(fl, dtype=np.float32))
                            break
            except Exception:
                continue
        processed += 1
        if processed % 5000 == 0:
            print(f"    Processed {processed}/{len(subject_files)} subjects...")

    print(f"  Subjects with CXR embeddings: {len(embeddings_by_subject)}")

    # Average embeddings per subject (may have multiple CXRs)
    subject_embeddings = {}
    for subj_id, emb_list in embeddings_by_subject.items():
        subject_embeddings[subj_id] = np.mean(emb_list, axis=0)

    # Link to cohort via subject_id
    cohort_subjects = cohort.set_index("subject_id")["hadm_id"].to_dict()
    cxr_data = {}
    matched = 0
    for subj_id, hadm_id in cohort_subjects.items():
        if subj_id in subject_embeddings:
            cxr_data[hadm_id] = subject_embeddings[subj_id]
            matched += 1

    print(f"  Matched to cohort: {matched}")

    return cxr_data


def parse_tfrecord_embedding(data):
    """Parse a single TFRecord file to extract float embedding.

    TFRecord format: [length (8 bytes)] [crc (4 bytes)] [data (length bytes)] [crc (4 bytes)]
    The data contains a serialized tf.train.Example protobuf.

    For simplicity, we search for the float_list feature pattern in the raw bytes.
    """
    # TFRecord header: 8-byte length + 4-byte CRC
    if len(data) < 12:
        return None

    length = struct.unpack("<Q", data[:8])[0]
    # Skip header CRC (4 bytes), read record data
    record_data = data[12 : 12 + length]

    # Find float values in the protobuf
    # float_list tag in protobuf: field 2 (Features) → field N (Feature) → field 2 (float_list)
    # For speed, scan for a large block of floats
    # Each float is 4 bytes; embedding is 1536 or 4096 floats
    # Look for the packed float data

    floats = []
    i = 0
    while i < len(record_data) - 4:
        # Look for protobuf wire type 5 (32-bit) repeated pattern
        # Actually, let's just try to find float_list by looking for the feature key "embedding"
        # and then reading packed floats after it

        # Simpler approach: find all 4-byte floats that look reasonable (-100 to 100)
        # This is a heuristic but works for dense embeddings
        if i > len(record_data) - 16:
            break
        i += 1

    # More robust: use tf.io if available, otherwise use a simple parser
    try:
        return _parse_tfrecord_protobuf(record_data)
    except Exception:
        return None


def _parse_tfrecord_protobuf(data):
    """Parse protobuf Example to extract float embedding vector."""
    # Simple protobuf parser for tf.train.Example
    # Example { Features { feature: map<string, Feature> } }
    # Feature { float_list: FloatList { value: repeated float } }

    # Find float values by scanning for packed floats
    # The embedding is typically the largest float_list in the record

    float_lists = []
    i = 0
    n = len(data)

    while i < n:
        # Read protobuf field tag
        if i >= n:
            break

        # Look for sequences of valid IEEE 754 floats
        # Try reading 4096 consecutive floats starting from various offsets
        for target_dim in [4096, 1536, 768, 512]:
            needed = target_dim * 4
            if i + needed <= n:
                try:
                    values = struct.unpack(f"<{target_dim}f", data[i : i + needed])
                    # Check if these look like real embedding values
                    arr = np.array(values, dtype=np.float32)
                    if (
                        not np.any(np.isnan(arr))
                        and not np.any(np.isinf(arr))
                        and np.abs(arr).max() < 1000
                        and np.abs(arr).mean() > 0.001
                        and np.std(arr) > 0.01
                    ):
                        float_lists.append((target_dim, i, arr))
                except struct.error:
                    pass
        i += 1

    if not float_lists:
        return None

    # Return the largest valid float list
    float_lists.sort(key=lambda x: x[0], reverse=True)
    return float_lists[0][2]


# ============================================================================
# Step 5: Assemble and split
# ============================================================================
def assemble_and_split(cohort, lab_features, notes, cxr_data, output_dir):
    """Join all modalities and create train/val/test splits."""
    print("\n=== Step 5: Assembling and splitting ===")

    os.makedirs(output_dir, exist_ok=True)

    # Merge cohort with lab features
    df = cohort.merge(lab_features, on="hadm_id", how="inner")
    print(f"  After lab merge: {len(df)}")

    # Merge with notes
    df = df.merge(notes, on="hadm_id", how="inner")
    print(f"  After text merge: {len(df)}")

    # Mark CXR availability
    df["has_cxr"] = df["hadm_id"].isin(cxr_data)
    n_cxr = df["has_cxr"].sum()
    print(f"  With CXR embeddings: {n_cxr} ({n_cxr/len(df)*100:.1f}%)")

    # Save CXR embeddings separately (too large for CSV)
    cxr_path = os.path.join(output_dir, "cxr_embeddings.pkl")
    with open(cxr_path, "wb") as f:
        pickle.dump(cxr_data, f)
    print(f"  Saved CXR embeddings to {cxr_path}")

    # Split by subject_id (70/15/15)
    subject_ids = df["subject_id"].unique()
    np.random.seed(42)
    np.random.shuffle(subject_ids)

    n = len(subject_ids)
    train_ids = set(subject_ids[: int(0.7 * n)])
    val_ids = set(subject_ids[int(0.7 * n) : int(0.85 * n)])
    test_ids = set(subject_ids[int(0.85 * n) :])

    df["split"] = "train"
    df.loc[df["subject_id"].isin(val_ids), "split"] = "val"
    df.loc[df["subject_id"].isin(test_ids), "split"] = "test"

    # Save
    # Main table (all columns except raw text — text saved separately)
    feature_cols = [c for c in df.columns if c.startswith("lab_")]
    meta_cols = [
        "subject_id",
        "hadm_id",
        "anchor_age",
        "gender",
        "time",
        "event",
        "mortality_1yr",
        "has_cxr",
        "split",
    ]

    # Save full table with text
    full_path = os.path.join(output_dir, "mimic_multimodal.csv")
    df[meta_cols + feature_cols + ["text"]].to_csv(full_path, index=False)
    print(f"  Saved full table: {full_path}")

    # Save per-split
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split]
        split_path = os.path.join(output_dir, f"mimic_{split}.csv")
        split_df[meta_cols + feature_cols + ["text"]].to_csv(split_path, index=False)
        mortality_rate = split_df["mortality_1yr"].mean()
        print(
            f"  {split}: {len(split_df)} samples, mortality={mortality_rate:.3f}"
        )

    # Print lab feature summary
    print(f"\n  Total features: {len(feature_cols)} lab columns")
    print(f"  Total samples (3-modality): {n_cxr} (with CXR)")
    print(f"  Total samples (2-modality): {len(df)} (labs + text)")

    return df


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Assemble MIMIC multimodal dataset")
    parser.add_argument(
        "--mimic_root", default=DEFAULT_MIMIC_ROOT, help="MIMIC data root"
    )
    parser.add_argument(
        "--output_dir", default=DEFAULT_OUTPUT_DIR, help="Output directory"
    )
    parser.add_argument(
        "--skip_cxr", action="store_true", help="Skip CXR embedding loading"
    )
    args = parser.parse_args()

    hosp_dir = os.path.join(args.mimic_root, HOSP_DIR)
    note_dir = os.path.join(args.mimic_root, NOTE_DIR)

    # Check files exist
    if not os.path.exists(os.path.join(hosp_dir, "patients.csv.gz")):
        print(f"ERROR: MIMIC-IV hosp data not found at {hosp_dir}")
        print("  Make sure MIMIC-IV 3.1 download is complete.")
        return

    # Step 1: Base cohort
    cohort = build_base_cohort(hosp_dir)

    # Step 2: Lab features
    lab_features = extract_lab_features(hosp_dir, cohort)

    # Step 3: Discharge notes
    if os.path.exists(os.path.join(note_dir, "discharge.csv.gz")):
        notes = load_discharge_notes(note_dir, cohort)
    else:
        print("\n=== Step 3: Discharge notes NOT YET DOWNLOADED, skipping ===")
        # Create placeholder — all admissions with empty text
        notes = pd.DataFrame({"hadm_id": cohort["hadm_id"], "text": ""})

    # Step 4: CXR embeddings
    if args.skip_cxr:
        print("\n=== Step 4: Skipping CXR embeddings (--skip_cxr) ===")
        cxr_data = {}
    else:
        cxr_data = load_cxr_embeddings(args.mimic_root, cohort)

    # Step 5: Assemble and split
    df = assemble_and_split(cohort, lab_features, notes, cxr_data, args.output_dir)

    print("\n=== Assembly complete! ===")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
