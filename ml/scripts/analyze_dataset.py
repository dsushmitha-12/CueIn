
import json
from pathlib import Path

import pandas as pd


# Locate the CueIn project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Locate the original WLASL metadata
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "WLASL"
    / "start_kit"
    / "WLASL_v0.3.json"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Initial signs supported by CueIn
TARGET_SIGNS = [
    "hello",
    "thank you",
    "please",
    "yes",
    "no",
]

# Load the dataset
with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

print("=" * 60)
print("CUEIN - WLASL DATASET ANALYSIS")
print("=" * 60)

# Analyze the complete dataset
total_glosses = len(dataset)

total_instances = sum(
    len(entry["instances"]) for entry in dataset
)

print("\nCOMPLETE WLASL DATASET")
print(f"Total signs: {total_glosses}")
print(f"Total video instances: {total_instances}")

# Extract metadata for CueIn's target signs
records = []

for entry in dataset:
    gloss = entry["gloss"].strip().lower()

    if gloss not in TARGET_SIGNS:
        continue

    for instance in entry["instances"]:
        records.append({
            "gloss": gloss,
            "video_id": instance.get("video_id"),
            "signer_id": instance.get("signer_id"),
            "split": instance.get("split"),
            "url": instance.get("url"),
            "source": instance.get("source"),
            "fps": instance.get("fps"),
            "frame_start": instance.get("frame_start"),
            "frame_end": instance.get("frame_end"),
            "bbox": instance.get("bbox"),
            "variation_id": instance.get("variation_id"),
        })

# Convert the selected metadata into a table
df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No target signs were found.")

# Verify that every requested sign exists
missing_signs = set(TARGET_SIGNS) - set(df["gloss"])

if missing_signs:
    print(f"\nWARNING: Missing signs: {missing_signs}")

print("\n" + "=" * 60)
print("CUEIN TARGET DATASET")
print("=" * 60)

print(f"\nTarget signs: {df['gloss'].nunique()}")
print(f"Total video instances: {len(df)}")
print(f"Unique video IDs: {df['video_id'].nunique()}")
print(f"Unique signer IDs: {df['signer_id'].nunique()}")
print(f"Missing signer IDs: {df['signer_id'].isna().sum()}")
print(f"Duplicate video IDs: {df['video_id'].duplicated().sum()}")

# Count video instances per sign
print("\nVIDEO INSTANCES PER SIGN")
print(df["gloss"].value_counts().to_string())

# Count unique signers per sign
print("\nUNIQUE SIGNERS PER SIGN")
print(
    df.groupby("gloss")["signer_id"]
    .nunique()
    .to_string()
)

# Examine the original dataset splits
print("\nORIGINAL DATASET SPLITS")
print(df["split"].value_counts().to_string())

# Examine train, validation and test counts per sign
print("\nDATASET SPLIT PER SIGN")

split_table = pd.crosstab(
    df["gloss"],
    df["split"]
)

print(split_table.to_string())

# Examine signer overlap between original splits
print("\nSIGNER OVERLAP BETWEEN SPLITS")

splits = df["split"].dropna().unique()

for i, first_split in enumerate(splits):
    for second_split in splits[i + 1:]:

        first_signers = set(
            df.loc[
                df["split"] == first_split,
                "signer_id"
            ].dropna()
        )

        second_signers = set(
            df.loc[
                df["split"] == second_split,
                "signer_id"
            ].dropna()
        )

        overlap = first_signers & second_signers

        print(
            f"{first_split} vs {second_split}: "
            f"{len(overlap)} overlapping signer IDs"
        )

# Examine original video sources
print("\nVIDEO SOURCES")
print(df["source"].value_counts().to_string())

# Save the filtered metadata
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT_DIR / "cuein_wlasl_metadata.csv"
json_path = OUTPUT_DIR / "cuein_wlasl_metadata.json"

df.to_csv(csv_path, index=False)

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(records, file, indent=4)

print("\n" + "=" * 60)
print("DATASET ANALYSIS COMPLETED")
print("=" * 60)

print(f"\nCSV saved to: {csv_path}")
print(f"JSON saved to: {json_path}")

print(
    "\nNote: These counts represent annotated video "
    "instances, not verified downloadable videos."
)
