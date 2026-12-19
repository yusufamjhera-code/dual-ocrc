"""Harmonize public DR datasets (EyePACS, APTOS, IDRiD, Messidor-2, DDR) into unified CSVs.

Outputs CSV files with schema:
    image_path,label,dataset
where label is 0-4 (ICDR severity grade) or -1 (DDR ungradable scan).

Example:
    python3 scripts/prepare_datasets.py --dataset aptos --image-dir /kaggle/input/aptos2019/train_images --csv /kaggle/input/aptos2019/train.csv --out data/manifests/aptos.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _resolve_image(image_dir: Path, stem_or_name: str) -> str | None:
    cand = image_dir / stem_or_name
    if cand.exists():
        return str(cand.relative_to(image_dir))
    for ext in IMG_EXTS:
        p = image_dir / f"{stem_or_name}{ext}"
        if p.exists():
            return str(p.relative_to(image_dir))
    return None


def harmonize_csv(dataset: str, image_dir: Path, csv_path: Path, out_path: Path) -> None:
    """Map dataset-specific column names to (image_path, label, dataset)."""
    if dataset == "ddr":
        # DDR official grading txt uses whitespace-separated: filename label (5 = ungradable -> -1)
        rows = []
        with open(csv_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                rel = _resolve_image(image_dir, parts[0])
                if rel is None:
                    continue
                raw_label = int(parts[1])
                label = -1 if raw_label == 5 else raw_label
                rows.append({"image_path": rel, "label": label, "dataset": dataset})
        out_df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(csv_path)
        cols = {c.lower().strip(): c for c in df.columns}
        if dataset == "aptos":
            id_col, y_col = cols["id_code"], cols["diagnosis"]
        elif dataset == "eyepacs":
            id_col, y_col = cols["image"], cols["level"]
        elif dataset == "idrid":
            id_col = cols.get("image name") or next(iter(df.columns))
            y_col = cols.get("retinopathy grade") or list(df.columns)[1]
        elif dataset == "messidor2":
            id_col = cols.get("image_id") or cols.get("id_code") or next(iter(df.columns))
            y_col = cols.get("adjudicated_dr_grade") or cols.get("diagnosis") or list(df.columns)[1]
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        rows = []
        for _, r in df.iterrows():
            raw_id = str(r[id_col]).strip()
            rel = _resolve_image(image_dir, raw_id)
            if rel is None or pd.isna(r[y_col]):
                continue
            rows.append({"image_path": rel, "label": int(r[y_col]), "dataset": dataset})
        out_df = pd.DataFrame(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[{dataset}] Saved {len(out_df)} harmonized rows -> {out_path}")
    print("Class distribution:", out_df["label"].value_counts().sort_index().to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="Harmonize DR dataset manifests")
    parser.add_argument("--dataset", required=True, choices=["eyepacs", "aptos", "idrid", "messidor2", "ddr"])
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    harmonize_csv(args.dataset, args.image_dir, args.csv, args.out)


if __name__ == "__main__":
    main()
