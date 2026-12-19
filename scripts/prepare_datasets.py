"""Harmonize public DR datasets (EyePACS, APTOS, IDRiD, Messidor-2, DDR) into unified CSVs.

Handles nested folders (e.g. DR_grading/DR_grading, resized_train_cropped/resized_train_cropped),
DDR both as .csv (`id_code,diagnosis`) and .txt (`filename label`), EyePACS `trainLabels_cropped.csv`,
IDRiD CSV/images under URL-encoded directories, and Google Brain `messidor_data.csv`
(`adjudicated_gradable == 0 -> label = -1`).

Outputs CSV files with schema:
    image_path,label,dataset
where image_path is relative to --image-dir and label is 0-4 (ICDR) or -1 (ungradable).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _build_image_index(image_dir: Path) -> dict[str, str]:
    """Index images recursively by both full filename (lower) and stem (lower)."""
    index: dict[str, str] = {}
    for p in image_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            rel = str(p.relative_to(image_dir))
            index.setdefault(p.name.lower(), rel)
            index.setdefault(p.stem.lower(), rel)
    return index


def _lookup(index: dict[str, str], raw_id: str) -> str | None:
    clean = str(raw_id).strip()
    if clean.lower() in index:
        return index[clean.lower()]
    stem = Path(clean).stem.lower()
    return index.get(stem)


def harmonize_csv(dataset: str, image_dir: Path, csv_path: Path, out_path: Path) -> None:
    """Map dataset-specific CSV/TXT formats to (image_path, label, dataset)."""
    print(f"[{dataset}] Indexing images under {image_dir} ...")
    index = _build_image_index(image_dir)
    print(f"[{dataset}] Found {len(set(index.values()))} unique images.")

    rows: list[dict[str, object]] = []
    if dataset == "ddr" and csv_path.suffix.lower() == ".txt":
        with open(csv_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                rel = _lookup(index, parts[0])
                if rel is None:
                    continue
                raw_label = int(parts[1])
                rows.append({"image_path": rel, "label": (-1 if raw_label == 5 else raw_label), "dataset": dataset})
    else:
        df = pd.read_csv(csv_path)
        cols = {c.lower().strip(): c for c in df.columns}
        if dataset in {"aptos", "ddr"}:
            id_col = cols.get("id_code") or cols.get("image") or list(df.columns)[0]
            y_col = cols.get("diagnosis") or cols.get("level") or list(df.columns)[1]
            for _, r in df.iterrows():
                rel = _lookup(index, r[id_col])
                if rel is None or pd.isna(r[y_col]):
                    continue
                raw_y = int(float(r[y_col]))
                lbl = -1 if (dataset == "ddr" and raw_y == 5) else raw_y
                rows.append({"image_path": rel, "label": lbl, "dataset": dataset})
        elif dataset == "eyepacs":
            id_col = cols["image"]
            y_col = cols["level"]
            for _, r in df.iterrows():
                rel = _lookup(index, r[id_col])
                if rel is None or pd.isna(r[y_col]):
                    continue
                rows.append({"image_path": rel, "label": int(float(r[y_col])), "dataset": dataset})
        elif dataset == "idrid":
            id_col = cols.get("image name") or cols.get("image_id") or list(df.columns)[0]
            y_col = cols.get("retinopathy grade") or cols.get("grade") or list(df.columns)[1]
            for _, r in df.iterrows():
                rel = _lookup(index, r[id_col])
                if rel is None or pd.isna(r[y_col]):
                    continue
                rows.append({"image_path": rel, "label": int(float(r[y_col])), "dataset": dataset})
        elif dataset == "messidor2":
            id_col = cols.get("image_id") or cols.get("id_code") or list(df.columns)[0]
            y_col = cols.get("adjudicated_dr_grade") or cols.get("diagnosis") or list(df.columns)[1]
            g_col = cols.get("adjudicated_gradable")
            for _, r in df.iterrows():
                rel = _lookup(index, r[id_col])
                if rel is None:
                    continue
                if g_col is not None and not pd.isna(r[g_col]) and int(float(r[g_col])) == 0:
                    lbl = -1
                elif pd.isna(r[y_col]):
                    continue
                else:
                    lbl = int(float(r[y_col]))
                rows.append({"image_path": rel, "label": lbl, "dataset": dataset})
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise RuntimeError(f"[{dataset}] Matched 0 images! Check {csv_path} vs {image_dir}")
    out_df = out_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[{dataset}] Saved {len(out_df)} harmonized rows -> {out_path}")
    print(f"[{dataset}] Class distribution: {out_df['label'].value_counts().sort_index().to_dict()}")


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
