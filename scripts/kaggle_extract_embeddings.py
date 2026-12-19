"""Template for one-time backbone feature & logit export on Kaggle GPU.

Run this notebook script inside Kaggle (T4/P100 GPU) where EyePACS, APTOS 2019,
IDRiD, Messidor-2, and DDR images are mounted without touching your MacBook Air M4 SSD.
Download only the resulting compact `.npz` files into `artifacts/`.

Each saved `.npz` contains:
    embeddings: float32 (N, D)
    logits:     float32 (N, 5)
    labels:     int64   (N,)      # 0-4 ICDR grade (-1 if ungradable)
    image_ids:  str     (N,)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract DR embeddings & logits to .npz")
    parser.add_argument("--backbone", type=str, default="convnext_tiny",
                        choices=["convnext_tiny", "swin_tiny_patch4_window7_224", "vit_small_patch14_dinov2.lvd142m"])
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to fine-tuned .pt weights")
    parser.add_argument("--csv", type=str, required=True, help="CSV with columns: image_path,label")
    parser.add_argument("--image-root", type=str, required=True, help="Base folder containing retinal images")
    parser.add_argument("--output", type=str, required=True, help="Output .npz path")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import csv
    import torch
    import timm
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    class RetinalCSVDataset(Dataset):
        def __init__(self, csv_path: str, image_root: str, transform) -> None:
            self.root = Path(image_root)
            self.transform = transform
            self.rows: list[tuple[str, int]] = []
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.rows.append((row["image_path"], int(row["label"])))

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            rel_path, label = self.rows[idx]
            img = Image.open(self.root / rel_path).convert("RGB")
            return self.transform(img), label, rel_path

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model = timm.create_model(args.backbone, pretrained=False, num_classes=5)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    model.to(device).eval()

    data_cfg = timm.data.resolve_model_data_config(model)
    data_cfg["input_size"] = (3, args.img_size, args.img_size)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    ds = RetinalCSVDataset(args.csv, args.image_root, transform)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    all_emb, all_logits, all_labels, all_ids = [], [], [], []
    with torch.no_grad():
        for x, y, img_ids in loader:
            x = x.to(device)
            feats = model.forward_features(x)
            emb = model.forward_head(feats, pre_logits=True)
            logits = model.forward_head(feats, pre_logits=False)
            all_emb.append(emb.cpu().numpy().astype(np.float32))
            all_logits.append(logits.cpu().numpy().astype(np.float32))
            all_labels.append(y.numpy().astype(np.int64))
            all_ids.extend(img_ids)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=np.concatenate(all_emb, axis=0),
        logits=np.concatenate(all_logits, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        image_ids=np.asarray(all_ids),
    )
    print(f"Saved {len(all_ids)} rows -> {out_path}")


if __name__ == "__main__":
    main()
