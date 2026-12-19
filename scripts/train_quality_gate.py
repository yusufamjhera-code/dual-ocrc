"""Train a lightweight MobileNetV3 binary gradability/quality gate.

Supports two transparent modes:
  1. `auto` (default): Uses real ungradable scans (label == -1, e.g. raw DDR or
     Google Brain Messidor-2 `adjudicated_gradable == 0`) when >= 20 ungradable
     samples exist; otherwise falls back automatically to `synthetic_degradation`
     (clearly recorded in `quality_metrics.json`) using clean vs. realistically
     blurred/darkened/noisy retinal images.
  2. `real`: Requires label == -1 samples in --manifest.
  3. `synthetic_degradation`: Trains clean (1) vs. degraded (0) from source scans.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    p = argparse.ArgumentParser(description="Train binary retinal image-gradability gate")
    p.add_argument("--manifest", required=True, help="Harmonized CSV (image_path,label)")
    p.add_argument("--image-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", choices=["auto", "real", "synthetic_degradation"], default="auto")
    p.add_argument("--max-samples", type=int, default=6000, help="Cap sample count for synthetic mode")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    import torch
    import torch.nn as nn
    import timm
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    from dual_ocrc.data import apply_synthetic_degradation

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.image_root)

    raw_rows: list[tuple[str, int]] = []
    with open(args.manifest, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw_rows.append((r["image_path"], int(r["label"])))

    n_ungradable = sum(1 for _, y in raw_rows if y == -1)
    if args.mode == "real" or (args.mode == "auto" and n_ungradable >= 20):
        mode_used = "real_labels"
        if n_ungradable < 2:
            raise RuntimeError(f"--mode real needs ungradable (label=-1) rows; found {n_ungradable}")
        rows = [(rel, 0 if y == -1 else 1) for rel, y in raw_rows]
    else:
        mode_used = "synthetic_degradation"
        gradable = [rel for rel, y in raw_rows if y >= 0]
        if len(gradable) > args.max_samples:
            pick = rng.choice(len(gradable), size=args.max_samples, replace=False)
            gradable = [gradable[int(i)] for i in pick]
        half = len(gradable) // 2
        rows = [(rel, 1) for rel in gradable[:half]] + [(rel, 0) for rel in gradable[half : 2 * half]]
        print(f"[quality_gate] Only {n_ungradable} ungradable rows found -> using {mode_used} ({len(rows)} scans).")

    y_all = np.array([y for _, y in rows])
    tr_idx, val_idx = train_test_split(np.arange(len(rows)), test_size=0.2, stratify=y_all, random_state=args.seed)

    tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    class QDataset(Dataset):
        def __init__(self, idxs: np.ndarray) -> None:
            self.items = [rows[int(i)] for i in idxs]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, i: int):
            rel, y = self.items[i]
            img = Image.open(root / rel).convert("RGB")
            if mode_used == "synthetic_degradation" and y == 0:
                gen = np.random.default_rng(args.seed + i)
                arr = apply_synthetic_degradation(
                    np.asarray(img),
                    blur_sigma=float(gen.uniform(3.0, 7.0)),
                    brightness=float(gen.uniform(0.25, 0.65)),
                    noise_std=float(gen.uniform(8.0, 22.0)),
                    rng=gen,
                )
                img = Image.fromarray(arr)
            return tf(img), float(y)

    tr_loader = DataLoader(QDataset(tr_idx), batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(QDataset(val_idx), batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=1).to(device)
    n_pos = max(int(y_all[tr_idx].sum()), 1)
    n_neg = max(int(len(tr_idx) - n_pos), 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    best_auc = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()

        model.eval()
        probs, trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                probs.extend(torch.sigmoid(model(x.to(device))).squeeze(1).cpu().tolist())
                trues.extend(y.tolist())
        auc = float(roc_auc_score(trues, probs))
        print(f"Epoch {ep:02d}/{args.epochs} | mode={mode_used} | val_auc={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            torch.save({"model": model.state_dict(), "val_auc": auc, "mode": mode_used}, out_dir / "quality_gate.pt")

    with open(out_dir / "quality_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {"mode": mode_used, "best_val_auc": best_auc, "n_train": len(tr_idx), "n_val": len(val_idx), "n_real_ungradable": n_ungradable},
            f,
            indent=2,
        )
    print(f"Saved quality gate ({mode_used}, AUC={best_auc:.4f}) -> {out_dir / 'quality_gate.pt'}")


if __name__ == "__main__":
    main()
