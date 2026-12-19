"""Train a lightweight binary gradability/quality gate using DDR's ungradable class.

Label convention in harmonized DDR manifest:
    label >= 0 -> gradable   (target = 1)
    label == -1 -> ungradable (target = 0)

Outputs a compact MobileNetV3 checkpoint (`quality_gate.pt`) producing gradability
scores in [0, 1] for clinical deferral.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description="Train DDR binary image-gradability gate")
    p.add_argument("--manifest", required=True, help="Harmonized DDR CSV including label=-1")
    p.add_argument("--image-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=8)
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

    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.image_root)

    rows = []
    with open(args.manifest, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw = int(r["label"])
            rows.append((r["image_path"], 0 if raw == -1 else 1))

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
            return tf(Image.open(root / rel).convert("RGB")), float(y)

    tr_loader = DataLoader(QDataset(tr_idx), batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(QDataset(val_idx), batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=1).to(device)
    n_pos = max(int(y_all[tr_idx].sum()), 1)
    n_neg = max(int(len(tr_idx) - n_pos), 1)
    pos_weight = torch.tensor([n_neg / n_pos], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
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
                p_grad = torch.sigmoid(model(x.to(device))).squeeze(1).cpu().tolist()
                probs.extend(p_grad)
                trues.extend(y.tolist())
        auc = float(roc_auc_score(trues, probs))
        print(f"Epoch {ep:02d}/{args.epochs} | val_auc={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            torch.save({"model": model.state_dict(), "val_auc": auc}, out_dir / "quality_gate.pt")

    with open(out_dir / "quality_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_val_auc": best_auc, "n_train": len(tr_idx), "n_val": len(val_idx)}, f, indent=2)
    print(f"Saved quality gate (AUC={best_auc:.4f}) -> {out_dir / 'quality_gate.pt'}")


if __name__ == "__main__":
    main()
