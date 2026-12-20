"""Train a DR severity backbone (ConvNeXt-Tiny, Swin-Tiny, DINOv2-Small) via timm.

Designed for Kaggle GPU (T4/P100) or Apple Silicon MPS. Performs leak-free stratified
train / val / calibration splits and saves the best Quadratic Weighted Kappa checkpoint
along with split CSVs so calibration never touches training images.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DR grading backbone")
    p.add_argument("--manifest", required=True, help="Harmonized CSV: image_path,label,dataset")
    p.add_argument("--image-root", required=True, help="Root folder matching image_path")
    p.add_argument("--out-dir", required=True, help="Output directory for best.pt & splits")
    p.add_argument(
        "--backbone",
        default="convnext_tiny",
        choices=["convnext_tiny", "swin_tiny_patch4_window7_224", "vit_small_patch14_dinov2.lvd142m"],
    )
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="Defaults: 2e-5 (DINOv2/ViT), 1e-4 (Swin), 1.5e-4 (ConvNeXt)")
    p.add_argument("--warmup-epochs", type=int, default=2, help="Linear warmup epochs before cosine decay")
    p.add_argument("--patience", type=int, default=6, help="Early-stopping patience on val QWK (0 disables)")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient norm clipping (0 disables)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--cal-frac", type=float, default=0.15)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ben-graham", action="store_true", help="Apply Ben Graham preprocessing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn as nn
    import timm
    from PIL import Image
    from sklearn.metrics import cohen_kappa_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from dual_ocrc.data import ben_graham_preprocess

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.image_root)

    rows: list[tuple[str, int]] = []
    with open(args.manifest, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lbl = int(r["label"])
            if lbl >= 0:
                rows.append((r["image_path"], lbl))

    labels_all = np.array([y for _, y in rows])
    tr_idx, hold_idx = train_test_split(
        np.arange(len(rows)),
        test_size=args.val_frac + args.cal_frac,
        stratify=labels_all,
        random_state=args.seed,
    )
    rel_cal = args.cal_frac / (args.val_frac + args.cal_frac)
    val_idx, cal_idx = train_test_split(
        hold_idx, test_size=rel_cal, stratify=labels_all[hold_idx], random_state=args.seed
    )

    def _save_split(name: str, idxs: np.ndarray) -> None:
        with open(out_dir / f"split_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "label"])
            for i in idxs:
                w.writerow(rows[int(i)])

    _save_split("train", tr_idx)
    _save_split("val", val_idx)
    _save_split("cal", cal_idx)

    # Inverse-frequency class weights capped to avoid unstable gradients
    counts = np.bincount(labels_all[tr_idx], minlength=5).astype(np.float32)
    cls_weights = np.clip(counts.sum() / (5.0 * np.maximum(counts, 1.0)), 0.5, 8.0)

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    class DRDataset(Dataset):
        def __init__(self, idxs: np.ndarray, tf) -> None:
            self.items = [rows[int(i)] for i in idxs]
            self.tf = tf

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            rel, y = self.items[idx]
            img = Image.open(root / rel).convert("RGB")
            if args.ben_graham:
                img = Image.fromarray(ben_graham_preprocess(np.asarray(img), out_size=args.img_size))
            return self.tf(img), y

    tr_loader = DataLoader(DRDataset(tr_idx, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(DRDataset(val_idx, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

    extra_kwargs = {}
    if "vit_" in args.backbone or "swin_" in args.backbone:
        extra_kwargs["img_size"] = args.img_size
    model = timm.create_model(args.backbone, pretrained=True, num_classes=5, **extra_kwargs).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights, device=device), label_smoothing=0.05)
    if args.lr is not None:
        lr = args.lr
    elif "dinov2" in args.backbone or "vit_" in args.backbone:
        lr = 2e-5
    elif "swin_" in args.backbone:
        lr = 1e-4
    else:
        lr = 1.5e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    print(f"Training {args.backbone} | lr={lr:.1e} | epochs={args.epochs} | warmup={args.warmup_epochs} | patience={args.patience} | grad_clip={args.grad_clip}")
    warmup = max(0, min(args.warmup_epochs, args.epochs - 1))
    if warmup > 0:
        sched_w = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - warmup)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[sched_w, sched_c], milestones=[warmup])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_qwk = -1.0
    stale_epochs = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * x.size(0)
        scheduler.step()
        tr_loss /= max(len(tr_idx), 1)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                trues.extend(y.tolist())
        qwk = float(cohen_kappa_score(trues, preds, weights="quadratic"))
        cur_lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_qwk": qwk, "lr": cur_lr})
        print(f"Epoch {epoch:02d}/{args.epochs} | lr={cur_lr:.2e} | train_loss={tr_loss:.4f} | val_qwk={qwk:.4f}")
        if qwk > best_qwk + 1e-4:
            best_qwk = qwk
            stale_epochs = 0
            torch.save({"model": model.state_dict(), "backbone": args.backbone, "val_qwk": qwk, "epoch": epoch}, out_dir / "best.pt")
        else:
            stale_epochs += 1
            if args.patience > 0 and stale_epochs >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (no val QWK gain for {args.patience} epochs).")
                break

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"backbone": args.backbone, "best_val_qwk": best_qwk, "history": history}, f, indent=2)
    print(f"Saved best checkpoint (QWK={best_qwk:.4f}) -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
