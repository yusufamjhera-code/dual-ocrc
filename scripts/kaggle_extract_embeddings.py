"""Export DR backbone embeddings, logits, labels, and optional gradability scores to .npz."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract DR embeddings, logits & quality scores to .npz")
    parser.add_argument(
        "--backbone",
        type=str,
        default="convnext_tiny",
        choices=["convnext_tiny", "swin_tiny_patch4_window7_224", "vit_small_patch14_dinov2.lvd142m"],
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to fine-tuned best.pt")
    parser.add_argument("--quality-checkpoint", type=str, default=None, help="Optional quality_gate.pt path")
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
    from torchvision import transforms

    class RetinalCSVDataset(Dataset):
        def __init__(self, csv_path: str, image_root: str, tf) -> None:
            self.root = Path(image_root)
            self.tf = tf
            self.rows: list[tuple[str, int]] = []
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    self.rows.append((row["image_path"], int(row["label"])))

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            rel_path, label = self.rows[idx]
            img = Image.open(self.root / rel_path).convert("RGB")
            return self.tf(img), label, rel_path

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    extra_kwargs = {}
    if "vit_" in args.backbone or "swin_" in args.backbone:
        extra_kwargs["img_size"] = args.img_size
    model = timm.create_model(args.backbone, pretrained=False, num_classes=5, **extra_kwargs)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    model.to(device).eval()

    q_model = None
    if args.quality_checkpoint:
        q_model = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=1)
        q_state = torch.load(args.quality_checkpoint, map_location="cpu")
        q_model.load_state_dict(q_state["model"] if "model" in q_state else q_state, strict=True)
        q_model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    loader = DataLoader(RetinalCSVDataset(args.csv, args.image_root, tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

    all_emb, all_logits, all_labels, all_q, all_ids = [], [], [], [], []
    with torch.no_grad():
        for x, y, img_ids in loader:
            x = x.to(device)
            feats = model.forward_features(x)
            emb = model.forward_head(feats, pre_logits=True)
            logits = model.forward_head(feats, pre_logits=False)
            all_emb.append(emb.cpu().numpy().astype(np.float32))
            all_logits.append(logits.cpu().numpy().astype(np.float32))
            all_labels.append(y.numpy().astype(np.int64))
            if q_model is not None:
                q_prob = torch.sigmoid(q_model(x)).squeeze(1).cpu().numpy().astype(np.float32)
            else:
                q_prob = np.ones(x.size(0), dtype=np.float32)
            all_q.append(q_prob)
            all_ids.extend(img_ids)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=np.concatenate(all_emb, axis=0),
        logits=np.concatenate(all_logits, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        quality_scores=np.concatenate(all_q, axis=0),
        image_ids=np.asarray(all_ids),
    )
    print(f"Saved {len(all_ids)} rows -> {out_path}")


if __name__ == "__main__":
    main()
