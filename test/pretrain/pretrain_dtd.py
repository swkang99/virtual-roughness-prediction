"""
DTD classification pretraining for the Transformer backbone (§19.1,
whc2027_apt_relabeling_strategy.md).

Pretrains the whole backbone (LSFG + local/global transformer + CNN -- everything in
TransformerRegressor except the final MLP output layer) on DTD's 47-way texture-attribute
classification task, with height/normal inputs held at the fixed "no geometry" constants
(see src/data/dtd_dataset.py). The resulting backbone weights are meant to initialize the
existing, already-locked C0 recipe for fine-tuning on Tier B/A'/A (same CV protocol, same
hyperparameters -- only the initialization changes; see §19.1/§19.3).

This is intentionally a separate, standalone script rather than a mode bolted onto
test/cv/cv_experiment.py: the dataset, loss (cross-entropy vs. regression loss), and
train/val split logic are all different enough that folding it into cv_experiment.py's
already-large argument surface would add risk for no benefit. The ONLY thing this script
shares with the rest of the project is the model backbone class itself.

Usage (run on the GPU machine, after `python -m test.pretrain.pretrain_dtd --data_root
/path/to/dtd --help` to see all options):

    python -m test.pretrain.pretrain_dtd \
        --data_root /path/to/dtd \
        --epochs 60 --batch_size 64 --lr 3e-4 \
        --out output/pretrain_dtd/backbone_dtd.pt

Output: <out> (backbone-only state_dict, safe to hand to load_pretrained_backbone() in
test/cv/cv_experiment.py / test/holdout/holdout_eval.py via --pretrained_ckpt), plus
<out>.meta.json (args, class list, best val accuracy/epoch, for logging/reproducibility)
and <out>.full.pt (full TransformerClassifier state_dict including the classification
head, in case anyone wants to inspect/resume the classifier itself later).
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dtd_dataset import DTD_CLASSES, DTDDataset, build_dtd_split_df
from src.model.prediction.proposed.transformer.transformer_classifier_H import (
    TransformerClassifier,
)


def build_loaders(args):
    train_rows = build_dtd_split_df(args.data_root, "train", args.split_idx)
    val_rows = build_dtd_split_df(args.data_root, "val", args.split_idx)

    print(f"[DTD] train={len(train_rows)} val={len(val_rows)} "
          f"(split_idx={args.split_idx}, {len(DTD_CLASSES)} classes)")

    train_ds = DTDDataset(train_rows, image_size=args.image_size)
    val_ds = DTDDataset(val_rows, image_size=args.image_size)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, drop_last=False, pin_memory=True,
    )
    return train_loader, val_loader


def run_epoch(model, loader, device, optimizer=None):
    """optimizer=None -> eval mode, no grad. Returns (mean_loss, accuracy)."""
    train = optimizer is not None
    model.train(train)

    criterion = nn.CrossEntropyLoss()
    total_loss, total_correct, total_n = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for texture, height, normal, label in loader:
            texture = texture.to(device, non_blocking=True)
            height = height.to(device, non_blocking=True)
            normal = normal.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)

            logits = model(texture, height, normal)
            loss = criterion(logits, label)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bs = label.size(0)
            total_loss += loss.item() * bs
            total_correct += (logits.argmax(dim=1) == label).sum().item()
            total_n += bs

    return total_loss / total_n, total_correct / total_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="extracted DTD folder (contains images/, labels/)")
    ap.add_argument("--split_idx", type=int, default=1, help="DTD predefined split 1-10 (see src/data/dtd_dataset.py docstring)")
    ap.add_argument("--image_size", type=int, default=256, help="must match TransformerRegressor(image_size=...), default 256")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10, help="early stop on val accuracy, 0 = no early stopping")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="output/pretrain_dtd/backbone_dtd.pt")
    ap.add_argument("--device", default=None, help="default: cuda if available else cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(args)

    model = TransformerClassifier(num_classes=len(DTD_CLASSES), image_size=args.image_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = -1.0
    best_epoch = -1
    best_backbone_state = None
    epochs_since_best = 0
    history = []

    t0 = time.time()
    for epoch in range(args.epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device, optimizer=None)

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                             val_loss=val_loss, val_acc=val_acc))
        print(f"[epoch {epoch:03d}] train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_backbone_state = {k: v.detach().cpu().clone()
                                    for k, v in model.backbone_state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if args.patience > 0 and epochs_since_best >= args.patience:
                print(f"[early stop] no val_acc improvement for {args.patience} epochs "
                      f"(best={best_val_acc:.4f} @ epoch {best_epoch})")
                break

    elapsed = time.time() - t0
    print(f"[done] best_val_acc={best_val_acc:.4f} @ epoch {best_epoch} "
          f"({elapsed/3600:.2f}h, {len(history)} epochs run)")

    torch.save(best_backbone_state, out_path)
    torch.save(model.state_dict(), str(out_path) + ".full.pt")

    meta = dict(
        args=vars(args),
        classes=DTD_CLASSES,
        best_val_acc=best_val_acc,
        best_epoch=best_epoch,
        epochs_run=len(history),
        elapsed_hours=elapsed / 3600,
        history=history,
    )
    with open(str(out_path) + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[saved] backbone-only state_dict -> {out_path}")
    print(f"[saved] full classifier state_dict -> {out_path}.full.pt")
    print(f"[saved] metadata -> {out_path}.meta.json")


if __name__ == "__main__":
    main()
