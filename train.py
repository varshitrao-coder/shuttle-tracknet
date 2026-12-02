"""Train a TrackNet-style shuttle detector.

Example:
    python train.py --train-root data/train --val-root data/val --out-dir runs/exp1 --amp
    python train.py --train-root data/train --val-root data/val --set train.lr=0.0005 --set model.seq_len=8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from shuttletrack.config import input_size, load_config
from shuttletrack.dataset import ShuttleDataset, find_clips
from shuttletrack.engine import train_one_epoch, validate
from shuttletrack.inference import build_model
from shuttletrack.losses import HeatmapLoss
from shuttletrack.model import count_parameters


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-root", type=Path, required=True, help="split folder in TrackNetV3 layout")
    p.add_argument("--val-root", type=Path, required=True, help="validation split folder")
    p.add_argument("--config", type=Path, default=None, help="YAML config (defaults: configs/default.yaml values)")
    p.add_argument("--out-dir", type=Path, default=Path("runs/exp"))
    p.add_argument("--epochs", type=int, help="override train.epochs")
    p.add_argument("--batch-size", type=int, help="override train.batch_size")
    p.add_argument("--amp", action="store_true", help="enable mixed precision (CUDA only)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", type=Path, help="checkpoint to resume from")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="config override, e.g. train.lr=0.0005 (repeatable)")
    return p.parse_args()


def make_dataset(root: Path, cfg: dict, train: bool) -> ShuttleDataset:
    clips = find_clips(root)
    if not clips:
        raise SystemExit(f"no clips found under {root} (expected <match>/csv/*_ball.csv and <match>/frame/<rally>/)")
    return ShuttleDataset(
        clips,
        seq_len=cfg["model"]["seq_len"],
        input_size=input_size(cfg),
        sigma=cfg["data"]["sigma"],
        stride=cfg["data"]["stride"] if train else cfg["model"]["seq_len"],
        use_background=cfg["model"]["use_background"],
        augment=train,
        flip_prob=cfg["augment"]["flip_prob"],
        jitter=cfg["augment"]["jitter"],
        bg_samples=cfg["data"]["bg_samples"],
    )


def main() -> None:
    args = parse_args()
    overrides = list(args.overrides)
    if args.epochs is not None:
        overrides.append(f"train.epochs={args.epochs}")
    if args.batch_size is not None:
        overrides.append(f"train.batch_size={args.batch_size}")
    if args.amp:
        overrides.append("train.amp=true")
    cfg = load_config(args.config, overrides)
    tcfg = cfg["train"]
    torch.manual_seed(tcfg["seed"])
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    train_set, val_set = make_dataset(args.train_root, cfg, True), make_dataset(args.val_root, cfg, False)
    loader_kw = dict(batch_size=tcfg["batch_size"], num_workers=tcfg["num_workers"], pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, shuffle=True, drop_last=len(train_set) > tcfg["batch_size"], **loader_kw)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kw)

    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"
    if tcfg["amp"] and not use_amp:
        print("AMP requested but not on CUDA; training in float32.")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    loss_fn = HeatmapLoss(gamma=tcfg["loss_gamma"], pos_weight=tcfg["pos_weight"])

    start_epoch, best_f1 = 0, -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_f1 = ckpt["epoch"] + 1, ckpt["best_f1"]

    print(f"train windows: {len(train_set)}  val windows: {len(val_set)}  params: {count_parameters(model):,}")
    for epoch in range(start_epoch, tcfg["epochs"]):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler)
        val_loss, counts = validate(model, val_loader, loss_fn, device, cfg["eval"]["threshold"], cfg["eval"]["tolerance"])
        scheduler.step()

        m = counts.to_dict()
        print(f"epoch {epoch + 1:3d}/{tcfg['epochs']}  train {train_loss:.5f}  val {val_loss:.5f}  "
              f"P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}")
        with open(args.out_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, **m}) + "\n")

        best_f1 = max(best_f1, m["f1"])
        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_f1": best_f1,
            "config": cfg,
        }
        torch.save(ckpt, args.out_dir / "last.pt")
        if m["f1"] >= best_f1:
            torch.save(ckpt, args.out_dir / "best.pt")


if __name__ == "__main__":
    main()
