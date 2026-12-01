import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import MODEL_REGISTRY, build_model
from utils.metrics import SegmentationMetrics
from utils.risid import RiSIDTiles, paired_filenames, split_filenames


def run_epoch(model, loader, *, batch_size, device, weights, scaler, optimizer=None):
    training = optimizer is not None
    model.train(training)
    metrics = None if training else SegmentationMetrics(len(weights), device)
    total_loss = torch.zeros((), device=device)
    total_weight = torch.zeros((), device=device)

    phase = "Train" if training else "Val"
    with torch.set_grad_enabled(training):
        for image_group, mask_group in tqdm(loader, desc=phase, unit="group", leave=False, disable=None):
            images = image_group.flatten(0, 1)
            masks = mask_group.flatten(0, 1)
            if training:
                order = torch.randperm(len(images))
                images, masks = images[order], masks[order]

            for image_batch, mask_batch in zip(images.split(batch_size), masks.split(batch_size)):
                image_batch = image_batch.to(device, dtype=torch.float32, non_blocking=True).div_(255)
                mask_batch = mask_batch.to(device, dtype=torch.long, non_blocking=True)
                if training:
                    optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                    logits = model(image_batch)
                    loss_sum = F.cross_entropy(logits, mask_batch, weight=weights, reduction="sum")
                    weight_sum = weights[mask_batch].sum()
                    loss = loss_sum / weight_sum

                if training:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    metrics.update(logits, mask_batch)

                total_loss += loss_sum.detach()
                total_weight += weight_sum

    scores = {"loss": (total_loss / total_weight).item()}
    if metrics is not None:
        scores.update(metrics.compute())
    return scores


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(config, config_dir):
    settings = config["training"]
    dataset = config["dataset"]
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device_name = settings["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    use_cuda = device.type == "cuda"
    num_classes = dataset["out_channels"]
    if dataset["in_channels"] != 3 or not 2 <= num_classes <= 256:
        raise ValueError("Use 3 RGB input channels and 2 to 256 classes for integer PNG masks")
    if settings["background_weight"] <= 0:
        raise ValueError("training.background_weight must be positive")
    if settings["epochs"] < 1 or settings["batch_size"] < 1:
        raise ValueError("training.epochs and training.batch_size must be positive")

    root = config_dir / Path(dataset["root"]).expanduser()
    image_dir = root / dataset["images"]
    mask_dir = root / dataset["masks"]
    filenames = paired_filenames(image_dir, mask_dir)
    train_names, val_names = split_filenames(filenames, settings["val_fraction"], seed)
    tile_size = dataset["image_size"]
    train_data = RiSIDTiles(image_dir, mask_dir, train_names, tile_size, num_classes, augment=True)
    val_data = RiSIDTiles(image_dir, mask_dir, val_names, tile_size, num_classes)

    loader_options = {
        "batch_size": settings["images_per_load"],
        "num_workers": settings["num_workers"],
        "persistent_workers": settings["num_workers"] > 0,
        "pin_memory": use_cuda,
    }
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, **loader_options)

    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and settings["amp"])
    weights = torch.ones(num_classes, device=device)
    weights[0] = settings["background_weight"]

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = config_dir / Path(settings["output_dir"]).expanduser()
    run_dir = output / f"{config['model']['name']}_{timestamp}"
    run_dir.mkdir(parents=True)
    split = {"train": [name.as_posix() for name in train_names], "val": [name.as_posix() for name in val_names]}
    (run_dir / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Device: {device} | Model: {config['model']['name']} | AMP: {scaler.is_enabled()}", flush=True)
    print(f"Train: {len(train_data)} images, {len(train_data) * train_data.tiles_per_image} tiles", flush=True)
    print(f"Val: {len(val_data)} images, {len(val_data) * val_data.tiles_per_image} tiles", flush=True)
    print(f"Outputs: {run_dir}", flush=True)

    best_iou = -1.0
    epoch_options = {"batch_size": settings["batch_size"], "device": device, "weights": weights, "scaler": scaler}
    with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as csv_file:
        for epoch in range(1, settings["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_scores = run_epoch(model, train_loader, optimizer=optimizer, **epoch_options)
            val_scores = run_epoch(model, val_loader, **epoch_options)
            scheduler.step()

            row = {"epoch": epoch, "lr": lr, "train_loss": train_scores["loss"]}
            row.update({f"val_{key}": value for key, value in val_scores.items()})
            if epoch == 1:
                writer = csv.DictWriter(csv_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            csv_file.flush()

            foreground_iou = val_scores["foreground_miou"]
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_foreground_miou": foreground_iou,
                "config": config,
            }
            save_checkpoint(run_dir / "last.pt", checkpoint)
            if foreground_iou > best_iou:
                best_iou = foreground_iou
                save_checkpoint(run_dir / "best.pt", checkpoint)

            print(
                f"Epoch {epoch}/{settings['epochs']} | train loss {train_scores['loss']:.4f} "
                f"| val loss {val_scores['loss']:.4f} | val mIoU {val_scores['miou']:.4f} "
                f"| val foreground mIoU {foreground_iou:.4f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description="Train a semantic segmentation model on RiSID")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if args.model:
        config["model"]["name"] = args.model
    if args.root:
        config["dataset"]["root"] = args.root
    train(config, config_path.parent)


if __name__ == "__main__":
    main()
