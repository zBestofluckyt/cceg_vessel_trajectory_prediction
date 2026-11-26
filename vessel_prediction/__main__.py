"""Train and evaluate the Track A forecasting models."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .data import TrackSplit
from .models.backbones import BACKBONES, build_backbone
from .models.framework import CONTEXTS, ContextForecaster
from .normalizer import GlobalNormalizer
from .training import augment, batches, evaluate, forecast_loss, to_device


def configure(device):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def protocol(args):
    transformer = args.backbone == "itransformer"
    pure_tcn = not args.contexts and args.backbone == "tcn"
    dma_tcn = pure_tcn and args.region == "dma"
    dma_transformer = transformer and not args.contexts and args.region == "dma"
    return dict(
        epochs=args.epochs or (100 if transformer else 80),
        batch_size=args.batch_size or (256 if transformer or dma_tcn else 128),
        lr=args.lr or (5e-4 if transformer or dma_tcn else 3e-4),
        criterion="normalized_huber" if pure_tcn else "ADE_m",
        patience=(20 if pure_tcn else 25 if transformer else 0)
        if not args.contexts
        else 0,
        min_epochs=(32 if pure_tcn else 40 if transformer else 0)
        if not args.contexts
        else 0,
        loss_weight=1.3 if dma_transformer else 1.0,
        use_ade=transformer,
        dma_tcn=dma_tcn,
    )


def open_split(args, split, contexts, *, plain_csv=False):
    dataset = TrackSplit(
        args.track_root,
        split,
        contexts,
        context_root=args.context_root,
        subset_root=args.subset_root,
        quality_root=args.quality_root,
        osm_screen=args.osm_screen,
        plain_csv=plain_csv,
        limit=args.limit,
    )
    print(f"{split}: {len(dataset):,} samples", flush=True)
    return dataset


def build_model(backbone, contexts, norm):
    if contexts:
        return ContextForecaster(backbone, contexts, norm.mean, norm.std)
    return build_backbone(backbone)


def train(args):
    device = configure(args.device)
    settings = protocol(args)
    contexts = args.contexts
    output = args.output
    train_set = open_split(args, "train", contexts, plain_csv=settings["dma_tcn"])
    val_set = open_split(args, "val", contexts, plain_csv=settings["dma_tcn"])
    if train_set.vessels & val_set.vessels:
        raise ValueError("Training and validation vessel IDs overlap")
    norm, port_stats = train_set.fit()
    train_set.normalize(norm, port_stats)
    val_set.normalize(norm, port_stats)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    model = build_model(args.backbone, contexts, norm).to(device)
    if not settings["dma_tcn"]:
        seed_everything(args.seed + 10000)
    scale = None
    if settings["use_ade"]:
        position_std = norm.std[:2]
        scale = torch.as_tensor(position_std / position_std.mean(), device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings["epochs"], eta_min=1e-6
    )
    batch_size = settings["batch_size"]
    val_rng = (
        None if settings["dma_tcn"] else torch.Generator().manual_seed(args.seed + 2)
    )
    val_loader = batches(val_set, batch_size, device, val_rng)
    pure_rng = (
        None if settings["dma_tcn"] else torch.Generator().manual_seed(args.seed + 1)
    )
    train_loader = batches(train_set, batch_size, device, pure_rng, shuffle=True)
    cohort = (
        "osm"
        if args.osm_screen
        else "subset"
        if args.subset_root is not None
        else "all"
    )
    with (output / "run.json").open("x", encoding="utf-8") as file:
        json.dump(
            {
                **settings,
                "backbone": args.backbone,
                "contexts": contexts,
                "region": args.region,
                "seed": args.seed,
                "limit": args.limit,
                "cohort": cohort,
                "torch": str(torch.__version__),
            },
            file,
            indent=2,
        )
        file.write("\n")
    best, stale = math.inf, 0
    fields = ["epoch", "train_loss", "val_ADE_m", "val_FDE_m", "val_Huber", "lr"]
    with (output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            if contexts:
                shuffle_rng = torch.Generator().manual_seed(args.seed + epoch)
                train_loader = batches(
                    train_set, batch_size, device, shuffle_rng, shuffle=True
                )
                mask_rng = torch.Generator(device=device).manual_seed(
                    args.seed + 20000 + epoch
                )
            total = 0.0
            for step, batch in enumerate(train_loader):
                history, target, inputs = to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                if contexts:
                    augment(inputs, len(history), device, mask_rng)
                    torch.manual_seed(args.seed + 10000 + epoch * 100000 + step)
                    prediction, aux = model(history, **inputs, return_aux=True)
                else:
                    prediction, aux = model(history), None
                loss = forecast_loss(
                    prediction, target, aux, scale, settings["loss_weight"]
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                total += loss.item() * len(history)
            metrics, _ = evaluate(
                model,
                val_loader,
                norm,
                device,
                context=bool(contexts),
                batch_mean_loss=settings["dma_tcn"],
            )
            row = dict(
                epoch=epoch,
                train_loss=total / len(train_set),
                val_ADE_m=metrics["ADE_m"],
                val_FDE_m=metrics["FDE_m"],
                val_Huber=metrics["normalized_huber"],
                lr=optimizer.param_groups[0]["lr"],
            )
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row), flush=True)
            scheduler.step()
            value = metrics[settings["criterion"]]
            if value < best:
                best, stale = value, 0
                temporary = output / "best.pt.tmp"
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        backbone=args.backbone,
                        contexts=contexts,
                        region=args.region,
                        cohort=cohort,
                        epoch=epoch,
                        batch_size=batch_size,
                        norm_mean=norm.mean.tolist(),
                        norm_std=norm.std.tolist(),
                        port_stats=port_stats,
                        validation=metrics,
                    ),
                    temporary,
                )
                temporary.replace(output / "best.pt")
            elif settings["criterion"] == "ADE_m" or epoch >= settings["min_epochs"]:
                if not settings["dma_tcn"] or epoch > settings["min_epochs"]:
                    stale += 1
            if (
                settings["patience"]
                and epoch >= settings["min_epochs"]
                and stale >= settings["patience"]
            ):
                break
    print(f"Best checkpoint: {output / 'best.pt'}", flush=True)


def test(args):
    device = configure(args.device)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    norm = GlobalNormalizer()
    norm.mean = np.asarray(checkpoint["norm_mean"], dtype=np.float32)
    norm.std = np.asarray(checkpoint["norm_std"], dtype=np.float32)
    contexts = checkpoint["contexts"]
    if not args.osm_screen and args.subset_root is None:
        if checkpoint["cohort"] == "subset":
            raise ValueError(
                "Pass --subset-root to evaluate the same cohort as training"
            )
        args.osm_screen = checkpoint["cohort"] == "osm"
    dma_tcn = (
        not contexts
        and checkpoint["backbone"] == "tcn"
        and checkpoint["region"] == "dma"
    )
    dataset = open_split(args, "test", contexts, plain_csv=dma_tcn)
    dataset.normalize(norm, checkpoint["port_stats"])
    model = build_model(checkpoint["backbone"], contexts, norm).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    loader = batches(dataset, args.batch_size or checkpoint["batch_size"], device)
    metrics, values = evaluate(
        model,
        loader,
        norm,
        device,
        context=bool(contexts),
        outputs=bool(args.predictions),
    )
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("xb") as file:
            np.savez_compressed(file, **values)
    print(json.dumps(metrics, indent=2))


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train using train and val only")
    testing = commands.add_parser("test", help="evaluate a selected checkpoint on test")
    for command in (training, testing):
        command.add_argument("--track-root", type=Path, required=True)
        command.add_argument(
            "--context-root", type=Path, help="defaults to <track-root>/context_v1"
        )
        command.add_argument(
            "--quality-root",
            type=Path,
            help="required when neighbor context is enabled",
        )
        cohort = command.add_mutually_exclusive_group()
        cohort.add_argument(
            "--osm-screen",
            action="store_true",
            help="apply the paper's shoreline consistency screen",
        )
        cohort.add_argument(
            "--subset-root",
            type=Path,
            help="directory of exact sample IDs or subset CSV files",
        )
        command.add_argument(
            "--device", choices=("auto", "cpu", "cuda"), default="auto"
        )
        command.add_argument("--batch-size", type=positive)
        command.add_argument(
            "--limit", type=positive, help="first N examples per split, for smoke tests"
        )
    training.add_argument("--backbone", choices=BACKBONES, required=True)
    training.add_argument("--region", choices=("piraeus", "dma"), required=True)
    training.add_argument(
        "--contexts", nargs="+", choices=(*CONTEXTS, "none", "all"), default=["none"]
    )
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--epochs", type=positive)
    training.add_argument("--lr", type=float)
    training.add_argument("--seed", type=int, default=1)
    testing.add_argument("--checkpoint", type=Path, required=True)
    testing.add_argument(
        "--predictions", type=Path, help="optional test forecasts as an NPZ file"
    )
    args = parser.parse_args()
    if args.command == "test":
        test(args)
        return
    if args.contexts == ["none"]:
        args.contexts = []
    elif args.contexts == ["all"]:
        args.contexts = list(CONTEXTS)
    elif not set(args.contexts).issubset(CONTEXTS) or len(set(args.contexts)) != len(
        args.contexts
    ):
        parser.error("use 'none', 'all', or a list of distinct context sources")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be positive and finite")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory")
    train(args)


if __name__ == "__main__":
    main()
