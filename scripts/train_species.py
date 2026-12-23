"""Train the WildSentinel species classifier from a configuration file.

Run from the repository root with PYTHONPATH=src:. The two-stage
training procedure follows scripts/train.py. The best epoch is the one
with the highest validation macro F1 over the species. Its validation
predictions are saved, so that experiments can be compared without a GPU.

The test split is never read.
"""

import argparse
import fcntl
import hashlib
import json
import math
import re
import time

from pathlib import Path

from scripts.train import atomic, stage_for, update_stop, write_csv

import torch

from torch.utils.tensorboard import SummaryWriter

from wildsentinel.evaluation.species import (
    class_f1,
    confusion_matrix,
    macro_f1,
)
from wildsentinel.training.augmentation import BatchImageTransform
from wildsentinel.training.class_weights import (
    inverse_sqrt_frequency_weights,
)
from wildsentinel.training.config import (
    SPECIES_TASK,
    load_training_config,
    validate_training_config,
)
from wildsentinel.training.dataloader import (
    create_training_loaders,
    set_training_epoch,
)
from wildsentinel.training.model import build_model
from wildsentinel.training.optimizer import (
    build_optimizer,
    validate_optimizer_groups,
)
from wildsentinel.training.reproducibility import (
    capture_rng_state,
    configure_reproducibility,
    create_augmentation_generator,
    restore_rng_state,
)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--seed", type=int,
        help="Replace the configured seed. Requires --output-dir.")
    parser.add_argument(
        "--stop-after", type=int,
        help="Pause after this epoch. A later run resumes from it.")
    arguments = parser.parse_args()

    if arguments.stop_after is not None and arguments.stop_after <= 0:
        parser.error("--stop-after must be positive")

    if arguments.seed is not None and arguments.output_dir is None:
        parser.error("--seed requires --output-dir")

    return arguments


def cache_digests(config):
    """Identify the train and validation caches by their metadata."""

    root = Path(config["dataset"]["cache_dir"])

    return {
        split: hashlib.sha256(
            (root / split / "metadata.json").read_bytes()
        ).hexdigest()
        for split in ("train", "val")
    }


def prediction_rows(records, names, probabilities):
    """Describe the validation predictions of the best epoch."""

    predicted = probabilities.argmax(1).tolist()

    return [
        {
            "file_name": record["file_name"],
            "location": record["location"],
            "label": record["label"],
            "predicted": names[index],
            **{f"p_{name}": score for name, score in zip(names, scores)},
        }
        for record, index, scores in zip(
            records, predicted, probabilities.tolist()
        )
    ]


@torch.no_grad()
def evaluate(network, loader, transform, loss_function, device, amp, names):
    """Return validation metrics and class probabilities."""

    network.eval()
    labels, scores = [], []
    total = torch.zeros((), device=device)

    for images, targets in loader:
        images = transform(images.to(device, non_blocking=True), split="val")
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = network(images)
            loss = loss_function(logits, targets)

        labels.append(targets)
        scores.append(logits.float().softmax(1))
        total += loss * len(targets)

    labels = torch.cat(labels).cpu().numpy()
    probabilities = torch.cat(scores).cpu()
    loss = total.item() / len(labels)

    if len(labels) != len(loader.dataset) or not math.isfinite(loss):
        raise RuntimeError("Invalid validation pass")

    matrix = confusion_matrix(
        labels, probabilities.argmax(1).numpy(), len(names)
    )
    metrics = {
        "val_loss": loss,
        "val_macro_f1": float(macro_f1(matrix)),
        "val_accuracy": float(matrix.trace() / matrix.sum()),
        **{
            f"f1_{name}": float(value)
            for name, value in zip(names, class_f1(matrix))
        },
    }

    return metrics, probabilities


def train(config, output_dir=None, stop_after=None):
    """Train one configuration, or resume it from its last epoch."""

    validate_training_config(config)

    if config["experiment"]["task"] != SPECIES_TASK:
        raise ValueError("Expected a species configuration")

    name = config["experiment"]["id"]

    if not re.fullmatch(r"EXP-\d{3}", name):
        raise ValueError(f"Invalid experiment name: {name}")

    seed = config["experiment"]["seed"]
    names = config["dataset"]["class_names"]
    settings = config["training"]
    plateau = config["scheduler"]
    stopping = config["early_stopping"]
    boundary = settings["feature_extraction"]["epochs"]
    limit = settings["max_epochs"]
    amp = settings["mixed_precision"]

    if amp and settings["amp_dtype"] != "float16":
        raise ValueError("Expected FP16 mixed precision")

    root = Path(output_dir or config["logging"]["output_dir"]) / name
    root.mkdir(parents=True, exist_ok=True)
    last = root / "last.pt"

    with (root / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"{name} is already running") from error

        if not last.exists() and any(
            (root / item).exists()
            for item in ("best.pt", "metrics.csv", "summary.json")
        ):
            raise FileExistsError("Existing results without last.pt")

        torch.set_num_threads(1)
        configure_reproducibility(seed, config["experiment"]["deterministic"])

        if settings["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        device = torch.device(settings["device"])

        if device.type == "cuda":
            device = torch.device("cuda:0")
            print(torch.cuda.get_device_name(0), "| torch", torch.__version__)

        training, validation = create_training_loaders(config)
        digests = cache_digests(config)
        records = validation.dataset.read_records()

        print(name, "| seed", seed, "| class weights",
              config["loss"]["class_weights"])
        print("Train", training.dataset.class_counts)
        print("Validation", validation.dataset.class_counts)

        saved = None

        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=True)

            if (
                saved["schema"] != 1
                or saved["config"] != config
                or saved["cache"] != digests
            ):
                raise ValueError("Configuration or cache changed")

        atomic(
            root / "config.json",
            lambda path: path.write_text(json.dumps(config, indent=2)),
        )

        network = build_model(config, pretrained=saved is None).to(device)
        transform = BatchImageTransform(
            config["augmentation"], **config["normalization"]
        ).to(device)
        generator = create_augmentation_generator(seed, device)
        weights = None

        if config["loss"]["class_weights"] is not None:
            weights = torch.tensor(
                inverse_sqrt_frequency_weights(
                    training.dataset.labels, len(names)
                ),
                dtype=torch.float32,
                device=device,
            )

        loss_function = torch.nn.CrossEntropyLoss(
            weight=weights,
            label_smoothing=config["loss"]["label_smoothing"],
        )
        scaler = torch.amp.GradScaler(
            device.type, init_scale=128.0, enabled=amp
        )

        history, best, anchor, stale = [], None, None, 0
        current, done = None, False

        def setup(stage):
            network.set_stage(stage)
            optimizer = build_optimizer(network, config)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=plateau["factor"],
                patience=plateau["patience"], min_lr=plateau["min_lr"],
            )

            return optimizer, scheduler

        def publish():
            atomic(root / "best.pt", lambda path: torch.save(best, path))
            atomic(root / "metrics.csv", lambda path: write_csv(path, history))
            atomic(
                root / "val_predictions.csv",
                lambda path: write_csv(path, prediction_rows(
                    records, names, best["probabilities"]
                )),
            )
            summary = {
                "best_epoch": best["epoch"],
                "best_val_macro_f1": best["macro_f1"],
                "completed_epochs": len(history),
                "finished": done,
                "last": history[-1],
            }
            atomic(
                root / "summary.json",
                lambda path: path.write_text(json.dumps(summary, indent=2)),
            )

        if saved is not None:
            network.load_state_dict(saved["model"])
            history, best, done = (
                saved["history"], saved["best"], saved["done"]
            )
            anchor, stale = saved["anchor"], saved["stale"]
            current = saved["stage"]
            optimizer, scheduler = setup(current)
            optimizer.load_state_dict(saved["optimizer"])
            validate_optimizer_groups(network, optimizer)
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            publish()
            print("Restored epoch", len(history),
                  "| best macro F1", best["macro_f1"])

            if done:
                print(name, "already completed")
                return

            restore_rng_state(saved["rng"], generator)
            del saved

        with SummaryWriter(
            str(root / "tensorboard"), purge_step=len(history) + 1
        ) as writer:
            for epoch in range(len(history), limit):
                start = time.monotonic()
                stage = stage_for(epoch, boundary)

                if current != stage:
                    optimizer, scheduler = setup(stage)
                    current = stage
                    anchor, stale = None, 0

                network.train()
                set_training_epoch(training, epoch)
                rates = [group["lr"] for group in optimizer.param_groups]
                print(f"Epoch {epoch + 1}/{limit} | {stage} | LR {rates}")
                total, seen = torch.zeros((), device=device), 0

                for step, (images, targets) in enumerate(training, 1):
                    images = transform(
                        images.to(device, non_blocking=True),
                        split="train", generator=generator,
                    )
                    targets = targets.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)

                    with torch.autocast(
                        device.type, dtype=torch.float16, enabled=amp
                    ):
                        loss = loss_function(network(images), targets)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        network.parameters(), settings["gradient_clip_norm"]
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    total += loss.detach() * len(targets)
                    seen += len(targets)

                    if (
                        step % config["logging"]["log_interval"] == 0
                        or step == len(training)
                    ):
                        average = total.item() / seen

                        if not math.isfinite(average):
                            raise FloatingPointError("Non-finite loss")

                        speed = seen / (time.monotonic() - start)
                        print(f"  {step}/{len(training)} | "
                              f"loss {average:.5f} | {speed:.0f} img/s")

                if seen != len(training.dataset):
                    raise RuntimeError("Incomplete training epoch")

                metrics, probabilities = evaluate(
                    network, validation, transform, loss_function,
                    device, amp, names,
                )
                score = metrics["val_macro_f1"]
                scheduler.step(score)

                if best is None or score > best["macro_f1"]:
                    best = {
                        "epoch": epoch + 1,
                        "stage": stage,
                        "macro_f1": score,
                        "config": config,
                        "probabilities": probabilities,
                        "model": {
                            key: value.detach().cpu().clone()
                            for key, value in network.state_dict().items()
                        },
                    }

                if stopping["enabled"] and (
                    epoch >= boundary
                    or not stopping["start_after_feature_extraction"]
                ):
                    anchor, stale = update_stop(
                        score, anchor, stale, stopping["min_delta"]
                    )

                done = epoch + 1 >= limit or (
                    stopping["enabled"] and stale >= stopping["patience"]
                )
                history.append({
                    "epoch": epoch + 1,
                    "stage": stage,
                    "train_loss": average,
                    "lr_backbone": rates[0] if len(rates) > 1 else 0.0,
                    "lr_classifier": rates[-1],
                    **metrics,
                    "seconds": round(time.monotonic() - start, 2),
                })
                state = {
                    "schema": 1,
                    "config": config,
                    "cache": digests,
                    "history": history,
                    "best": best,
                    "done": done,
                    "stage": stage,
                    "anchor": anchor,
                    "stale": stale,
                    "model": network.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng": capture_rng_state(generator),
                }
                atomic(last, lambda path: torch.save(state, path))
                publish()

                for key, value in history[-1].items():
                    if key not in ("stage", "epoch"):
                        writer.add_scalar(key, value, epoch + 1)

                writer.flush()
                print(f"Saved epoch {epoch + 1} | macro F1 {score:.4f} | "
                      f"accuracy {metrics['val_accuracy']:.4f} | "
                      f"best {best['macro_f1']:.4f} (epoch {best['epoch']}) | "
                      f"{history[-1]['seconds']:.0f} s")

                if done:
                    break

                if stop_after is not None and epoch + 1 >= stop_after:
                    print(f"{name} PAUSED after epoch {epoch + 1}")
                    return

    print(f"{name} COMPLETE | best epoch {best['epoch']} | "
          f"macro F1 {best['macro_f1']:.4f}")


def main():
    arguments = parse_arguments()
    config = load_training_config(arguments.config)

    if arguments.seed is not None:
        config["experiment"]["seed"] = arguments.seed

    train(config, arguments.output_dir, arguments.stop_after)


if __name__ == "__main__":
    main()
