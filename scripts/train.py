"""Train a WildSentinel classifier from a configuration file.

Run from the repository root with PYTHONPATH=src:. The training
procedure is identical to scripts/train_exp001.py.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def atomic(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def stage_for(epoch, boundary):
    return "feature_extraction" if epoch < boundary else "fine_tuning"


def update_stop(score, anchor, stale, delta):
    if anchor is None or score > anchor + delta:
        return score, 0
    return anchor, stale + 1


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


def main():
    arguments = parse_arguments()
    import torch
    from sklearn.metrics import (average_precision_score, confusion_matrix,
                                 roc_auc_score)
    from torch.utils.tensorboard import SummaryWriter
    from wildsentinel.training.config import validate_training_config
    from wildsentinel.training.augmentation import BatchImageTransform
    from wildsentinel.training.dataloader import create_training_loaders, set_training_epoch
    from wildsentinel.training.model import build_model
    from wildsentinel.training.optimizer import build_optimizer, validate_optimizer_groups
    from wildsentinel.training.reproducibility import (
        configure_reproducibility, create_augmentation_generator,
        capture_rng_state, restore_rng_state,
    )

    cfg = json.loads(arguments.config.read_text(encoding="utf-8"))
    if arguments.seed is not None:
        cfg["experiment"]["seed"] = arguments.seed
    validate_training_config(cfg)
    t = cfg["training"]
    stop, sched = cfg["early_stopping"], cfg["scheduler"]
    seed = cfg["experiment"]["seed"]
    name = cfg["experiment"]["id"]
    boundary = t["feature_extraction"]["epochs"]
    limit = t["max_epochs"]
    if not (re.fullmatch(r"EXP-\d{3}", name)
            and cfg["dataset"]["class_names"] == ["empty", "animal"]
            and cfg["dataset"]["positive_class"] == 1
            and t["device"] == "cuda" and t["mixed_precision"]
            and t["amp_dtype"] == "float16"
            and cfg["loss"]["name"] == "cross_entropy"
            and cfg["loss"]["class_weights"] is None
            and sched["monitor"] == stop["monitor"] == cfg["checkpoint"]["monitor"]
            == "val_average_precision"
            and sched["mode"] == stop["mode"] == cfg["checkpoint"]["mode"] == "max"
            and cfg["logging"]["output_dir"] == "data/experiments"
            and not cfg["dataloader"]["drop_last"]):
        raise ValueError(f"Unsupported settings in {arguments.config}")

    root = (arguments.output_dir or Path(cfg["logging"]["output_dir"])) / name
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".train.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{name} is already running")
    last = root / "last.pt"
    if not last.exists() and any((root / name).exists() for name in
                                 ("best.pt", "metrics.csv", "summary.json")):
        raise FileExistsError("Existing results without last.pt. Refusing to overwrite.")
    torch.set_num_threads(1)
    configure_reproducibility(seed, cfg["experiment"]["deterministic"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    print(name, "|", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    train, val = create_training_loaders(cfg)
    sizes = len(train.dataset), len(val.dataset)
    if sizes != (42000, 17251):
        raise ValueError(f"Unexpected train/val sizes {sizes}")
    print("Train / validation:", sizes)
    print("Input:", cfg["dataset"]["width"], "x", cfg["dataset"]["height"],
          "| seed", seed)
    cache = Path(cfg["dataset"]["cache_dir"])
    meta = {s: hashlib.sha256((cache / s / "metadata.json").read_bytes()).hexdigest()
            for s in ("train", "val")}
    saved = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    if saved is not None and (saved.get("schema") != 1 or saved["config"] != cfg
                              or saved["cache"] != meta):
        raise ValueError("Checkpoint configuration or cache metadata changed")
    atomic(root / "config.json", lambda p: p.write_text(json.dumps(cfg, indent=2)))
    net = build_model(cfg, pretrained=saved is None).to(device)
    aug = BatchImageTransform(cfg["augmentation"], **cfg["normalization"]).to(device)
    gen = create_augmentation_generator(seed, device)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=cfg["loss"]["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    threshold = cfg["evaluation"]["decision_threshold"]
    history, best, anchor, stale = [], None, None, 0
    current = None

    def setup(stage):
        net.set_stage(stage)
        opt = build_optimizer(net, cfg)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=sched["factor"], patience=sched["patience"],
            min_lr=sched["min_lr"])
        return opt, scheduler

    def publish():
        atomic(root / "best.pt", lambda p: torch.save(best, p))
        atomic(root / "metrics.csv", lambda p: write_csv(p, history))
        result = dict(best_epoch=best["epoch"], best_val_average_precision=best["ap"],
                      completed_epochs=len(history), finished=done, last=history[-1])
        atomic(root / "summary.json", lambda p: p.write_text(json.dumps(result, indent=2)))

    if saved is not None:
        net.load_state_dict(saved["model"])
        history, best, done = saved["history"], saved["best"], saved["done"]
        anchor, stale = saved["anchor"], saved["stale"]
        current = saved["stage"]
        opt, scheduler = setup(current)
        opt.load_state_dict(saved["optimizer"])
        validate_optimizer_groups(net, opt)
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        publish()
        print("Restored epoch", len(history), "| best AP", best["ap"])
        if done:
            print(name, "already completed")
            return

    @torch.no_grad()
    def evaluate():
        net.eval()
        targets, probs, losses = [], [], []
        for x, y in val:
            x = aug(x.to(device, non_blocking=True), split="val")
            with torch.autocast("cuda", dtype=torch.float16):
                z = net(x)
                loss = loss_fn(z, y.to(device, non_blocking=True))
            targets.append(y)
            probs.append(z.float().softmax(1)[:, 1])
            losses.append(loss * len(y))
        y = torch.cat(targets).numpy()
        p = torch.cat(probs).cpu().numpy()
        value = torch.stack(losses).sum().item() / len(y)
        if len(y) != sizes[1] or not math.isfinite(value):
            raise RuntimeError("Invalid validation pass")
        tn, fp, fn, tp = map(int, confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel())
        recall, specificity = tp / (tp + fn), tn / (tn + fp)
        return dict(val_loss=value, val_average_precision=float(average_precision_score(y, p)),
                    val_roc_auc=float(roc_auc_score(y, p)), val_accuracy=(tp + tn) / len(y),
                    val_precision=tp / max(1, tp + fp), val_recall=recall,
                    val_specificity=specificity, val_balanced_accuracy=(recall + specificity) / 2,
                    val_f1=2 * tp / (2 * tp + fp + fn), tn=tn, fp=fp, fn=fn, tp=tp)

    with SummaryWriter(str(root / "tensorboard"), purge_step=len(history)+1) as writer:
        if saved is not None:
            restore_rng_state(saved["rng"], gen)
            del saved
        for epoch in range(len(history), limit):
            start = time.monotonic()
            stage = stage_for(epoch, boundary)
            if current != stage:
                opt, scheduler = setup(stage)
                current = stage
                anchor, stale = None, 0
            net.train()
            set_training_epoch(train, epoch)
            head = net.classifier[3].weight
            def count():
                return int(opt.state.get(head, {}).get("step", 0))
            initial = count()
            rates = [g["lr"] for g in opt.param_groups]
            print(f"Epoch {epoch+1}/{limit} | {stage} | LR {rates}")
            total, n = torch.zeros((), device=device), 0
            for i, (x, y) in enumerate(train, 1):
                x = aug(x.to(device, non_blocking=True), split="train", generator=gen)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn(net(x), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), t["gradient_clip_norm"])
                scaler.step(opt)
                scaler.update()
                total += loss.detach() * len(y)
                n += len(y)
                if i % cfg["logging"]["log_interval"] == 0 or i == len(train):
                    avg = total.item() / n
                    if not math.isfinite(avg):
                        raise FloatingPointError("Non-finite training loss")
                    print(f"  {i}/{len(train)} | loss {avg:.5f} | {n/(time.monotonic()-start):.0f} img/s")
            updates = count() - initial
            if n != sizes[0] or not updates:
                raise RuntimeError("Incomplete training epoch")
            row = dict(epoch=epoch+1, stage=stage, train_loss=avg,
                       lr_backbone=rates[0] if len(rates)>1 else 0.0,
                       lr_classifier=rates[-1], skipped_steps=len(train)-updates, **evaluate())
            ap = row["val_average_precision"]
            scheduler.step(ap)
            if best is None or ap > best["ap"]:
                best = dict(epoch=epoch+1, stage=stage, ap=ap, config=cfg,
                            model={k: v.detach().cpu().clone() for k,v in net.state_dict().items()})
            if stop["enabled"] and (epoch >= boundary or not stop["start_after_feature_extraction"]):
                anchor, stale = update_stop(ap, anchor, stale, stop["min_delta"])
            done = epoch+1 >= limit or (stop["enabled"] and stale >= stop["patience"])
            row["seconds"] = round(time.monotonic()-start, 2)
            history.append(row)
            state = dict(schema=1, config=cfg, cache=meta, history=history, best=best,
                         done=done, stage=stage, anchor=anchor, stale=stale,
                         model=net.state_dict(), optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                         rng=capture_rng_state(gen))
            atomic(last, lambda p: torch.save(state, p))
            publish()
            for key, value in row.items():
                if key not in ("stage", "epoch"):
                    writer.add_scalar(key, value, epoch+1)
            writer.flush()
            print(f"Saved epoch {epoch+1} | val AP {ap:.5f} | recall {row['val_recall']:.4f} | "
                  f"F1 {row['val_f1']:.4f} | missed animals {row['fn']} | skipped {row['skipped_steps']}")
            if done:
                break
            if arguments.stop_after is not None and epoch+1 >= arguments.stop_after:
                print(f"{name} PAUSED after epoch {epoch+1}")
                return
    print(f"{name} COMPLETE | best epoch {best['epoch']} | val AP {best['ap']:.5f}")


if __name__ == "__main__":
    main()
