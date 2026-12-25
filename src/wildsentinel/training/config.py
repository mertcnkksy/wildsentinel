"""Training configuration loading and validation."""

import json
import math

from pathlib import Path


EMPTY_FRAME_TASK = "empty_frame_classification"
SPECIES_TASK = "species_classification"

MONITORS = {
    EMPTY_FRAME_TASK: "val_average_precision",
    SPECIES_TASK: "val_macro_f1",
}

ARCHITECTURES = {
    EMPTY_FRAME_TASK: ("mobilenet_v3_small",),
    SPECIES_TASK: ("mobilenet_v3_small", "mobilenet_v3_large"),
}


def _positive_int(value, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _nonnegative_int(value, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _number(value, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _positive_number(value, name: str) -> None:
    _number(value, name)

    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _probability(value, name: str) -> None:
    _number(value, name)

    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _boolean(value, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")


def _text(value, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _validate_species_classes(dataset: dict) -> None:
    names = dataset.get("class_names")

    if (
        not isinstance(names, list)
        or len(names) != dataset["num_classes"]
        or not all(isinstance(name, str) and name for name in names)
        or len(names) != len(set(names))
    ):
        raise ValueError("Invalid class names")

    if names[0] != "empty" or len(names) < 3:
        raise ValueError("Expected the empty class followed by species")


def validate_training_config(config: dict) -> None:
    """Validate an empty-frame or species classification configuration."""

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary")

    sections = (
        "experiment",
        "dataset",
        "model",
        "normalization",
        "augmentation",
        "dataloader",
        "training",
        "optimizer",
        "loss",
        "scheduler",
        "early_stopping",
        "evaluation",
        "checkpoint",
        "logging",
    )

    for section in sections:
        if not isinstance(config.get(section), dict):
            raise ValueError(
                f"Missing or invalid section: {section}"
            )

    experiment = config["experiment"]
    dataset = config["dataset"]
    model = config["model"]
    normalization = config["normalization"]
    augmentation = config["augmentation"]
    loader = config["dataloader"]
    training = config["training"]
    optimizer = config["optimizer"]
    loss = config["loss"]
    scheduler = config["scheduler"]
    stopping = config["early_stopping"]
    evaluation = config["evaluation"]
    checkpoint = config["checkpoint"]
    logging = config["logging"]

    # Experiment

    _text(experiment.get("id"), "experiment.id")
    _text(experiment.get("name"), "experiment.name")
    _nonnegative_int(experiment.get("seed"), "seed")
    _boolean(experiment.get("deterministic"), "deterministic")

    task = experiment.get("task")

    if task not in MONITORS:
        raise ValueError("Unsupported training task")

    # Dataset

    _text(dataset.get("cache_dir"), "cache_dir")

    for key in ("width", "height", "channels", "num_classes"):
        _positive_int(dataset.get(key), f"dataset.{key}")

    if dataset["channels"] != 3:
        raise ValueError("RGB input requires three channels")

    if task == SPECIES_TASK:
        _validate_species_classes(dataset)
    else:
        if dataset["num_classes"] != 2:
            raise ValueError("Expected binary classification")

        if dataset.get("class_names") != ["empty", "animal"]:
            raise ValueError("Invalid class ordering")

        if (
            type(dataset.get("positive_class")) is not int
            or dataset["positive_class"] != 1
        ):
            raise ValueError("Animal must be the positive class")

    expected_splits = {
        "train_split": "train",
        "validation_split": "val",
        "test_split": "test",
    }

    for key, expected in expected_splits.items():
        if dataset.get(key) != expected:
            raise ValueError(f"Invalid split: {key}")

    # Model

    if model.get("architecture") not in ARCHITECTURES[task]:
        raise ValueError("Unsupported model architecture")

    if model.get("weights") != "IMAGENET1K_V1":
        raise ValueError("Unsupported pretrained weights")

    _positive_int(model.get("num_classes"), "model.num_classes")

    if model["num_classes"] != dataset["num_classes"]:
        raise ValueError("Model and dataset class mismatch")

    _probability(model.get("dropout"), "dropout")

    if model["dropout"] >= 1:
        raise ValueError("Dropout must be below 1")

    # Normalization

    for key in ("mean", "std"):
        values = normalization.get(key)

        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(
                f"Normalization {key} must contain three values"
            )

        for value in values:
            if key == "std":
                _positive_number(value, "normalization.std")
            else:
                _number(value, "normalization.mean")

    # Augmentation

    _boolean(augmentation.get("enabled"), "augmentation.enabled")

    _probability(
        augmentation.get("horizontal_flip_probability"),
        "horizontal_flip_probability",
    )

    for key in ("brightness", "contrast", "saturation"):
        value = augmentation.get(key)
        _number(value, key)

        if value < 0:
            raise ValueError(f"{key} cannot be negative")

    # DataLoader

    _positive_int(loader.get("batch_size"), "batch_size")
    _nonnegative_int(loader.get("num_workers"), "num_workers")
    _positive_int(loader.get("prefetch_factor"), "prefetch_factor")

    for key in (
        "pin_memory",
        "persistent_workers",
        "shuffle_train",
        "drop_last",
    ):
        _boolean(loader.get(key), key)

    if loader["num_workers"] == 0 and loader["persistent_workers"]:
        raise ValueError(
            "Persistent workers require num_workers > 0"
        )

    # Training

    if training.get("device") not in ("cuda", "cpu"):
        raise ValueError("Unsupported training device")

    _boolean(training.get("mixed_precision"), "mixed_precision")

    if training.get("amp_dtype") not in ("float16", "bfloat16"):
        raise ValueError("Unsupported AMP dtype")

    if (
        training["device"] == "cpu"
        and training["mixed_precision"]
        and training["amp_dtype"] == "float16"
    ):
        raise ValueError("CPU FP16 is unsupported by this pipeline")

    _positive_int(training.get("max_epochs"), "max_epochs")

    _positive_number(
        training.get("gradient_clip_norm"),
        "gradient_clip_norm",
    )

    stage1 = training.get("feature_extraction")
    stage2 = training.get("fine_tuning")

    if not isinstance(stage1, dict) or not isinstance(stage2, dict):
        raise ValueError("Training stages are missing")

    _positive_int(stage1.get("epochs"), "feature_extraction.epochs")
    _positive_int(stage2.get("epochs"), "fine_tuning.epochs")

    if stage1["epochs"] + stage2["epochs"] != training["max_epochs"]:
        raise ValueError("Training stage epoch mismatch")

    for key in (
        "freeze_backbone",
        "freeze_batch_norm",
        "train_last_layer_only",
    ):
        if stage1.get(key) is not True:
            raise ValueError(f"Invalid feature extraction setting: {key}")

    for key in ("freeze_backbone", "freeze_batch_norm"):
        if stage2.get(key) is not False:
            raise ValueError(f"Invalid fine-tuning setting: {key}")

    _positive_number(
        stage1.get("learning_rate"),
        "feature_extraction.learning_rate",
    )

    for key in (
        "backbone_learning_rate",
        "classifier_learning_rate",
    ):
        _positive_number(stage2.get(key), key)

    # Optimizer

    if optimizer.get("name") != "adamw":
        raise ValueError("Unsupported optimizer")

    _number(optimizer.get("weight_decay"), "weight_decay")

    if optimizer["weight_decay"] < 0:
        raise ValueError("Weight decay cannot be negative")

    _positive_number(optimizer.get("eps"), "optimizer.eps")

    betas = optimizer.get("betas")

    if not isinstance(betas, list) or len(betas) != 2:
        raise ValueError("AdamW requires two beta values")

    for beta in betas:
        _number(beta, "beta")

        if not 0 <= beta < 1:
            raise ValueError("Invalid AdamW beta")

    # Loss

    if loss.get("name") != "cross_entropy":
        raise ValueError("Unsupported loss function")

    _probability(
        loss.get("label_smoothing"),
        "label_smoothing",
    )

    weights = loss.get("class_weights")

    if task == SPECIES_TASK:
        if weights not in (None, "inverse_sqrt_frequency"):
            raise ValueError("Unsupported class weights")

    elif weights is not None:
        if not isinstance(weights, list) or len(weights) != 2:
            raise ValueError("Expected two class weights")

        for weight in weights:
            _positive_number(weight, "class_weight")

    # Evaluation

    if task == SPECIES_TASK:
        required_metric = "macro_f1"

        supported_metrics = {
            "accuracy",
            "macro_f1",
            "per_class_f1",
            "confusion_matrix",
        }

    else:
        required_metric = "average_precision"

        _probability(
            evaluation.get("decision_threshold"),
            "decision_threshold",
        )

        supported_metrics = {
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "average_precision",
            "roc_auc",
            "balanced_accuracy",
            "confusion_matrix",
        }

    metrics = evaluation.get("metrics")

    if not isinstance(metrics, list) or not metrics:
        raise ValueError("Evaluation metrics are missing")

    if not all(
        isinstance(metric, str) and metric in supported_metrics
        for metric in metrics
    ):
        raise ValueError("Unsupported evaluation metric")

    if len(metrics) != len(set(metrics)):
        raise ValueError("Duplicate evaluation metrics")

    if required_metric not in metrics:
        raise ValueError(f"Required metric is missing: {required_metric}")

    # Scheduler and checkpoint selection

    for section in (scheduler, stopping, checkpoint):
        if section.get("monitor") != MONITORS[task]:
            raise ValueError("Invalid monitoring metric")

        if section.get("mode") != "max":
            raise ValueError("The monitored metric must be maximized")

    if scheduler.get("name") != "reduce_on_plateau":
        raise ValueError("Unsupported scheduler")

    _number(scheduler.get("factor"), "scheduler.factor")

    if not 0 < scheduler["factor"] < 1:
        raise ValueError("Invalid scheduler factor")

    _nonnegative_int(scheduler.get("patience"), "scheduler.patience")
    _positive_number(scheduler.get("min_lr"), "scheduler.min_lr")

    if scheduler["min_lr"] > min(
        stage1["learning_rate"],
        stage2["backbone_learning_rate"],
        stage2["classifier_learning_rate"],
    ):
        raise ValueError("Minimum LR exceeds initial learning rate")

    # Early stopping

    _boolean(stopping.get("enabled"), "early_stopping.enabled")

    _boolean(
        stopping.get("start_after_feature_extraction"),
        "start_after_feature_extraction",
    )

    _positive_int(stopping.get("patience"), "early_stopping.patience")
    _number(stopping.get("min_delta"), "min_delta")

    if stopping["min_delta"] < 0:
        raise ValueError("min_delta cannot be negative")

    # Checkpoints and logging

    for key in ("save_best", "save_last", "resume"):
        _boolean(checkpoint.get(key), key)

    if checkpoint["resume"] and not checkpoint["save_last"]:
        raise ValueError("Resume requires last checkpoint saving")

    _text(logging.get("output_dir"), "logging.output_dir")
    _positive_int(logging.get("log_interval"), "log_interval")

    for key in ("tensorboard", "save_csv", "save_json"):
        _boolean(logging.get(key), key)


def load_training_config(path: str | Path) -> dict:
    """Load and validate a training configuration."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as file:
        config = json.load(file)

    validate_training_config(config)

    return config
