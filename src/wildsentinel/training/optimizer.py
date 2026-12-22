"""AdamW optimizer construction for WildSentinel training."""

import math

from torch.optim import AdamW

from wildsentinel.training.config import validate_training_config
from wildsentinel.training.model import EmptyFrameClassifier


def validate_optimizer_groups(
    model: EmptyFrameClassifier,
    optimizer: AdamW,
) -> None:
    """Verify optimizer coverage and parameter group membership."""

    if not isinstance(model, EmptyFrameClassifier):
        raise TypeError("Expected an EmptyFrameClassifier")

    if not isinstance(optimizer, AdamW):
        raise TypeError("Expected an AdamW optimizer")

    expected_groups = model.optimizer_groups()

    if len(optimizer.param_groups) != len(expected_groups):
        raise ValueError("Optimizer group count mismatch")

    seen = set()

    for actual, expected in zip(
        optimizer.param_groups,
        expected_groups,
    ):
        if actual.get("name") != expected["name"]:
            raise ValueError("Optimizer group name mismatch")

        actual_ids = [
            id(parameter)
            for parameter in actual["params"]
        ]

        expected_ids = [
            id(parameter)
            for parameter in expected["params"]
        ]

        if actual_ids != expected_ids:
            raise ValueError(
                "Optimizer parameter membership or order mismatch"
            )

        if not actual_ids:
            raise ValueError("Empty optimizer group")

        learning_rate = actual["lr"]

        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("Invalid optimizer learning rate")

        for parameter in actual["params"]:
            if not parameter.requires_grad:
                raise ValueError(
                    "Frozen parameter in optimizer"
                )

            identity = id(parameter)

            if identity in seen:
                raise ValueError(
                    "Duplicate optimizer parameter"
                )

            seen.add(identity)

    trainable = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    if seen != trainable:
        raise ValueError(
            "Optimizer does not cover all trainable parameters"
        )


def build_optimizer(
    model: EmptyFrameClassifier,
    config: dict,
) -> AdamW:
    """Create a fresh AdamW optimizer for the active stage."""

    if not isinstance(model, EmptyFrameClassifier):
        raise TypeError("Expected an EmptyFrameClassifier")

    validate_training_config(config)

    settings = config["optimizer"]

    if settings["name"] != "adamw":
        raise ValueError("Unsupported optimizer")

    if model.training_config != config["training"]:
        raise ValueError(
            "Model and training configuration mismatch"
        )

    groups = model.optimizer_groups()

    optimizer = AdamW(
        groups,
        weight_decay=settings["weight_decay"],
        betas=tuple(settings["betas"]),
        eps=settings["eps"],
    )

    validate_optimizer_groups(model, optimizer)

    return optimizer


def optimizer_summary(
    model: EmptyFrameClassifier,
    optimizer: AdamW,
) -> dict:
    """Return optimizer information for logging and diagnostics."""

    validate_optimizer_groups(model, optimizer)

    groups = []
    total = 0

    for group in optimizer.param_groups:
        count = sum(
            parameter.numel()
            for parameter in group["params"]
        )

        total += count

        groups.append({
            "name": group["name"],
            "learning_rate": group["lr"],
            "weight_decay": group["weight_decay"],
            "betas": list(group["betas"]),
            "eps": group["eps"],
            "parameter_tensors": len(group["params"]),
            "parameters": count,
        })

    return {
        "optimizer": type(optimizer).__name__,
        "stage": model.stage,
        "group_count": len(groups),
        "total_parameters": total,
        "state_entries": len(optimizer.state),
        "groups": groups,
    }
