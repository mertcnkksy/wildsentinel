"""Two-stage transfer learning model for WildSentinel."""

from copy import deepcopy

from torch import Tensor, nn
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

from wildsentinel.training.config import validate_training_config


FEATURE_EXTRACTION = "feature_extraction"
FINE_TUNING = "fine_tuning"

TRAINING_STAGES = (
    FEATURE_EXTRACTION,
    FINE_TUNING,
)


class EmptyFrameClassifier(nn.Module):
    """MobileNetV3 camera-trap classifier.

    The network size and the number of outputs follow the
    configuration. All classifiers use the same training stages.
    """

    def __init__(
        self,
        config: dict,
        *,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        validate_training_config(config)

        if type(pretrained) is not bool:
            raise TypeError("pretrained must be a boolean")

        model_config = config["model"]

        if model_config["architecture"] == "mobilenet_v3_small":
            constructor = mobilenet_v3_small
            pretrained_weights = MobileNet_V3_Small_Weights
        elif model_config["architecture"] == "mobilenet_v3_large":
            constructor = mobilenet_v3_large
            pretrained_weights = MobileNet_V3_Large_Weights
        else:
            raise ValueError("Unsupported model architecture")

        self.training_config = deepcopy(config["training"])

        self._validate_stage_configuration()

        weights = None

        if pretrained:
            if model_config["weights"] != "IMAGENET1K_V1":
                raise ValueError("Unsupported pretrained weights")

            weights = pretrained_weights.IMAGENET1K_V1

        network = constructor(
            weights=weights,
            dropout=model_config["dropout"],
        )

        self.features = network.features
        self.avgpool = network.avgpool
        self.classifier = network.classifier

        input_features = self.classifier[3].in_features

        self.classifier[3] = nn.Linear(
            input_features,
            model_config["num_classes"],
        )

        self._stage = FEATURE_EXTRACTION

        self.set_stage(FEATURE_EXTRACTION)

    def _validate_stage_configuration(self) -> None:
        """Reject configurations incompatible with this model."""

        first = self.training_config[FEATURE_EXTRACTION]
        second = self.training_config[FINE_TUNING]

        if not (
            first["freeze_backbone"] is True
            and first["freeze_batch_norm"] is True
            and first["train_last_layer_only"] is True
        ):
            raise ValueError(
                "Feature extraction requires a frozen backbone, "
                "frozen BatchNorm and last-layer-only training"
            )

        if (
            second["freeze_backbone"] is not False
            or second["freeze_batch_norm"] is not False
        ):
            raise ValueError(
                "Fine-tuning requires an unfrozen backbone "
                "and trainable BatchNorm"
            )

    @property
    def stage(self) -> str:
        """Return the active training stage."""

        return self._stage

    def set_stage(self, stage: str) -> None:
        """Configure trainable parameters and module behaviour."""

        if stage not in TRAINING_STAGES:
            raise ValueError(f"Invalid training stage: {stage}")

        self.zero_grad(set_to_none=True)

        if stage == FEATURE_EXTRACTION:
            self.requires_grad_(False)
            self.classifier[3].requires_grad_(True)

        else:
            self.requires_grad_(True)

        self._stage = stage

        self.train(self.training)

    def train(self, mode: bool = True):
        """Keep frozen feature statistics fixed during training."""

        if type(mode) is not bool:
            raise ValueError("Training mode must be a boolean")

        super().train(mode)

        if mode and self._stage == FEATURE_EXTRACTION:
            self.features.eval()

        return self

    def forward(self, images: Tensor) -> Tensor:
        """Return unnormalized logits for the configured classes."""

        features = self.features(images)

        features = self.avgpool(features)

        features = features.flatten(1)

        return self.classifier(features)

    def parameter_summary(self) -> dict:
        """Return parameter counts for the active stage."""

        total = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        backbone = sum(
            parameter.numel()
            for parameter in self.features.parameters()
        )

        classifier = sum(
            parameter.numel()
            for parameter in self.classifier.parameters()
        )

        last_layer = sum(
            parameter.numel()
            for parameter in self.classifier[3].parameters()
        )

        batch_norm = sum(
            isinstance(module, nn.BatchNorm2d)
            for module in self.modules()
        )

        return {
            "stage": self.stage,
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "backbone": backbone,
            "classifier": classifier,
            "last_layer": last_layer,
            "batch_norm_layers": batch_norm,
            "trainable_percent": 100.0 * trainable / total,
        }

    def optimizer_groups(self) -> list[dict]:
        """Build disjoint parameter groups for the active stage."""

        settings = self.training_config[self.stage]

        if self.stage == FEATURE_EXTRACTION:
            groups = [
                {
                    "name": "last_layer",
                    "params": list(
                        self.classifier[3].parameters()
                    ),
                    "lr": settings["learning_rate"],
                }
            ]

        else:
            groups = [
                {
                    "name": "backbone",
                    "params": list(
                        self.features.parameters()
                    ),
                    "lr": settings["backbone_learning_rate"],
                },
                {
                    "name": "classifier",
                    "params": list(
                        self.classifier.parameters()
                    ),
                    "lr": settings["classifier_learning_rate"],
                },
            ]

        parameters = [
            parameter
            for group in groups
            for parameter in group["params"]
        ]

        parameter_ids = [
            id(parameter)
            for parameter in parameters
        ]

        trainable_ids = {
            id(parameter)
            for parameter in self.parameters()
            if parameter.requires_grad
        }

        if len(parameter_ids) != len(set(parameter_ids)):
            raise RuntimeError(
                "Duplicate optimizer parameters"
            )

        if set(parameter_ids) != trainable_ids:
            raise RuntimeError(
                "Optimizer groups do not match trainable parameters"
            )

        return groups


def build_model(
    config: dict,
    *,
    pretrained: bool = True,
) -> EmptyFrameClassifier:
    """Create a classifier in the feature extraction stage."""

    return EmptyFrameClassifier(
        config,
        pretrained=pretrained,
    )
