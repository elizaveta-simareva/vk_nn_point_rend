"""Загрузка ImageNet-весов torchvision ResNet-101 в собственный ResNet."""
import torch
from torchvision.models import resnet101, ResNet101_Weights


def load_imagenet_weights(backbone):
    """Копирует веса torchvision ResNet-101 в нашу реализацию ResNet.

    Загружаются только stem и residual stages. Классификационная голова
    torchvision (fc) не используется.
    """
    source = resnet101(weights=ResNet101_Weights.DEFAULT)
    source_state = source.state_dict()
    target_state = backbone.state_dict()
    mapped = {}

    # Stem: conv1 + BatchNorm.
    mapped["stem.conv1.weight"] = source_state["conv1.weight"]
    for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        mapped[f"stem.conv1.norm.{suffix}"] = source_state[f"bn1.{suffix}"]

    # layer1..layer4 torchvision соответствуют res2..res5 в нашей модели.
    for stage_idx in range(1, 5):
        target_stage = f"res{stage_idx + 1}"
        source_stage = f"layer{stage_idx}"

        for block_idx in range(len(getattr(backbone, target_stage))):
            target_prefix = f"{target_stage}.{block_idx}"
            source_prefix = f"{source_stage}.{block_idx}"

            for conv_idx in (1, 2, 3):
                target_conv = f"{target_prefix}.conv{conv_idx}"
                source_conv = f"{source_prefix}.conv{conv_idx}"
                weight_key = f"{source_conv}.weight"
                if weight_key in source_state and f"{target_conv}.weight" in target_state:
                    mapped[f"{target_conv}.weight"] = source_state[weight_key]

                for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    source_key = f"{source_prefix}.bn{conv_idx}.{suffix}"
                    target_key = f"{target_conv}.norm.{suffix}"
                    if source_key in source_state and target_key in target_state:
                        mapped[target_key] = source_state[source_key]

            # В нашей реализации downsample называется shortcut.
            source_downsample = f"{source_prefix}.downsample"
            target_shortcut = f"{target_prefix}.shortcut"
            source_key = f"{source_downsample}.0.weight"
            target_key = f"{target_shortcut}.weight"
            if source_key in source_state and target_key in target_state:
                mapped[target_key] = source_state[source_key]

            for suffix in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                source_key = f"{source_downsample}.1.{suffix}"
                target_key = f"{target_shortcut}.norm.{suffix}"
                if source_key in source_state and target_key in target_state:
                    mapped[target_key] = source_state[source_key]

    # Проверяем, что совпали все параметры backbone, кроме служебных/неиспользуемых.
    missing = [key for key in target_state if key not in mapped]
    unexpected_shapes = [
        key for key, value in mapped.items()
        if key in target_state and value.shape != target_state[key].shape
    ]
    if unexpected_shapes:
        raise RuntimeError(f"Несовпадение форм pretrained-весов: {unexpected_shapes[:10]}")

    result = backbone.load_state_dict(mapped, strict=False)
    print(f"Загружены ImageNet-веса ResNet-101: {len(mapped)} тензоров.")
    if missing:
        print("Не загружены (проверь архитектуру):", missing[:10])
    if result.unexpected_keys:
        print("Лишние ключи:", result.unexpected_keys[:10])
    return backbone
