"""LF-BACKV3: DINOv3 foundation backbones for the LOFOP detector.

:class:`LFBackV3` wraps Meta's DINOv3 vision models from Hugging Face
``transformers`` as a LOFOP backbone: it takes ``[0, 1]`` RGB images and
returns ``[C3, C4, C5]`` at strides 8/16/32, the contract every LOFOP neck
reads. Two families:

* **ConvNeXt** (``variant="convnext-tiny"``, the ``lf-backv3-t`` model): a
  pure-CNN DINOv3 distillation. Its stage 2/3/4 outputs are the pyramid
  directly; it exports like any CNN and suits edge runtimes.
* **ViT** (``variant="vit-small"``, the ``lf-backv3-s`` model): a ViT-S/16.
  It sees the image at one stride (16), so three of its layers are taken
  and turned into a pyramid -- the deepest upsampled to stride 8 by a
  transposed convolution, the middle kept at 16, the last pooled to 32.

**Licence.** The DINOv3 weights are Meta's, under the DINOv3 License, not
Apache-2.0. LOFOP does not ship them: ``pretrained=True`` downloads them from
the Hugging Face Hub, where each model page asks you to accept that licence
first. The first time a process loads DINOv3 weights -- from the Hub or
inside a LOFOP checkpoint trained from them -- LOFOP logs a one-time
"Built with DINOv3" notice. Models built on LF-BACKV3 are "Built with
DINOv3": follow the DINOv3 License for your use and for any distribution.

Images are normalized inside the backbone with the ImageNet mean and
standard deviation DINOv3 was trained with, so the input contract and the
exported graph match every other LOFOP detector.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from lofop.core.exceptions import LofopError, ModelError
from lofop.core.logging import get_logger
from lofop.registries import BACKBONES

logger = get_logger(__name__)

__all__ = ["LFBackV3", "DINOV3_VARIANTS", "DINOV3_NOTICE", "skip_pretrained"]

# variant -> (family, Hugging Face hub id, pyramid layer indices for ViT)
DINOV3_VARIANTS: dict[str, tuple[str, str]] = {
    "convnext-tiny": ("convnext", "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"),
    "convnext-small": ("convnext", "facebook/dinov3-convnext-small-pretrain-lvd1689m"),
    "vit-small": ("vit", "facebook/dinov3-vits16-pretrain-lvd1689m"),
    "vit-base": ("vit", "facebook/dinov3-vitb16-pretrain-lvd1689m"),
}

DINOV3_NOTICE = (
    "Built with DINOv3. LF-BACKV3 uses Meta's DINOv3 weights ({source}), which are "
    "licensed under the DINOv3 License, not Apache-2.0. Your use of them, and of "
    "any model trained from them, must follow that licence and its use "
    "restrictions, and products or models you distribute must carry the "
    "\"Built with DINOv3\" attribution. The licence is shown on each DINOv3 "
    "model page on the Hugging Face Hub; see NOTICE in the LOFOP distribution."
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_notice_shown = False
_skip_pretrained = False


def _show_notice(source: str) -> None:
    """Log the "Built with DINOv3" notice once per process."""
    global _notice_shown
    if not _notice_shown:
        _notice_shown = True
        logger.warning(DINOV3_NOTICE.format(source=source))


@contextlib.contextmanager
def skip_pretrained() -> Iterator[None]:
    """Build LF-BACKV3 backbones without downloading DINOv3 weights.

    Inside the block ``pretrained=True`` is ignored and the network starts
    from random weights. LOFOP uses it when the weights are about to be
    replaced anyway (rebuilding a saved checkpoint) or are not needed
    (counting parameters).
    """
    global _skip_pretrained
    previous, _skip_pretrained = _skip_pretrained, True
    try:
        yield
    finally:
        _skip_pretrained = previous


def _hf_classes(family: str) -> tuple[Any, Any]:
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - transformers is a dependency
        raise LofopError("LF-BACKV3 needs the transformers package") from exc
    prefix = "DINOv3ConvNext" if family == "convnext" else "DINOv3ViT"
    config_class = getattr(transformers, f"{prefix}Config", None)
    model_class = getattr(transformers, f"{prefix}Model", None)
    if config_class is None or model_class is None:
        raise LofopError(
            "LF-BACKV3 needs transformers 4.56 or newer (the first release with DINOv3): "
            'pip install -U "transformers>=4.56"',
            context={"installed": getattr(transformers, "__version__", "unknown")},
        )
    return config_class, model_class


def load_dinov3(source: str, family: str) -> nn.Module:
    """The pretrained DINOv3 model ``source`` from the Hugging Face Hub.

    Raises:
        LofopError: When the download fails -- most often because the
            licence on the model page has not been accepted, or the
            machine is not logged in to the Hub.
    """
    _, model_class = _hf_classes(family)
    try:
        return model_class.from_pretrained(source)
    except Exception as exc:
        raise LofopError(
            f"Could not load the DINOv3 weights {source}. They are gated: accept the "
            "DINOv3 License on the model's Hugging Face page, then log in on this "
            "machine (`hf auth login`, or set HF_TOKEN). To train from random "
            "weights instead, set `pretrained: false` on the backbone",
            context={"source": source, "error": f"{type(exc).__name__}: {exc}"},
        ) from exc


def _plain(value: Any) -> Any:
    """``value`` with every mapping a ``dict`` and every sequence a ``list``.

    Configs arrive as LOFOP :class:`~lofop.core.config.Config` objects;
    ``transformers`` needs plain data.
    """
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


@BACKBONES.register()
class LFBackV3(nn.Module):
    """DINOv3 backbone (ConvNeXt or ViT) returning ``[C3, C4, C5]``.

    Args:
        variant: ``"convnext-tiny"``, ``"convnext-small"``, ``"vit-small"`` or
            ``"vit-base"`` (see :data:`DINOV3_VARIANTS`).
        pretrained: Download Meta's DINOv3 weights for ``variant`` from the
            Hugging Face Hub (gated: accept the DINOv3 License there first).
            ``False`` starts from random weights.
        freeze_backbone: Keep the DINOv3 weights fixed and train only the
            neck, head and (ViT) pyramid adapters -- fast few-shot
            fine-tuning. The frozen network stays in eval mode.
        source: Another Hub id or local directory with DINOv3 weights of the
            same family, instead of the variant's.
        hf_config: The DINOv3 architecture as a ``transformers`` config
            dict. LOFOP records it in checkpoints so a saved model rebuilds
            offline; by default it is the variant's published architecture
            (from the downloaded weights, or ``transformers``' defaults).
        layers: ViT only -- the three transformer layers (1-based) whose
            outputs become C3, C4 and C5. Default: the last layer of each
            third of the network (4, 8, 12 for ViT-S/16).
        dinov3_weights: Set by LOFOP in checkpoints of models that started
            from Meta's weights, so rebuilding one shows the DINOv3 notice.

    ``out_channels`` gives the three output widths.
    """

    def __init__(
        self,
        variant: str = "convnext-tiny",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        source: str | None = None,
        hf_config: dict[str, Any] | None = None,
        layers: Sequence[int] | None = None,
        dinov3_weights: bool = False,
    ) -> None:
        super().__init__()
        if variant not in DINOV3_VARIANTS:
            raise ModelError("Unknown LF-BACKV3 variant",
                             context={"got": variant, "known": list(DINOV3_VARIANTS)})
        self.variant = variant
        self.family, default_source = DINOV3_VARIANTS[variant]
        self.source = source or default_source
        self.freeze_backbone = bool(freeze_backbone)
        config_class, model_class = _hf_classes(self.family)
        self.dinov3_weights = bool(dinov3_weights)
        if pretrained and not _skip_pretrained:
            self.model = load_dinov3(self.source, self.family)
            self.dinov3_weights = True
        else:
            config = config_class(**_plain(hf_config)) if hf_config else config_class()
            self.model = model_class(config)
        if self.dinov3_weights:
            _show_notice(self.source)
        config = self.model.config
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1),
                             persistent=False)
        if self.family == "convnext":
            sizes = list(config.hidden_sizes)
            self.out_channels = [sizes[1], sizes[2], sizes[3]]
            self.layers: tuple[int, ...] = ()
        else:
            depth = int(config.num_hidden_layers)
            chosen = tuple(layers) if layers else (depth // 3, 2 * depth // 3, depth)
            if len(chosen) != 3 or not all(1 <= i <= depth for i in chosen):
                raise ModelError("layers takes three transformer layers, 1-based",
                                 context={"got": list(chosen), "depth": depth})
            self.layers = chosen
            dim = int(config.hidden_size)
            self.prefix_tokens = 1 + int(getattr(config, "num_register_tokens", 0))
            self.patch_size = int(config.patch_size)
            # Simple pyramid on the stride-16 tokens: up to 8, keep 16, down to 32.
            self.up = nn.Sequential(
                nn.ConvTranspose2d(dim, dim // 2, kernel_size=2, stride=2),
                nn.BatchNorm2d(dim // 2), nn.SiLU(inplace=True),
            )
            self.down = nn.MaxPool2d(kernel_size=2, stride=2)
            self.out_channels = [dim // 2, dim, dim]
        if self.freeze_backbone:
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
            self.model.eval()

    def checkpoint_options(self) -> dict[str, Any]:
        """Constructor arguments that rebuild this backbone offline from a checkpoint."""
        return {
            "pretrained": False,
            "hf_config": self.model.config.to_dict(),
            "dinov3_weights": self.dinov3_weights,
        }

    def train(self, mode: bool = True) -> LFBackV3:
        super().train(mode)
        if self.freeze_backbone:
            self.model.eval()  # frozen weights: no stochastic depth, no dropout
        return self

    def forward(self, images: Tensor) -> list[Tensor]:
        pixels = (images - self.mean) / self.std
        if self.family == "convnext":
            hidden = self.model(pixel_values=pixels, output_hidden_states=True).hidden_states
            # hidden_states: the stem output, then one map per stage (1..4).
            return [hidden[-3], hidden[-2], hidden[-1]]
        batch, _, height, width = pixels.shape
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        hidden = self.model(pixel_values=pixels, output_hidden_states=True).hidden_states
        maps = []
        for layer in self.layers:
            tokens = self.model.norm(hidden[layer])[:, self.prefix_tokens:]
            maps.append(tokens.transpose(1, 2).reshape(batch, -1, grid_h, grid_w))
        return [self.up(maps[0]), maps[1], self.down(maps[2])]
