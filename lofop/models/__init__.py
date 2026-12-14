"""LOFOP model subsystem: the LOFOP-Detect family and its parts.

Requires PyTorch (part of ``pip install lofop``); the rest of
the framework stays importable without it. Importing this package registers
``backbone/RidgeNet``, ``backbone/RidgeNetV2``, ``backbone/SwiftNet``,
``backbone/SwiftNetV2``, ``neck/DeltaFusion``, ``neck/DeltaFusionV2``,
``head/ApexHead``, ``head/StencilHead``, ``head/VertexHead``,
``head/SlateHead``, ``model/LofopDetect``, ``model/LofopSegment``,
``model/LofopPose``, ``model/LofopQuery`` and the LF-DETR parts
``backbone/LumenNet``, ``neck/LumenEncoder``, ``head/LumenHead``,
``model/LFDETR`` and ``model/LofopDETRSegment``, the DINOv3 backbone
``backbone/LFBackV3`` (LF-BACKV3), and the label assigners
``assigner/DynamicTopKAssigner``, ``assigner/TaskAlignedAssigner`` and
``assigner/OneToOneAssigner``.
Design document: docs/lofop-detect.md.
"""

from lofop.core.exceptions import missing_dependency

try:
    import torch  # noqa: F401  (checked first so a missing extra gets a clear error)
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise missing_dependency("PyTorch", "models", feature="lofop.models") from exc

from lofop.models.assigner import DynamicTopKAssigner, OneToOneAssigner, TaskAlignedAssigner
from lofop.models.backbone import RidgeNet, RidgeNetV2, structured_widths
from lofop.models.blocks import (
    FusedMBConv,
    NeXtBlock,
    RepConv,
    fuse_conv_bn,
    fuse_modules,
    reparameterize,
)
from lofop.models.detector import LofopDetect
from lofop.models.head import ApexHead, HeadOutputs, OneToOneBranch
from lofop.models.lf_backv3 import LFBackV3
from lofop.models.lf_detr import LFDETR, LumenEncoder, LumenHead, LumenNet
from lofop.models.lf_detr_seg import LofopDETRSegment
from lofop.models.losses import (
    ciou_loss,
    dfl_loss,
    giou_loss,
    pairwise_iou,
    sigmoid_focal_loss,
)
from lofop.models.matcher import PivotMatcher
from lofop.models.mobile_backbone import (
    HardInvertedResidual,
    InvertedResidual,
    ShuffleUnit,
    SwiftNet,
    SwiftNetV2,
    channel_shuffle,
    shuffle_index,
)
from lofop.models.neck import DeltaFusion, DeltaFusionV2
from lofop.models.ocr_net import DBHead, LofopOCR, TextFPN, TextRecognizer
from lofop.models.pose_head import VertexHead
from lofop.models.poser import LofopPose
from lofop.models.query_detector import LofopQuery
from lofop.models.query_head import SlateHead
from lofop.models.seg_head import StencilHead
from lofop.models.segmenter import LofopSegment

__all__ = [
    "RidgeNet",
    "RidgeNetV2",
    "structured_widths",
    "SwiftNet",
    "SwiftNetV2",
    "InvertedResidual",
    "HardInvertedResidual",
    "ShuffleUnit",
    "channel_shuffle",
    "shuffle_index",
    "FusedMBConv",
    "NeXtBlock",
    "fuse_conv_bn",
    "fuse_modules",
    "RepConv",
    "reparameterize",
    "DeltaFusion",
    "DeltaFusionV2",
    "ApexHead",
    "HeadOutputs",
    "OneToOneBranch",
    "StencilHead",
    "VertexHead",
    "SlateHead",
    "LofopDetect",
    "LofopSegment",
    "LofopPose",
    "LofopQuery",
    "LofopOCR",
    "DBHead",
    "TextFPN",
    "TextRecognizer",
    "LFBackV3",
    "LFDETR",
    "LofopDETRSegment",
    "LumenNet",
    "LumenEncoder",
    "LumenHead",
    "DynamicTopKAssigner",
    "TaskAlignedAssigner",
    "OneToOneAssigner",
    "PivotMatcher",
    "sigmoid_focal_loss",
    "giou_loss",
    "ciou_loss",
    "dfl_loss",
    "pairwise_iou",
]
