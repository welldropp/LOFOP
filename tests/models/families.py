"""One small, randomly initialised model of every family, and data to run it on.

Nothing is downloaded. ``test_capabilities.py`` runs the claims of
:data:`lofop.capabilities.FAMILIES` on these models and ``test_pipelines.py``
the whole path from training to a reloaded export.
"""

import importlib.util

import pytest

from lofop import LOFOP, Detector
from lofop.data.synthetic import generate_shapes_dataset, generate_text_dataset

SIZE = 64


def _native(name, **options):
    def build(_):
        return Detector(name, num_classes=2, image_size=SIZE, device="cpu", **options)
    return build


def _rtdetr(_):
    import torch
    from test_adapter_training import rtdetr_adapter

    model = rtdetr_adapter(("box", "disc"))
    with torch.no_grad():  # distinct scores: untrained queries tie, and ties sort at random
        for parameter in model.hf_model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.1)
    return model


def _dfine(_):
    from test_dfine_deim import adapter

    return adapter("dfine-n", "dfine")


def _rfdetr(segment=False):
    def build(_):
        rfdetr = pytest.importorskip("rfdetr")
        name = "RFDETRSegNano" if segment else "RFDETRNano"
        # 24 px per window and patch in the segmentation model, 32 in the others.
        network = getattr(rfdetr, name)(pretrain_weights=None, num_classes=2, dec_layers=1,
                                        resolution=72 if segment else SIZE, device="cpu")
        return LOFOP(f"rfdetr-{'seg-' if segment else ''}nano", rf_model=network, device="cpu")
    return build


def _grounding_dino(root):
    from test_grounding_dino import write_tiny_grounding_dino

    return LOFOP("grounding-dino-tiny", weights=write_tiny_grounding_dino(root), device="cpu",
                 text_prompts=["box", "disc"])


def _lofop_ocr(_):
    return LOFOP("lofop-ocr-n", device="cpu")


def _ppocr(_):
    pytest.importorskip("rapidocr_onnxruntime")
    return LOFOP("rapidocr")


def _doctr(_):
    if importlib.util.find_spec("doctr") is None:
        pytest.skip("python-doctr is not installed")
    return LOFOP("doctr-mobile", pretrained=False, device="cpu")


def _trocr(_):
    from test_ocr_adapters import tiny_trocr

    network, processor = tiny_trocr()
    return LOFOP("trocr-small", hf_model=network, processor=processor, device="cpu")


#: Family name -> builder of its model, given an empty folder.
BUILDERS = {
    "LOFOP": _native("lofop-n"), "LF-DETR": _native("lf-detr-n"), "RT-DETR": _rtdetr,
    "D-FINE": _dfine, "RF-DETR": _rfdetr(), "Grounding DINO": _grounding_dino,
    "LOFOP-OCR": _lofop_ocr, "PP-OCR": _ppocr, "docTR": _doctr, "TrOCR": _trocr,
}
#: The segmentation and pose members of the families, which have more outputs.
TASK_BUILDERS = {
    "lofop-seg": _native("lofop-seg"), "lofop-pos": _native("lofop-pos", num_keypoints=3),
    "lf-detr-seg": _native("lf-detr-seg"), "rfdetr-seg-nano": _rfdetr(segment=True),
}


def reads_text(family):
    return family in ("LOFOP-OCR", "PP-OCR", "docTR", "TrOCR")


def write_data(root, family, images, seed=0, size=None):
    """A tiny dataset the family can train or be scored on."""
    if reads_text(family):
        return generate_text_dataset(root, num_images=images, image_size=size or 128, seed=seed)
    data = generate_shapes_dataset(root, num_images=images, image_size=size or SIZE, seed=seed)
    for sample in data.samples:
        for box in sample.annotations:
            x1, y1, x2, y2 = box.bbox
            box.segmentation = [[x1, y1, x2, y1, x2, y2, x1, y2]]
            if family == "lofop-pos":
                box.keypoints = [(x1, y1, 2), (x2, y2, 2), (0.0, 0.0, 0)]
    return data
