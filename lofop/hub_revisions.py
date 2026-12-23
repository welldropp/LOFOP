"""The exact version of each third-party Hugging Face model LOFOP opens.

A repository on the hub can change at any time; a commit id cannot. Loading
these commits gives everyone the files LOFOP was tested with, also when an
account behind one of the repositories is taken over. ``revision=`` opens
another version: ``LOFOP("rtdetr-l", revision="main")``.
"""

from __future__ import annotations

__all__ = ["HUB_REVISIONS", "hub_options"]

HUB_REVISIONS: dict[str, str] = {
    "IDEA-Research/grounding-dino-base": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "IDEA-Research/grounding-dino-tiny": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    "PekingU/rtdetr_r101vd": "666b771116612e6e54adfdcb31a1b326f7595fbf",
    "PekingU/rtdetr_r18vd": "ac77a11ff0170a41b771c03264987f8ce2b0d753",
    "PekingU/rtdetr_r34vd": "826c5207a5d14863c6dbfe2722a8f7971ac615f5",
    "PekingU/rtdetr_r50vd": "df939e661d8c52e80608d1ec566561aabd25a4e7",
    "PekingU/rtdetr_v2_r101vd": "2c5dbbd2d4d8c8814827a3b42737ba1afce3cf2a",
    "PekingU/rtdetr_v2_r18vd": "5650961749fa93567c0d46fc7f43ea4f9e914107",
    "PekingU/rtdetr_v2_r34vd": "5d60d8fb5eb2a3ee5575bf200ecbce4e2cfa420c",
    "PekingU/rtdetr_v2_r50vd": "282494075698cab9faa1096ae26856890030c817",
    "microsoft/trocr-base-printed": "93450be3f1ed40a930690d951ef3932687cc1892",
    "microsoft/trocr-small-printed": "04e994ab854b0089d4929f48c2b4dbe2ce78a340",
    "ustc-community/dfine-large-coco": "aa8f8211545e4cff5adf52ea512f9ac74a9824ec",
    "ustc-community/dfine-medium-coco": "4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829",
    "ustc-community/dfine-nano-coco": "066438d3d8f0da137a37b38fdf3368fd4afceced",
    "ustc-community/dfine-small-coco": "f79e65b5fbb33ceb9d3ebba042955d7410c608f8",
    "ustc-community/dfine-xlarge-coco": "ea4f6be7350bbe3c199ec6febc74168346cb5a68",
}


def hub_options(source: str, revision: str | None = None) -> dict[str, str]:
    """The ``from_pretrained`` keywords that select a version of ``source``.

    ``revision`` when given, else the tested commit of a model LOFOP names.
    Empty for your own weights (a folder or another hub id): they load as
    ``transformers`` loads them by default.
    """
    chosen = revision or HUB_REVISIONS.get(source)
    return {"revision": chosen} if chosen else {}
