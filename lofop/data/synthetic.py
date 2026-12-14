"""Synthetic detection dataset generator.

Renders images containing brightly colored rectangles ("box" class) and
ellipses ("disc" class) on dark noisy backgrounds, with exact bounding boxes.
Useful for smoke-training detectors in CI, demos, and verifying that a
training pipeline can actually learn (a detector that cannot fit this data
is broken; one that can is at least wired correctly).
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw

from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample

_CLASSES = ("box", "disc")
_COLORS = [(232, 72, 61), (61, 133, 232), (72, 201, 91), (240, 180, 40)]


def generate_shapes_dataset(
    root: str | Path,
    *,
    num_images: int = 64,
    image_size: int = 128,
    max_objects: int = 3,
    seed: int = 0,
    name: str = "shapes",
) -> Dataset:
    """Write a shapes dataset to ``root`` and return its canonical form.

    Args:
        root: Output directory for the PNG images.
        num_images: Number of images to render.
        image_size: Square image side in pixels.
        max_objects: Maximum shapes per image (minimum is 1).
        seed: RNG seed; same seed reproduces the same dataset.
        name: Dataset name.
    """
    rng = random.Random(seed)
    image_root = Path(root)
    image_root.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(
        name=name,
        categories=[Category(i, cls) for i, cls in enumerate(_CLASSES)],
        image_root=image_root,
    )
    for index in range(num_images):
        image = Image.new("RGB", (image_size, image_size), (24, 24, 28))
        draw = ImageDraw.Draw(image)
        for _ in range(image_size // 8):  # background clutter that is not an object
            x, y = rng.randrange(image_size), rng.randrange(image_size)
            draw.point((x, y), fill=(rng.randrange(60), rng.randrange(60), rng.randrange(60)))
        sample = Sample(image=f"{index:05d}.png", width=image_size, height=image_size)
        for _ in range(rng.randint(1, max_objects)):
            side_w = rng.randint(image_size // 8, image_size // 3)
            side_h = rng.randint(image_size // 8, image_size // 3)
            x1 = rng.randint(0, image_size - side_w - 1)
            y1 = rng.randint(0, image_size - side_h - 1)
            x2, y2 = x1 + side_w, y1 + side_h
            class_id = rng.randrange(len(_CLASSES))
            color = rng.choice(_COLORS)
            if class_id == 0:
                draw.rectangle((x1, y1, x2, y2), fill=color)
            else:
                draw.ellipse((x1, y1, x2, y2), fill=color)
            sample.annotations.append(
                BoxAnnotation(bbox=(float(x1), float(y1), float(x2), float(y2)),
                              category_id=class_id)
            )
        image.save(image_root / sample.image)
        dataset.add_sample(sample)
    return dataset


_WORDS = (
    "LOFOP", "open", "source", "vision", "text", "model", "2026", "edge", "fast", "light",
    "read", "invoice", "total", "42", "OCR", "data", "train", "export", "page", "line",
)


def generate_text_dataset(
    root: str | Path,
    *,
    num_images: int = 32,
    image_size: int = 256,
    max_words: int = 4,
    font_size: tuple[int, int] = (18, 30),
    words: tuple[str, ...] | list[str] = _WORDS,
    seed: int = 0,
    name: str = "text",
) -> Dataset:
    """Write an OCR dataset of rendered words and return its canonical form.

    Each image holds up to ``max_words`` non-overlapping words in dark ink on a
    light, slightly noisy background. Every box has one category, ``text``,
    its transcription in ``attributes["text"]`` and its rectangle as a
    polygon, so it trains and scores LOFOP's OCR models end to end.
    """
    from PIL import ImageFont

    rng = random.Random(seed)
    image_root = Path(root)
    image_root.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(name=name, categories=[Category(0, "text")], image_root=image_root)
    for index in range(num_images):
        shade = rng.randint(215, 250)
        image = Image.new("RGB", (image_size, image_size), (shade, shade, shade - 5))
        draw = ImageDraw.Draw(image)
        for _ in range(image_size // 4):
            x, y = rng.randrange(image_size), rng.randrange(image_size)
            draw.point((x, y), fill=(shade - 40, shade - 40, shade - 40))
        sample = Sample(image=f"{index:05d}.png", width=image_size, height=image_size)
        taken: list[tuple[float, float, float, float]] = []
        for _ in range(rng.randint(1, max_words)):
            word = rng.choice(list(words))
            font = ImageFont.load_default(size=rng.randint(*font_size))
            left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
            width, height = right - left, bottom - top
            if width + 8 >= image_size or height + 8 >= image_size:
                continue
            for _attempt in range(20):
                x = rng.randint(4, image_size - width - 4)
                y = rng.randint(4, image_size - height - 4)
                box = (x - 2.0, y - 2.0, x + width + 2.0, y + height + 2.0)
                if all(box[2] < t[0] or box[0] > t[2] or box[3] < t[1] or box[1] > t[3]
                       for t in taken):
                    break
            else:
                continue
            ink = rng.randint(0, 70)
            draw.text((x - left, y - top), word, fill=(ink, ink, ink), font=font)
            taken.append(box)
            x1, y1, x2, y2 = box
            sample.annotations.append(BoxAnnotation(
                bbox=box, category_id=0, attributes={"text": word},
                segmentation=[[x1, y1, x2, y1, x2, y2, x1, y2]],
            ))
        image.save(image_root / sample.image)
        dataset.add_sample(sample)
    return dataset
