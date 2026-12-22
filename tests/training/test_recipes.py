"""Training recipes: augmentations, optimizer groups, stochastic depth, SDK wiring."""

import random

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from lofop import Detector  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.training import (  # noqa: E402
    DetectionTorchDataset,
    Trainer,
    attach_drop_path,
    parameter_groups,
    resolve_recipe,
)
from lofop.training.augment import copy_paste, mixup_targets, random_affine  # noqa: E402


def tiny_dataset(tmp_path, *, images=4, polygons=False, keypoints=False):
    root = tmp_path / "images"
    root.mkdir(exist_ok=True)
    names = ("left_eye", "right_eye", "nose") if keypoints else None
    dataset = Dataset("tiny", [Category(1, "thing", keypoint_names=names)], image_root=root)
    for i in range(images):
        Image.new("RGB", (32, 32), (i * 40 % 255, 100, 50)).save(root / f"{i}.png")
        ann = BoxAnnotation(bbox=(4.0, 4.0, 24.0, 24.0), category_id=1)
        if polygons:
            ann.segmentation = [[4.0, 4.0, 24.0, 4.0, 24.0, 24.0, 4.0, 24.0]]
        if keypoints:
            ann.keypoints = [(8.0, 8.0, 2), (20.0, 8.0, 2), (14.0, 14.0, 2)]
        dataset.add_sample(Sample(image=f"{i}.png", width=32, height=32, annotations=[ann]))
    return dataset


def square_target(masks=False, keypoints=False):
    target = {"boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]]), "labels": torch.tensor([0])}
    if masks:
        mask = torch.zeros(1, 16, 16)
        mask[:, 4:12, 4:12] = 1.0
        target["masks"] = mask
    if keypoints:
        target["keypoints"] = torch.tensor([[[20.0, 20.0, 2.0], [0.0, 0.0, 0.0]]])
    return target


# -- augmentations -------------------------------------------------------------------


class TestRandomAffine:
    def test_identity_at_scale_one(self):
        image = torch.rand(3, 64, 64)
        out, target = random_affine(image, square_target(True, True), scale=(1.0, 1.0),
                                    translate=0.0)
        assert torch.allclose(out, image)
        assert torch.equal(target["boxes"], square_target()["boxes"])
        assert torch.equal(target["masks"], square_target(True)["masks"])

    def test_zoom_moves_every_target_together(self):
        random.seed(0)
        image = torch.rand(3, 64, 64)
        out, target = random_affine(image, square_target(True, True), scale=(0.5, 0.5),
                                    translate=0.0)
        # half size, centred: the box shrinks about the centre
        assert torch.allclose(target["boxes"], torch.tensor([[24.0, 24.0, 40.0, 40.0]]))
        assert target["masks"].shape == (1, 16, 16)
        rows, cols = torch.nonzero(target["masks"][0], as_tuple=True)
        assert rows.min() == 6 and rows.max() == 9 and cols.min() == 6 and cols.max() == 9
        assert torch.allclose(target["keypoints"][0, 0], torch.tensor([26.0, 26.0, 2.0]))
        assert torch.equal(target["keypoints"][0, 1], torch.zeros(3))  # unlabelled stays
        assert out[0, 0, 0] == pytest.approx(0.447)                       # letterbox colour

    def test_objects_pushed_off_canvas_are_dropped(self):
        random.seed(0)
        target = {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [28.0, 28.0, 36.0, 36.0]]),
                  "labels": torch.tensor([0, 1])}
        _, out = random_affine(torch.rand(3, 64, 64), target, scale=(2.0, 2.0), translate=0.0)
        assert out["labels"].tolist() == [1]
        assert (out["boxes"] >= 0).all() and (out["boxes"] <= 64).all()


def test_mixup_blends_and_keeps_both_target_sets():
    a, b = torch.zeros(3, 8, 8), torch.ones(3, 8, 8)
    ta = {"boxes": torch.tensor([[0.0, 0, 4, 4]]), "labels": torch.tensor([0]),
          "keypoints": torch.zeros(1, 2, 3)}
    tb = {"boxes": torch.tensor([[2.0, 2, 6, 6]]), "labels": torch.tensor([1]),
          "keypoints": torch.zeros(1, 3, 3)}
    image, target = mixup_targets((a, ta), (b, tb), 0.25)
    assert torch.allclose(image, torch.full((3, 8, 8), 0.75))
    assert target["labels"].tolist() == [0, 1]
    assert target["keypoints"].shape == (2, 3, 3)


def test_copy_paste_adds_donor_objects_and_occludes():
    torch.manual_seed(0)
    image, donor = torch.zeros(3, 64, 64), torch.ones(3, 64, 64)
    target, donor_target = square_target(masks=True), square_target(masks=True)
    donor_target["labels"] = torch.tensor([3])
    out, merged = copy_paste(image, target, donor, donor_target, fraction=1.0)
    # the donor covers the original object entirely: it is dropped, the donor's added
    assert merged["labels"].tolist() == [3]
    assert out[:, 16:48, 16:48].min() == 1.0 and out[:, :16].max() == 0.0


# -- dataset wiring ------------------------------------------------------------------


class TestDatasetRecipeOps:
    def test_defaults_leave_items_unchanged(self, tmp_path):
        data = tiny_dataset(tmp_path)
        plain = DetectionTorchDataset(data, image_size=64, augment=True)
        assert not plain._recipe_ops
        random.seed(3)
        first = plain[0]
        random.seed(3)
        again = plain[0]
        assert torch.equal(first[0], again[0])

    @pytest.mark.parametrize("extra", [{}, {"include_masks": True},
                                       {"include_keypoints": True}])
    def test_full_recipe_item_is_consistent(self, tmp_path, extra):
        data = tiny_dataset(tmp_path, polygons=True, keypoints=True)
        ds = DetectionTorchDataset(
            data, image_size=64, augment=True, strong_augment=True, mosaic_probability=1.0,
            affine_scale=(0.6, 1.4), affine_translate=0.1, mixup_probability=1.0,
            copy_paste_probability=1.0, **extra,
        )
        for index in range(len(ds)):
            image, target = ds[index]
            assert image.shape == (3, 64, 64)
            count = len(target["boxes"])
            assert all(len(value) == count for value in target.values())
            if count:
                assert (target["boxes"] >= 0).all() and (target["boxes"] <= 64).all()
            if "masks" in target:
                assert target["masks"].shape[1:] == (16, 16)

    @pytest.mark.parametrize("variant,name,low,high", [
        ("lofop-n", "coco", 0.5, 1.5), ("lofop-n", "finetune", 0.7, 1.3),
        ("lf-detr-n", "coco", 0.5, 1.5),
    ])
    def test_objects_keep_their_normal_size_on_average(self, tmp_path, variant, name, low, high):
        """Mosaic must not halve objects: each training image shows them at
        ``affine_scale`` times their letterboxed size, 1.0 on average."""
        size, side = 128, 12.0
        dataset = Dataset("grid", [Category(1, "thing")], image_root=tmp_path)
        for i in range(4):
            Image.new("RGB", (size, size)).save(tmp_path / f"{i}.png")
            dataset.add_sample(Sample(image=f"{i}.png", width=size, height=size, annotations=[
                BoxAnnotation(bbox=(x, y, x + side, y + side), category_id=1)
                for x in range(4, 116, 20) for y in range(4, 116, 20)]))
        model = Detector(variant, num_classes=1, device="cpu").model
        recipe = resolve_recipe(name, model, epochs=100, options={"mixup_probability": 0.0})
        data = DetectionTorchDataset(dataset, image_size=size, augment=True, **recipe.dataset)
        random.seed(0)
        torch.manual_seed(0)
        scales = []
        for index in range(400):
            boxes = data[index % 4][1]["boxes"]
            whole = (boxes[:, :2] > 0.5).all(1) & (boxes[:, 2:] < size - 0.5).all(1)
            sides = (boxes[whole, 2:] - boxes[whole, :2]).mean(1) / side
            scales.append(float(sides.median()))
        assert min(scales) >= low - 0.02 and max(scales) <= high + 0.02
        assert min(scales) < low + 0.1 and max(scales) > high - 0.1
        assert sum(scales) / len(scales) == pytest.approx(1.0, abs=0.06)

    def test_eval_dataset_ignores_recipe_ops(self, tmp_path):
        data = tiny_dataset(tmp_path)
        ds = DetectionTorchDataset(data, image_size=64, affine_scale=(0.5, 1.5),
                                   mixup_probability=1.0)
        _, target = ds[0]
        assert len(target["boxes"]) == 1

    def test_bad_scale_range(self, tmp_path):
        with pytest.raises(Exception, match="affine_scale"):
            DetectionTorchDataset(tiny_dataset(tmp_path), affine_scale=(1.5, 0.5))


# -- optimizer -----------------------------------------------------------------------


class TestOptimizer:
    def test_default_optimizer_unchanged(self, tmp_path):
        model = Detector("lofop-n", num_classes=1, image_size=64, device="cpu").model
        ds = DetectionTorchDataset(tiny_dataset(tmp_path), image_size=64)
        trainer = Trainer(model, ds, epochs=1, batch_size=2, workers=0,
                          checkpoint_dir=tmp_path / "ck", device="cpu")
        [group] = trainer.optimizer.param_groups
        assert group["momentum"] == 0.9 and not group["nesterov"]
        assert group["weight_decay"] == 5e-4 and trainer.clip_grad_norm == 10.0

    def test_groups_exempt_norms_and_scale_backbone(self):
        model = Detector("lofop-n", num_classes=1, image_size=64, device="cpu").model
        groups = parameter_groups(model, lr=0.01, weight_decay=5e-4, backbone_lr_scale=0.1)
        assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
        backbone = {id(p) for p in model.backbone.parameters()}
        for group in groups:
            in_backbone = id(group["params"][0]) in backbone
            assert group["lr"] == pytest.approx(0.001 if in_backbone else 0.01)
            one_dim = group["params"][0].ndim <= 1
            assert group["weight_decay"] == (0.0 if one_dim else 5e-4)
            assert all((p.ndim <= 1) == one_dim for p in group["params"])

    def test_trainer_options(self, tmp_path):
        model = Detector("lofop-n", num_classes=1, image_size=64, device="cpu").model
        ds = DetectionTorchDataset(tiny_dataset(tmp_path), image_size=64)
        trainer = Trainer(model, ds, epochs=1, batch_size=2, workers=0, device="cpu",
                          checkpoint_dir=tmp_path / "ck", momentum=0.937, nesterov=True,
                          no_decay_norm_bias=True, clip_grad_norm=None)
        assert len(trainer.optimizer.param_groups) == 2
        assert all(g["nesterov"] and g["momentum"] == 0.937
                   for g in trainer.optimizer.param_groups)
        assert trainer.clip_grad_norm is None


# -- stochastic depth ----------------------------------------------------------------


class TestDropPath:
    def test_only_while_training_and_removable(self):
        torch.manual_seed(0)
        model = Detector("lofop-s", num_classes=1, image_size=64, device="cpu").model
        x = torch.rand(4, 3, 64, 64)
        model.eval()
        with torch.no_grad():
            before = model.backbone(x)[-1]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        hooks = attach_drop_path(model, 0.5)
        assert len(hooks) > 0
        assert hooks.rates == sorted(hooks.rates) and max(hooks.rates) == pytest.approx(0.5)
        with torch.no_grad():
            assert torch.equal(model.backbone(x)[-1], before)      # eval: no effect
            model.backbone.train()
            torch.manual_seed(1)
            first = model.backbone(x)[-1]
            torch.manual_seed(2)
            second = model.backbone(x)[-1]
        assert not torch.equal(first, second)                       # random in training
        hooks.remove()
        assert set(model.state_dict()) == set(state)                # no new parameters
        model.load_state_dict(state)                # undo the BatchNorm statistics update
        model.eval()
        with torch.no_grad():
            assert torch.equal(model.backbone(x)[-1], before)

    def test_zero_rate_adds_nothing(self):
        model = Detector("lofop-n", num_classes=1, image_size=64, device="cpu").model
        assert len(attach_drop_path(model, 0.0)) == 0


# -- recipes -------------------------------------------------------------------------


class TestResolve:
    @pytest.mark.parametrize("name,family,size", [
        ("lofop-n", "cnn", "tiny"), ("lofop-s", "cnn", "small"),
        ("lofop-seg", "cnn", "tiny"), ("lf-detr-n", "query", "tiny"),
    ])
    def test_family_and_size(self, name, family, size):
        model = Detector(name, device="cpu").model
        recipe = resolve_recipe("coco", model, epochs=300)
        assert (recipe.family, recipe.size) == (family, size)
        assert recipe.trainer["close_mosaic_epochs"] == 15
        if family == "query":
            assert recipe.trainer["optimizer"] == "AdamW"
            # "coco" starts from random weights: the backbone needs the full rate.
            assert recipe.trainer["backbone_lr_scale"] == 1.0
            finetune = resolve_recipe("finetune", model, epochs=300)
            assert finetune.trainer["backbone_lr_scale"] == 0.1
            assert recipe.trainer["clip_grad_norm"] == 0.1
        else:
            assert recipe.trainer["nesterov"] and recipe.trainer["no_decay_norm_bias"]
        assert recipe.drop_path == (0.05 if size == "small" else 0.0)

    def test_options_and_errors(self):
        model = Detector("lofop-n", device="cpu").model
        recipe = resolve_recipe("finetune", model, epochs=20,
                                options={"mixup_probability": 0.2, "drop_path": 0.1,
                                         "lr": 0.003})
        assert recipe.dataset["mixup_probability"] == 0.2
        assert recipe.drop_path == 0.1 and recipe.trainer["lr"] == 0.003
        with pytest.raises(LofopError, match="Unknown training recipe"):
            resolve_recipe("magic", model, epochs=1)
        with pytest.raises(LofopError, match="unknown key"):
            resolve_recipe("coco", model, epochs=1, options={"colour": 1})


class TestSdkRecipe:
    @pytest.mark.parametrize("variant", ["lofop-n", "lofop-s", "lf-detr-n"])
    def test_train_with_recipe(self, tmp_path, variant):
        torch.manual_seed(0)
        train = generate_shapes_dataset(tmp_path / "train", num_images=6, image_size=64)
        detector = Detector(variant, class_names=["box", "disc"], image_size=64, device="cpu")
        detector.train(train_data=train, val_data=train, epochs=2, batch_size=2, workers=0,
                       checkpoint_dir=tmp_path / "ck", recipe="coco", lr=0.005)
        trainer = detector.trainer
        recipe = resolve_recipe("coco", detector.model, epochs=2)
        groups = trainer.optimizer.param_groups
        assert len(groups) > 1                                        # norm/bias groups
        assert max(g["initial_lr"] for g in groups) == pytest.approx(0.005)  # caller wins
        assert trainer.train_data.affine_scale == recipe.dataset["affine_scale"]
        if variant == "lf-detr-n":
            assert type(trainer.optimizer).__name__ == "AdamW"
            backbone = {id(p) for p in detector.model.backbone.parameters()}
            rates = {g["initial_lr"] for g in groups if id(g["params"][0]) in backbone}
            assert rates == {0.005}                                   # not slowed down
        hooks = [h for m in detector.model.backbone.modules() for h in m._forward_hooks]
        assert not hooks                                              # drop path removed
        payload = torch.load(tmp_path / "ck" / "last.pt", weights_only=True)
        assert payload["extra"]["lofop"]["recipe"]["recipe"] == "coco"
        reloaded = Detector(tmp_path / "ck" / "last.pt", device="cpu")
        assert reloaded.class_names == ["box", "disc"]

    def test_recipe_resume(self, tmp_path):
        torch.manual_seed(0)
        train = generate_shapes_dataset(tmp_path / "train", num_images=6, image_size=64)
        kwargs = dict(train_data=train, epochs=2, batch_size=2, workers=0,
                      checkpoint_dir=tmp_path / "ck", recipe="coco")
        first = Detector("lofop-n", class_names=["box", "disc"], image_size=64, device="cpu")
        first.train(**{**kwargs, "epochs": 1})
        second = Detector("lofop-n", class_names=["box", "disc"], image_size=64, device="cpu")
        second.train(**kwargs, resume=True)
        assert second.trainer.start_epoch == 1

    def test_segmentation_recipe_uses_copy_paste(self, tmp_path):
        torch.manual_seed(0)
        data = tiny_dataset(tmp_path, polygons=True)
        detector = Detector("lofop-seg", num_classes=1, image_size=64, device="cpu")
        detector.train(train_data=data, epochs=1, batch_size=2, workers=0,
                       checkpoint_dir=tmp_path / "ck", recipe="coco")
        assert detector.trainer.train_data.copy_paste_probability == 0.1
        assert detector.trainer.train_data.include_masks

    def test_plain_train_is_unchanged(self, tmp_path):
        train = generate_shapes_dataset(tmp_path / "train", num_images=4, image_size=64)
        detector = Detector("lofop-n", class_names=["box", "disc"], image_size=64, device="cpu")
        detector.train(train_data=train, epochs=1, batch_size=2, workers=0,
                       checkpoint_dir=tmp_path / "ck")
        assert len(detector.trainer.optimizer.param_groups) == 1
        assert not detector.trainer.train_data._recipe_ops
        payload = torch.load(tmp_path / "ck" / "last.pt", weights_only=True)
        assert "recipe" not in payload["extra"]["lofop"]
