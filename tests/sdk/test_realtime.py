"""Real-time options: show=, classes=, vid_stride=, Results.show() / save_crop().

The video tests decode real files with OpenCV (a core dependency since 1.3),
so CI exercises video, not just the missing-OpenCV error path (audit A26).
The live window is driven through a stand-in for OpenCV's GUI calls: CI has
no display, and LOFOP's default OpenCV build is headless.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from PIL import Image  # noqa: E402

from lofop import LOFOP, Results  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.runtime.sources import iter_sources  # noqa: E402

SIZE = 64
NAMES = ["cat", "dog", "bird"]
TINY = {
    "model": {
        "type": "model/LofopDetect",
        "score_threshold": 0.01,
        "backbone": {"type": "backbone/RidgeNetV2", "base_width": 8, "depths": [1, 1, 1, 1]},
        "neck": {"type": "neck/DeltaFusionV2", "in_channels": [16, 32, 64], "width": 16},
        "head": {"type": "head/ApexHead", "num_classes": 3, "width": 16, "num_convs": 1,
                 "reg_max": 8},
    }
}


def tiny():
    torch.manual_seed(0)
    return LOFOP(TINY, class_names=NAMES, image_size=SIZE, device="cpu")


def stub(model):
    """Fixed detections in letterbox pixels: a cat, a dog and a bird."""
    output = {
        "boxes": torch.tensor([[8.0, 20.0, 40.0, 44.0], [30.0, 22.0, 50.0, 40.0],
                               [2.0, 30.0, 12.0, 38.0]]),
        "scores": torch.tensor([0.9, 0.6, 0.4]),
        "labels": torch.tensor([0, 1, 2]),
    }
    model.model.predict = lambda images: [dict(output)]
    return model


def scene(width=96, height=64):
    rng = numpy.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=numpy.uint8))


def write_video(path, frames=10, size=(96, 64)):
    """A real MP4 (mp4v) whose frame i is filled with gray level 20 * i."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    assert writer.isOpened(), "this OpenCV build cannot write mp4v"
    for index in range(frames):
        writer.write(numpy.full((size[1], size[0], 3), 20 * index, dtype=numpy.uint8))
    writer.release()
    return path


class FakeWindow:
    """Records OpenCV GUI calls; presses ``key`` on frame ``press_at``."""

    def __init__(self, monkeypatch, *, key=113, press_at=2, visible=1.0):  # 113 is "q"
        self.shown, self.destroyed = 0, []
        self.key, self.press_at, self.visible = key, press_at, visible
        monkeypatch.setattr(cv2, "imshow", self.imshow)
        monkeypatch.setattr(cv2, "waitKey", self.wait_key)
        monkeypatch.setattr(cv2, "destroyWindow", self.destroyed.append)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda title, prop: self.visible)

    def imshow(self, title, frame):
        assert title == "LOFOP" and frame.ndim == 3 and frame.dtype == numpy.uint8
        self.shown += 1

    def wait_key(self, delay):
        return self.key if self.shown == self.press_at else -1


# -- classes= ---------------------------------------------------------------------


class TestClasses:
    @staticmethod
    @pytest.mark.parametrize(("classes", "expected"), [
        ("cat", ["cat"]), (1, ["dog"]), (["bird", "cat"], ["cat", "bird"]),
        ((0, "dog"), ["cat", "dog"]), (None, ["cat", "dog", "bird"]),
    ])
    def test_keeps_only_the_named_classes(classes, expected):
        [result] = stub(tiny()).predict(scene(), classes=classes)
        assert result.names == expected

    @staticmethod
    def test_unknown_or_empty_classes_explain():
        model = stub(tiny())
        with pytest.raises(LofopError, match="Unknown class 'zebra' in classes"):
            model.predict(scene(), classes=["zebra"])
        with pytest.raises(LofopError, match="classes is empty"):
            model.predict(scene(), classes=[])

    @staticmethod
    def test_combines_with_per_class_conf():
        [result] = stub(tiny()).predict(scene(), conf={"dog": 0.7}, classes=["cat", "dog"])
        assert result.names == ["cat"]  # the dog (0.6) misses its 0.7 threshold

    @staticmethod
    def test_track_filters_classes():
        model = stub(tiny())
        frames = list(model.track([scene()] * 4, classes="dog", confirm_after=1))
        assert frames and all(set(frame.names) <= {"dog"} for frame in frames)
        assert any(len(frame) for frame in frames)


# -- vid_stride= and real video decoding --------------------------------------------


class TestVideo:
    @staticmethod
    def test_decodes_every_frame_of_a_real_video(tmp_path):
        video = write_video(tmp_path / "clip.mp4")
        frames = list(iter_sources(video))
        assert [name for _, name in frames] == [f"clip_{i}" for i in range(10)]
        first, last = frames[0][0], frames[-1][0]
        assert first.shape == (64, 96, 3) and first.dtype == numpy.uint8
        assert abs(int(last.mean()) - 180) <= 6  # frame 9: gray 180, RGB order

    @staticmethod
    @pytest.mark.parametrize(("stride", "kept"), [
        (1, list(range(10))), (3, [0, 3, 6, 9]), (4, [0, 4, 8]), (20, [0]),
    ])
    def test_vid_stride_keeps_every_nth_frame(tmp_path, stride, kept):
        video = write_video(tmp_path / "clip.mp4")
        names = [name for _, name in iter_sources(video, vid_stride=stride)]
        assert names == [f"clip_{i}" for i in kept]

    @staticmethod
    def test_predict_and_track_over_a_video(tmp_path):
        video = write_video(tmp_path / "clip.mp4")
        model = stub(tiny())
        results = model.predict(video, vid_stride=2)
        assert [r.source for r in results] == [f"clip_{i}" for i in (0, 2, 4, 6, 8)]
        assert all(r.orig_shape == (64, 96) for r in results)
        tracked = list(model.track(video, vid_stride=5))
        assert len(tracked) == 2

    @staticmethod
    def test_stride_applies_to_videos_in_folders_not_to_images(tmp_path):
        write_video(tmp_path / "a.mp4", frames=6)
        scene().save(tmp_path / "b.png")
        names = [name for _, name in iter_sources(tmp_path, vid_stride=3)]
        assert names == ["a_0", "a_3", str(tmp_path / "b.png")]

    @staticmethod
    def test_exported_model_reads_video_torch_free(tmp_path):
        pytest.importorskip("onnxruntime")
        video = write_video(tmp_path / "clip.mp4", frames=4)
        onnx_model = LOFOP(tiny().export(tmp_path / "tiny.onnx"))
        results = onnx_model.predict(video, vid_stride=2, conf=0.0)
        assert [r.source for r in results] == ["clip_0", "clip_2"]

    @staticmethod
    def test_invalid_stride_is_refused(tmp_path):
        with pytest.raises(LofopError, match="vid_stride"):
            stub(tiny()).predict(scene(), vid_stride=0)
        with pytest.raises(LofopError, match="vid_stride"):
            list(iter_sources(scene(), vid_stride=-1))

    @staticmethod
    def test_camera_index_and_stream_urls_open_through_opencv(monkeypatch):
        opened = []

        class Capture:
            def __init__(self, target):
                opened.append(target)
                self.left = 3

            def isOpened(self):
                return True

            def read(self):
                self.left -= 1
                return self.left >= 0, numpy.zeros((8, 8, 3), dtype=numpy.uint8)

            def grab(self):
                self.left -= 1
                return self.left >= 0

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", Capture)
        assert [n for _, n in iter_sources(0)] == ["camera0_0", "camera0_1", "camera0_2"]
        assert [n for _, n in iter_sources("0")] == ["camera0_0", "camera0_1", "camera0_2"]
        url = "rtsp://camera.local/live"
        assert [n for _, n in iter_sources(url, vid_stride=2)] == ["live_0", "live_2"]
        assert opened == [0, 0, url]

    @staticmethod
    @pytest.mark.parametrize(("url", "name"), [
        ("rtsp://admin:hunter2@camera.local/live", "live_0"),
        ("rtsp://admin:hunter2@camera.local", "stream_0"),
        ("rtsp://admin:hun@ter2=@camera.local:554/live", "live_0"),
        ("https://host/cam/live.m3u8?token=hunter2", "live.m3u8_0"),
        ("http://camera.local:8080/", "stream_0"),
        # Cameras that take the login in the path.
        ("rtsp://10.0.0.5:554/user=admin&password=hunter2&channel=1&stream=0.sdp?real", "stream_0"),
        ("rtsp://10.0.0.5/user%3Dadmin%26password%3Dhunter2", "stream_0"),
        # An "@" behind the host: a password that is not escaped, or a query value.
        ("rtsp://admin:hun/ter2@camera.local/live", "stream_0"),
        ("rtsp://admin:hunter2#1@camera.local/live", "stream_0"),
        ("rtsp://hunter2/a=b@camera.local/live", "stream_0"),
        ("https://host/live.m3u8?user=me@x.com&token=hunter2", "stream_0"),
        ("https://host/live.m3u8?a@hunter2", "stream_0"),
        ("rtsp://admin:hunter2@camera.local/live?user=me@x.com", "stream_0"),
    ])
    def test_a_camera_login_stays_out_of_names_and_errors(monkeypatch, url, name):
        cv2 = pytest.importorskip("cv2")
        opened = []

        class Capture:
            works = True

            def __init__(self, target):
                opened.append(target)
                self.left = 1

            def isOpened(self):  # noqa: N802 - OpenCV's name
                return self.works

            def read(self):
                self.left -= 1
                return self.left >= 0, numpy.zeros((4, 4, 3), dtype="uint8")

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", Capture)
        assert [n for _, n in iter_sources(url)] == [name]
        Capture.works = False
        with pytest.raises(LofopError, match="Cannot open video source") as error:
            list(iter_sources(url))
        assert "ter2" not in str(error.value) and "admin" not in str(error.value)
        assert opened == [url, url]  # OpenCV still gets the whole address

    @staticmethod
    @pytest.mark.parametrize(("url", "shown"), [
        ("rtsp://admin:hunter2@camera.local:554/live?x=1", "rtsp://camera.local:554/live"),
        ("https://host/live.m3u8?sig=ab", "https://host/live.m3u8"),
        ("rtsp://10.0.0.5:554/user=admin&password=hunter2&channel=1", "rtsp://10.0.0.5:554"),
        ("https://host:8443/live?user=me@x.com", "https://***"),
        # A typing mistake in the scheme, or no scheme at all.
        ("x://admin:hunter2@camera.local/live", "x://camera.local/live"),
        ("x://host/live?token=hunter2", "x://host/live"),
        (" https://host/live?token=hunter2", " https://host/live"),
        ("//admin:hunter2@camera.local/live", "//camera.local/live"),
        ("://admin:hunter2@camera.local/live", "://camera.local/live"),
        ("admin:hunter2@camera.local/live", "camera.local/live"),
        ("admin:hun/ter2@camera.local/live", "***"),
        ("x:/admin:hunter2@camera.local/live", "***"),  # x:// after pathlib
    ])
    def test_errors_name_the_camera_where_that_is_safe(url, shown):
        from lofop.runtime.sources import _without_secrets

        assert _without_secrets(url) == shown

    @staticmethod
    @pytest.mark.parametrize("path", [
        "photos/a@b/img?.jpg",
        "/data/12:30/me@home/lr=1/cat.jpg",
        "C:/photos/me@home/lr=1/img?.jpg",
        "C:\\photos\\me@home\\lr=1\\img?.jpg",
        "C://photos/cat.jpg",
        "//server/share/me@home/cat.jpg",
        "\\\\server\\share\\me@home\\cat.jpg",
    ])
    def test_errors_show_paths_in_full(path):
        with pytest.raises(LofopError, match="Source not found|No files match") as error:
            list(iter_sources(path))
        assert path in error.value.context.values()

    @staticmethod
    @pytest.mark.parametrize("url", [
        "rtsps://admin:hunter2@camera.local/live",
        "RTSP://admin:hunter2@camera.local/live",
        "rtsps://admin:hunter2@camera.local/live?x=1",  # "?" also makes it a pattern
        "srt://camera.local:9000?passphrase=hunter2",
        "x://admin:hunter2@camera.local/live",
        "admin:hunter2@camera.local/live",
        Path("rtsp://admin:hunter2@camera.local/live"),  # pathlib drops one "/"
    ])
    def test_a_login_in_an_unsupported_address_stays_hidden(url):
        with pytest.raises(LofopError, match="Source not found|No files match") as error:
            list(iter_sources(url))
        assert "ter2" not in str(error.value) and "camera.local" in str(error.value)


# -- show= ------------------------------------------------------------------------------


class TestShow:
    @staticmethod
    def test_q_stops_the_stream_and_closes_the_window(monkeypatch, tmp_path):
        window = FakeWindow(monkeypatch, key=ord("q"), press_at=2)
        video = write_video(tmp_path / "clip.mp4")
        results = stub(tiny()).predict(video, show=True)
        assert len(results) == 2 and window.shown == 2  # stopped at the key press
        assert window.destroyed == ["LOFOP"]

    @staticmethod
    def test_escape_and_closing_the_window_also_stop(monkeypatch):
        window = FakeWindow(monkeypatch, key=27, press_at=3)
        assert len(stub(tiny()).predict([scene()] * 5, show=True)) == 3
        window = FakeWindow(monkeypatch, key=-1, visible=0.0)
        assert len(stub(tiny()).predict([scene()] * 5, show=True)) == 1
        assert window.destroyed == ["LOFOP"]

    @staticmethod
    def test_runs_to_the_end_without_a_key(monkeypatch):
        window = FakeWindow(monkeypatch, key=-1)
        results = stub(tiny()).predict([scene()] * 4, show=True, classes="cat")
        assert len(results) == 4 and window.shown == 4

    @staticmethod
    def test_track_shows_tracked_frames(monkeypatch):
        window = FakeWindow(monkeypatch, key=ord("q"), press_at=2)
        frames = list(stub(tiny()).track([scene()] * 5, show=True))
        assert len(frames) == 2 and window.destroyed == ["LOFOP"]

    @staticmethod
    def test_headless_opencv_explains_what_to_install(monkeypatch):
        def headless(title, frame):
            raise cv2.error("The function is not implemented")

        monkeypatch.setattr(cv2, "imshow", headless)
        with pytest.raises(LofopError, match="pip install opencv-python"):
            stub(tiny()).predict(scene(), show=True)


# -- Results.show() and Results.save_crop() --------------------------------------------------


class TestResultsShowAndCrop:
    @staticmethod
    def test_show_opens_the_rendered_image(monkeypatch):
        opened = []
        monkeypatch.setattr(Image.Image, "show",
                            lambda self, title=None: opened.append((self.size, title)))
        [result] = stub(tiny()).predict(scene())
        rendered = result.show()
        assert opened == [((96, 64), "LOFOP")] and rendered.size == (96, 64)

    @staticmethod
    def test_save_crop_writes_one_file_per_detection_by_class(tmp_path):
        [result] = stub(tiny()).predict(scene())
        paths = result.save_crop(tmp_path / "crops", file_name="frame")
        assert [p.relative_to(tmp_path / "crops").as_posix() for p in paths] == [
            "cat/frame.jpg", "dog/frame.jpg", "bird/frame.jpg",
        ]
        for path, box in zip(paths, result.boxes):
            with Image.open(path) as crop:
                width = int(-(-box[2] // 1)) - int(box[0])
                assert crop.size[0] == width
        again = result.save_crop(tmp_path / "crops", file_name="frame")
        assert again[0].name == "frame_1.jpg"  # never overwrites

    @staticmethod
    def test_save_crop_names_files_after_the_source(tmp_path):
        path = tmp_path / "street.png"
        scene().save(path)
        [result] = stub(tiny()).predict(path)
        assert result.save_crop(tmp_path / "crops")[0].name == "street.jpg"

    @staticmethod
    def test_save_crop_clips_and_skips_empty_boxes(tmp_path):
        result = Results(
            boxes=[[-10.0, -5.0, 20.0, 30.0], [200.0, 200.0, 220.0, 230.0], [5.5, 5.5, 5.6, 5.6]],
            scores=[0.9, 0.8, 0.7], labels=[0, 0, 0], class_names=["a/b"],
            orig_img=scene(),
        )
        paths = result.save_crop(tmp_path, file_name="x")
        assert len(paths) == 2  # the box outside the image has no pixels
        assert paths[0].parent.name == "a_b"
        with Image.open(paths[0]) as crop:
            assert crop.size == (20, 30)
        with Image.open(paths[1]) as crop:
            assert crop.size == (1, 1)

    @staticmethod
    def test_save_crop_needs_an_image():
        result = Results(boxes=[[0, 0, 1, 1]], scores=[1.0], labels=[0])
        with pytest.raises(LofopError, match="save_crop"):
            result.save_crop("unused")
