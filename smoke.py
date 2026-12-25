"""End-to-end and device-selection smoke tests for Glyph API."""

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from threading import Event
from typing import Any
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import openvino as ov
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from main import _configure_core, _decode, _pad_rec_width, _recognize, app


@dataclass
class _FakeCore:
    """OpenVINO Core test double that simulates GPU presence while running tensors on CPU."""

    available_devices: list[str]
    fail_devices: set[str] = field(default_factory=set)
    real_core: ov.Core = field(default_factory=ov.Core)
    properties: list[tuple[str | None, dict[str, Any]]] = field(default_factory=list)
    compiled_devices: list[str] = field(default_factory=list)

    def set_property(self, *args: Any) -> None:
        """Record plugin or global properties and forward CPU/cache settings to real Core."""
        if len(args) == 1:
            props = dict(args[0])
            self.properties.append((None, props))
            self.real_core.set_property(props)
            return
        device, props = str(args[0]), dict(args[1])
        self.properties.append((device, props))
        if device == "CPU":
            self.real_core.set_property(device, props)

    def get_property(self, device: str, name: str) -> Any:
        """Return simulated device metadata for single targets or delegate to real Core."""
        if ":" in device:
            raise RuntimeError(f"Cannot query property on composite device {device}")
        if name == "FULL_DEVICE_NAME" and "GPU" in device:
            return "Intel(R) Iris(R) Xe Graphics (iGPU)"
        return self.real_core.get_property("CPU", name)

    def read_model(self, model: str) -> Any:
        """Read an ONNX model using the underlying real OpenVINO Core."""
        return self.real_core.read_model(model)

    def compile_model(self, model: Any, device_name: str) -> Any:
        """Record requested device_name, optionally fail, or execute via CPU plugin."""
        if device_name in self.fail_devices:
            raise RuntimeError(f"Simulated compile failure on {device_name}")
        self.compiled_devices.append(device_name)
        return self.real_core.compile_model(model=model, device_name="CPU")


def _check_invalid_instances() -> None:
    with (
        patch.dict(os.environ, OCR_INSTANCES="0"),
        TestCase().assertRaisesRegex((ValueError, RuntimeError), "OCR_INSTANCES"),
        TestClient(app),
    ):
        raise AssertionError("Startup should fail with OCR_INSTANCES=0")


def _check_no_queue(png: bytes) -> None:
    started, release = Event(), Event()

    def blocking_engine(_image: object) -> tuple[None, None]:
        started.set()
        assert release.wait(timeout=10), (
            "Timed out waiting for the test to release the mock engine"
        )
        return None, None

    files = {"file": ("hello.png", png)}
    with (
        patch.dict(os.environ, OCR_INSTANCES="1", OCR_QUEUE_SIZE="0"),
        patch("main.RapidOCR", return_value=blocking_engine),
        TestClient(app) as client,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(client.post, "/ocr", files=files)
        try:
            assert started.wait(timeout=5), (
                "The first request did not reach the mock engine"
            )
            second = pool.submit(client.post, "/ocr", files=files)
            busy = second.result(timeout=5)
            assert busy.status_code == 503
            assert busy.headers["Retry-After"] == "1"
            assert busy.headers.get("X-Request-ID")
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200


def _check_width_bucketing() -> None:
    aligned = np.ones((1, 3, 48, 320), dtype=np.float32)
    assert _pad_rec_width(aligned) is aligned

    unaligned = np.ones((1, 3, 48, 333), dtype=np.float32)
    padded = _pad_rec_width(unaligned)
    assert padded.shape == (1, 3, 48, 384)
    assert np.all(padded[:, :, :, :333] == 1.0)
    assert np.all(padded[:, :, :, 333:] == 0.0)


def _check_auto_gpu_and_cache(png: bytes) -> None:
    fake = _FakeCore(available_devices=["CPU", "GPU"])
    with (
        tempfile.TemporaryDirectory() as cache_dir,
        patch.dict(os.environ, {"OCR_CACHE_DIR": cache_dir}, clear=False),
        patch("main.ov.Core", return_value=fake),
        TestClient(app) as client,
    ):
        assert app.state.device == "GPU"
        assert ("GPU", {"INFERENCE_PRECISION_HINT": "f32"}) in fake.properties
        assert (None, {"CACHE_DIR": cache_dir}) in fake.properties
        assert fake.compiled_devices == ["GPU", "GPU", "GPU"]
        response = client.post("/ocr", files={"file": ("hello.png", png)})
        response.raise_for_status()
        assert response.json()["text"] == "HELLO"


def _check_auto_gpu_fallback() -> None:
    fake = _FakeCore(available_devices=["CPU", "GPU"], fail_devices={"GPU"})
    with (
        patch("main.ov.Core", return_value=fake),
        TestClient(app) as client,
    ):
        assert app.state.device == "CPU"
        assert client.get("/health").json() == {"status": "ok"}
        assert fake.compiled_devices == ["CPU", "CPU", "CPU"]


def _check_explicit_device_controls() -> None:
    fake_with_gpu = _FakeCore(available_devices=["CPU", "GPU.0"])
    with (
        patch.dict(os.environ, OCR_DEVICE="cpu"),
        patch("main.ov.Core", return_value=fake_with_gpu),
        TestClient(app),
    ):
        assert app.state.device == "CPU"

    fake_multi = _FakeCore(available_devices=["CPU", "GPU.0"])
    with (
        patch.dict(os.environ, OCR_DEVICE="multi:gpu,cpu"),
        patch("main.ov.Core", return_value=fake_multi),
        TestClient(app),
    ):
        assert app.state.device == "MULTI:GPU,CPU"
        assert ("GPU", {"INFERENCE_PRECISION_HINT": "f32"}) in fake_multi.properties

    fake_cpu_only = _FakeCore(available_devices=["CPU"])
    with (
        patch.dict(os.environ, OCR_DEVICE="GPU"),
        patch("main.ov.Core", return_value=fake_cpu_only),
        TestCase().assertRaisesRegex(RuntimeError, "OCR_DEVICE GPU unavailable"),
        TestClient(app),
    ):
        raise AssertionError("Explicit OCR_DEVICE=GPU should fail without a GPU")

    fake_broken_gpu = _FakeCore(available_devices=["CPU", "GPU"], fail_devices={"GPU"})
    with (
        patch.dict(os.environ, OCR_DEVICE="GPU"),
        patch("main.ov.Core", return_value=fake_broken_gpu),
        TestCase().assertRaisesRegex(RuntimeError, "Simulated compile failure"),
        TestClient(app),
    ):
        raise AssertionError("Explicit OCR_DEVICE=GPU must not silently fall back")

    with (
        patch.dict(os.environ, OCR_DEVICE="BAD:DEVICE"),
        TestCase().assertRaisesRegex(ValueError, "OCR_DEVICE"),
        TestClient(app),
    ):
        raise AssertionError("Invalid OCR_DEVICE syntax should fail validation")


def _check_preprocessing() -> None:
    for fmt in ("GIF", "WEBP", "PNG"):
        with BytesIO() as buf:
            first = Image.new("RGB", (40, 40), "red")
            second = Image.new("RGB", first.size, "blue")
            first.save(buf, fmt, save_all=True, append_images=[second], lossless=True)
            assert tuple(_decode(buf.getvalue())[0, 0]) == (255, 0, 0)

    def png(size: tuple[int, int]) -> bytes:
        with BytesIO() as buf, Image.new("RGB", size) as image:
            image.save(buf, "PNG")
            return buf.getvalue()

    def row(y: int, text: str, score: float) -> list[Any]:
        return [[[10, y], [80, y], [80, y + 30], [10, y + 30]], text, score]

    engine = Mock(return_value=([row(10, "scaled", 1)], None))
    result = _recognize(engine, png((3840, 2160)))
    assert engine.call_args.args[0].shape == (1080, 1920, 3)
    assert result.lines[0].box[0] == (20, 20)

    engine = Mock(
        side_effect=[
            ([row(1510, "duplicate", 0.7)], None),
            ([row(30, "better", 0.9), row(230, "better", 1)], None),
            *[(None, None)] * 5,
        ]
    )
    result = _recognize(engine, png((720, 10000)))
    assert engine.call_count == 7
    assert all(call.args[0].shape[0] <= 1600 for call in engine.call_args_list)
    assert result.text == "better\nbetter"
    assert result.lines[1].box[0] == (10, 1710)


def _check_cpu_config() -> None:
    core = Mock()
    core.set_property.side_effect = [None, RuntimeError("unsupported")]
    with (
        patch.dict(os.environ, OCR_NUM_STREAMS="1"),
        TestCase().assertLogs("glyph", "WARNING"),
    ):
        _configure_core(core, ["CPU"], "CPU", 4, "")
    settings, cache = core.set_property.call_args_list
    assert settings.args == (
        "CPU",
        {
            "INFERENCE_NUM_THREADS": "4",
            "NUM_STREAMS": "1",
            "PERFORMANCE_HINT": "LATENCY",
        },
    )
    assert cache.args == ("CPU", {"CPU_RUNTIME_CACHE_CAPACITY": "20"})


def check() -> None:
    """Run HTTP endpoint, backpressure, and CPU/GPU device selection smoke checks."""
    with TestClient(app) as client:
        assert app.state.device in {"CPU", "GPU"}
        assert client.get("/health").json() == {"status": "ok"}
        assert (
            client.post("/ocr", files={"file": ("bad.png", b"bad")}).status_code == 400
        )
        image = Image.new("RGB", (400, 120), "white")
        blank = BytesIO()
        image.save(blank, "PNG")
        assert client.post(
            "/ocr", files={"file": ("blank.png", blank.getvalue())}
        ).json() == {"text": "", "lines": []}
        ImageDraw.Draw(image).text(
            (30, 20), "HELLO", fill="black", font=ImageFont.load_default(size=70)
        )
        png = BytesIO()
        image.save(png, "PNG")
        response = client.post("/ocr", files={"file": ("hello.png", png.getvalue())})
        response.raise_for_status()
        result = response.json()
        print(result)
        assert result["text"] == "HELLO"
        assert len(result["lines"][0]["box"]) == 4
        assert 0 < result["lines"][0]["score"] <= 1
        assert response.headers.get("X-Request-ID")

    png_bytes = png.getvalue()
    _check_preprocessing()
    _check_cpu_config()
    _check_invalid_instances()
    _check_no_queue(png_bytes)
    _check_width_bucketing()
    _check_auto_gpu_and_cache(png_bytes)
    _check_auto_gpu_fallback()
    _check_explicit_device_controls()


if __name__ == "__main__":
    check()
