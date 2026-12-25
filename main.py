"""FastAPI OCR service backed by RapidOCR and OpenVINO on CPU or Intel GPU."""

import asyncio
import logging
import math
import os
import re
import traceback
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import openvino as ov
import rapidocr_openvino.utils as ocr_utils
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
from rapidocr_openvino import RapidOCR
from rapidocr_openvino.ch_ppocr_cls import text_cls
from rapidocr_openvino.ch_ppocr_det import text_detect
from rapidocr_openvino.ch_ppocr_rec import text_recognize
from rapidocr_openvino.utils import infer_engine
from rapidocr_openvino.utils.infer_engine import OpenVIONError

log = logging.getLogger("glyph")
log.addHandler(logging.StreamHandler())
log.propagate = False
log.handlers[0].setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))

Image.MAX_IMAGE_PIXELS = 16_000_000
_TILE = 1600
_OVERLAP = 120
_REC_WIDTH_STEP = 64
_SINGLE_DEVICE = re.compile(r"^[A-Z]+(?:\.[0-9]+)?$")
_SESSION_TARGET: ContextVar[tuple[ov.Core, str] | None] = ContextVar(
    "glyph_session_target", default=None
)


class Line(BaseModel):
    """Single recognized text line with confidence score and four-corner box."""

    text: str
    score: float
    box: list[tuple[float, float]]


class Result(BaseModel):
    """OCR response containing newline-joined text and detected lines in reading order."""

    text: str
    lines: list[Line]


def _integer(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, str(default))
    if not raw.isdecimal() or int(raw) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(raw)


def _device_present(target: str, available: Sequence[str]) -> bool:
    if target in available:
        return True
    if any(item.startswith(f"{target}.") for item in available):
        return True
    return target.endswith(".0") and target[:-2] in available


def _parse_device(raw: str) -> tuple[str, list[str]]:
    if ":" not in raw:
        if not _SINGLE_DEVICE.fullmatch(raw):
            raise ValueError(
                "OCR_DEVICE must be AUTO, CPU, GPU, GPU.<id> or MULTI/AUTO/HETERO:<devices>"
            )
        return raw, [raw]

    prefix, _, rest = raw.partition(":")
    if prefix not in {"AUTO", "MULTI", "HETERO"}:
        raise ValueError("OCR_DEVICE composite prefix must be AUTO, MULTI or HETERO")
    targets = [part.strip() for part in rest.split(",")]
    if not targets or any(
        not _SINGLE_DEVICE.fullmatch(part) or part == "AUTO" for part in targets
    ):
        raise ValueError("OCR_DEVICE composite target list is invalid")
    return f"{prefix}:{','.join(targets)}", targets


def _resolve_device(requested: str, available: Sequence[str]) -> str:
    normalized, targets = _parse_device(requested)
    if normalized == "AUTO":
        if _device_present("GPU", available):
            return "GPU"
        if _device_present("CPU", available):
            return "CPU"
        raise RuntimeError(
            f"No supported OpenVINO device found; detected {list(available)}"
        )

    if normalized.startswith("AUTO:"):
        if not any(_device_present(target, available) for target in targets):
            raise RuntimeError(
                f"OCR_DEVICE {normalized} unavailable; detected {list(available)}"
            )
        return normalized

    missing = [target for target in targets if not _device_present(target, available)]
    if missing:
        raise RuntimeError(
            f"OCR_DEVICE {normalized} unavailable; detected {list(available)}"
        )
    return normalized


def _configure_core(
    core: ov.Core,
    available: Sequence[str],
    device: str,
    threads: int,
    cache_dir: str,
) -> None:
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": cache_dir})
    if _device_present("CPU", available):
        props = {
            "INFERENCE_NUM_THREADS": str(threads),
            "NUM_STREAMS": str(_integer("OCR_NUM_STREAMS", 1)),
            "PERFORMANCE_HINT": "LATENCY",
        }
        core.set_property("CPU", props)
        log.info("event=cpu_config properties=%s", props)
        try:
            core.set_property("CPU", {"CPU_RUNTIME_CACHE_CAPACITY": "20"})
        except RuntimeError as exc:
            log.warning(
                "event=cpu_cache_fallback CPU_RUNTIME_CACHE_CAPACITY unsupported error=%s",
                exc,
            )
        else:
            log.info("event=cpu_cache_configured CPU_RUNTIME_CACHE_CAPACITY=20")
    if "GPU" in device and _device_present("GPU", available):
        # Force FP32 on Intel GPU to avoid PP-OCRv4 recognition FP16 overflow.
        core.set_property("GPU", {"INFERENCE_PRECISION_HINT": "f32"})


def _single_device_label(core: ov.Core, target: str) -> str:
    with suppress(RuntimeError):
        name = core.get_property(target, "FULL_DEVICE_NAME")
        if isinstance(name, str) and name:
            return name
    return target


def _device_label(core: ov.Core, device: str) -> str:
    if ":" not in device:
        return _single_device_label(core, device)
    _, _, rest = device.partition(":")
    return " + ".join(_single_device_label(core, part) for part in rest.split(","))


def _pad_rec_width(tensor: np.ndarray) -> np.ndarray:
    if tensor.ndim != 4:
        return tensor
    remainder = int(tensor.shape[3]) % _REC_WIDTH_STEP
    if remainder == 0:
        return tensor
    return np.pad(tensor, ((0, 0), (0, 0), (0, 0), (0, _REC_WIDTH_STEP - remainder)))


def _create_session(config: Mapping[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    model_path = Path(str(config["model_path"]))
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} does not exist.")
    if not model_path.is_file():
        raise FileExistsError(f"{model_path} is not a file.")

    target = _SESSION_TARGET.get()
    if target is None:
        core = ov.Core()
        device = "CPU"
        _configure_core(core, ["CPU"], device, _integer("OCR_NUM_THREADS", 4), "")
    else:
        core, device = target

    compiled = core.compile_model(
        model=core.read_model(str(model_path)), device_name=device
    )
    request = compiled.create_infer_request()
    # Bucket recognition line widths on GPU to avoid per-pixel OpenCL kernel recompilation.
    bucket_width = "GPU" in device and "rec" in model_path.stem.lower()

    def _infer(input_content: np.ndarray) -> np.ndarray:
        tensor = _pad_rec_width(input_content) if bucket_width else input_content
        try:
            request.infer([tensor])
            return request.get_output_tensor().data
        except Exception as exc:
            raise OpenVIONError(traceback.format_exc()) from exc

    return _infer


for _module in (infer_engine, ocr_utils, text_detect, text_cls, text_recognize):
    vars(_module)["OpenVINOInferSession"] = _create_session


def _load_engine(core: ov.Core, device: str, threads: int) -> RapidOCR:
    token = _SESSION_TARGET.set((core, device))
    try:
        return RapidOCR(inference_num_threads=threads, det_limit_type="max")
    finally:
        _SESSION_TARGET.reset(token)


@dataclass
class Pool:
    """Bounded async pool of RapidOCR engines with request queue backpressure."""

    executor: ThreadPoolExecutor
    available: asyncio.Queue[RapidOCR]
    capacity: int
    timeout: float
    pending: int = 0

    async def acquire(self) -> RapidOCR:
        """Acquire an idle OCR engine or raise HTTP 503 on full queue or timeout.

        Callers must return every acquired engine via release after native inference
        finishes.
        """
        if self.pending >= self.capacity:
            raise HTTPException(503, "queue_full", headers={"Retry-After": "1"})
        self.pending += 1
        try:
            async with asyncio.timeout(self.timeout):
                return await self.available.get()
        except TimeoutError as exc:
            self.pending -= 1
            raise HTTPException(
                503, "queue_timeout", headers={"Retry-After": "1"}
            ) from exc
        except asyncio.CancelledError:
            self.pending -= 1
            raise

    def release(self, engine: RapidOCR) -> None:
        """Return a previously acquired engine to the pool and decrement pending count."""
        self.available.task_done()
        self.available.put_nowait(engine)
        self.pending -= 1


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Validate runtime environment settings, load OpenVINO OCR engines, and attach pool."""
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR")
    log.setLevel(level)
    instances = _integer("OCR_INSTANCES", 1)
    if instances != 1:
        raise ValueError("OCR_INSTANCES must be 1")
    threads = _integer("OCR_NUM_THREADS", 4)
    size = _integer("OCR_QUEUE_SIZE", 8, minimum=0)
    try:
        timeout = float(os.getenv("OCR_QUEUE_TIMEOUT", "15"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError
    except ValueError:
        raise ValueError("OCR_QUEUE_TIMEOUT must be positive finite seconds") from None

    core = ov.Core()
    available = list(core.available_devices)
    requested = os.getenv("OCR_DEVICE", "AUTO").strip().upper()
    device = _resolve_device(requested, available)
    cache_dir = os.getenv("OCR_CACHE_DIR", "").strip()
    _configure_core(core, available, device, threads, cache_dir)

    cv2.setNumThreads(1)
    log.info(
        "event=loading device=%s requested_device=%s instances=%d threads=%d",
        device,
        requested,
        instances,
        threads,
    )
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr") as executor:
        try:
            engine = await loop.run_in_executor(
                executor, _load_engine, core, device, threads
            )
        except (RuntimeError, OpenVIONError) as exc:
            if (
                requested != "AUTO"
                or device == "CPU"
                or not _device_present("CPU", available)
            ):
                raise
            log.warning("event=gpu_fallback failed_device=%s error=%s", device, exc)
            device = "CPU"
            engine = await loop.run_in_executor(
                executor, _load_engine, core, device, threads
            )

        pool = Pool(executor, asyncio.Queue(instances), instances + size, timeout)
        pool.available.put_nowait(engine)
        app.state.pool = pool
        app.state.device = device
        log.info(
            "event=ready device=%s device_name=%r instances=%d threads=%d queue_size=%d timeout_s=%g",
            device,
            _device_label(core, device),
            instances,
            threads,
            size,
            timeout,
        )
        try:
            yield
        finally:
            del app.state.pool
            del app.state.device


app = FastAPI(title="Glyph API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """Return HTTP service liveness without acquiring an inference engine."""
    return {"status": "ok"}


def _decode(data: bytes) -> np.ndarray:
    try:
        with (
            BytesIO(data) as stream,
            closing(
                Image.open(stream, formats=("JPEG", "PNG", "WEBP", "GIF"))
            ) as image,
        ):
            image.seek(0)
            if image.width * image.height > Image.MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Image dimensions too large")
            if max(image.size) > 50 * min(image.size):
                raise HTTPException(400, "Unsupported aspect ratio")
            if "A" in image.getbands() or "transparency" in image.info:
                with (
                    image.convert("RGBA") as rgba,
                    Image.new("RGB", image.size, "white") as rgb,
                ):
                    rgb.paste(rgba, mask=rgba)
                    return np.asarray(rgb)
            with image.convert("RGB") as rgb:
                return np.asarray(rgb)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image dimensions too large") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise HTTPException(400, "Invalid JPEG, PNG, GIF or WebP image") from exc


def _recognize_tile(engine: RapidOCR, rgb: np.ndarray, x: int, y: int) -> list[Line]:
    h, w = rgb.shape[:2]
    if max(h, w) > 1920:
        scale = 1920 / max(h, w)
        rgb = cv2.resize(
            rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    sy, sx = h / rgb.shape[0], w / rgb.shape[1]
    rows, _ = engine(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return [
        Line(box=[(x + u * sx, y + v * sy) for u, v in box], text=text, score=score)
        for box, text, score in rows or []
    ]


def _bounds(line: Line) -> tuple[float, float, float, float]:
    xs, ys = zip(*line.box)
    return min(xs), min(ys), max(xs), max(ys)


def _merge_overlap(lines: list[Line], tile: list[Line], axis: int, start: int) -> None:
    # Compare only across adjacent tiles. Prefer complete lines over clipped fragments.
    candidates = {
        i: bounds
        for i, line in enumerate(lines)
        if (bounds := _bounds(line))[axis + 2] > start
    }
    for line in tile:
        left, top, right, bottom = bounds = _bounds(line)
        area = (right - left) * (bottom - top)
        if bounds[axis] < start + _OVERLAP:
            for i, (l2, t2, r2, b2) in candidates.items():
                intersection = max(0, min(right, r2) - max(left, l2)) * max(
                    0, min(bottom, b2) - max(top, t2)
                )
                other = (r2 - l2) * (b2 - t2)
                if intersection > 0.6 * min(area, other):
                    if (area, line.score) > (other, lines[i].score):
                        lines[i] = line
                    break
            else:
                lines.append(line)
        else:
            lines.append(line)


def _recognize(engine: RapidOCR, data: bytes) -> Result:
    rgb = _decode(data)
    h, w = rgb.shape[:2]
    length = max(h, w)
    if length > 2048 and length > 3.5 * min(h, w):
        lines: list[Line] = []
        for start in range(0, length, _TILE - _OVERLAP):
            if h > w:
                tile = _recognize_tile(engine, rgb[start : start + _TILE], 0, start)
            else:
                tile = _recognize_tile(engine, rgb[:, start : start + _TILE], start, 0)
            _merge_overlap(lines, tile, int(h > w), start)
            if start + _TILE >= length:
                break
        lines.sort(key=lambda line: (_bounds(line)[1], _bounds(line)[0]))
    else:
        lines = _recognize_tile(engine, rgb, 0, 0)
    return Result(text="\n".join(line.text for line in lines), lines=lines)


@app.middleware("http")
async def access_log(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Attach X-Request-ID, log /ocr timings, and map unhandled inference errors to 500."""
    if request.url.path != "/ocr":
        return await call_next(request)
    request_id = uuid4().hex
    request.state.event = "ocr"
    request.state.wait_ms = 0.0
    request.state.run_ms = 0.0
    try:
        response = await call_next(request)
    except Exception:
        log.exception(
            "event=inference_failed request_id=%s status=500 wait_ms=%.1f run_ms=%.1f",
            request_id,
            request.state.wait_ms,
            request.state.run_ms,
        )
        return JSONResponse(
            {"detail": "OCR failed"},
            status_code=500,
            headers={"X-Request-ID": request_id},
        )
    response.headers["X-Request-ID"] = request_id
    status = response.status_code
    log.log(
        logging.WARNING if status >= 400 else logging.INFO,
        "event=%s request_id=%s status=%d wait_ms=%.1f run_ms=%.1f",
        request.state.event,
        request_id,
        status,
        request.state.wait_ms,
        request.state.run_ms,
    )
    return response


@app.post("/ocr")
async def ocr(request: Request, file: UploadFile) -> Result:
    """Recognize text from a multipart `file` upload in JPEG, PNG, GIF or WebP format.

    Accepts files up to 10 MiB, 16 megapixels, and a 50:1 maximum
    aspect ratio. Returns recognized lines in top-to-bottom, left-to-right order with
    original-image pixel coordinates, or empty `text` and `lines` when no text is found.
    Raises HTTP 400 for invalid images or extreme aspect ratios, 413 when size limits
    are exceeded, and 503 with `Retry-After: 1` when the engine queue is full or times
    out.
    """
    if file.size is not None and file.size > 10 * 1024 * 1024:
        raise HTTPException(413, "File exceeds 10 MiB")
    pool: Pool = request.app.state.pool
    start = perf_counter()
    log.debug("event=acquire pending=%d capacity=%d", pool.pending, pool.capacity)
    try:
        engine = await pool.acquire()
    except HTTPException as exc:
        request.state.event = exc.detail
        raise
    finally:
        request.state.wait_ms = (perf_counter() - start) * 1000

    started = perf_counter()
    future = None
    try:
        data = await file.read()
        future = asyncio.get_running_loop().run_in_executor(
            pool.executor, _recognize, engine, data
        )
        # Cancellation cannot stop native inference; release the engine when it finishes.
        future.add_done_callback(lambda _: pool.release(engine))

        return await asyncio.shield(future)
    finally:
        if future is None:
            pool.release(engine)
        request.state.run_ms = (perf_counter() - started) * 1000
