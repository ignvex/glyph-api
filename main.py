"""FastAPI OCR service backed by RapidOCR and OpenVINO on CPU or Intel GPU."""

import asyncio
import hashlib
import logging
import math
import os
import re
import traceback
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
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
_SESSION_TARGET: ContextVar[tuple[ov.Core, dict[str, str]] | None] = ContextVar(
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


def _flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name, str(default)).lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name} must be true or false")
    return value in {"true", "1"}


def _det_side() -> int:
    side = _integer("OCR_DET_SIDE", 1920, 320)
    if side > 1920 or side % 32:
        raise ValueError("OCR_DET_SIDE must be a multiple of 32 from 320 to 1920")
    return side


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


def _stage_device(stage: str) -> str:
    return os.getenv(f"OCR_{stage.upper()}_DEVICE", "").strip().upper()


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
        kind = os.getenv("OCR_CORE_TYPE", "AUTO").strip().upper()
        if kind not in {"AUTO", "P", "E"}:
            raise ValueError("OCR_CORE_TYPE must be AUTO, P or E")
        if kind != "AUTO":
            props["SCHEDULING_CORE_TYPE"] = kind + "CORE_ONLY"
        if "OCR_CPU_PINNING" in os.environ:
            props["ENABLE_CPU_PINNING"] = "YES" if _flag("OCR_CPU_PINNING") else "NO"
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
    targets = [device, *(_stage_device(stage) for stage in ("det", "cls", "rec"))]
    if any("GPU" in value or value == "AUTO" for value in targets) and _device_present(
        "GPU", available
    ):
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

    stage = next(key for key in ("det", "cls", "rec") if key in model_path.stem.lower())
    override = os.getenv(f"OCR_{stage.upper()}_MODEL")
    if override:
        model_path = Path(override)
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
    target = _SESSION_TARGET.get()
    if target is None:
        core = ov.Core()
        device = "CPU"
        _configure_core(core, ["CPU"], device, _integer("OCR_NUM_THREADS", 4), "")
    else:
        core, devices = target
        device = devices[stage]

    model = core.read_model(str(model_path))
    static = stage == "det" and _flag("OCR_STATIC_DET")
    side = _det_side()
    if static:
        model.reshape([1, 3, side, side])
    try:
        compiled = core.compile_model(model=model, device_name=device)
    except RuntimeError as exc:
        if (
            _stage_device(stage) != "AUTO"
            or device != "GPU"
            or not _device_present("CPU", core.available_devices)
        ):
            raise
        log.warning("event=gpu_fallback stage=%s error=%s", stage, exc)
        device = "CPU"
        compiled = core.compile_model(model=model, device_name=device)
    log.info(
        "event=model stage=%s device=%s model=%s static=%s",
        stage,
        device,
        model_path.name,
        static,
    )
    request = compiled.create_infer_request()
    bucket_width = stage == "rec" and _flag("OCR_BUCKET_REC", "GPU" in device)

    def _infer(input_content: np.ndarray) -> np.ndarray:
        tensor = _pad_rec_width(input_content) if bucket_width else input_content
        if static:
            h, w = tensor.shape[-2:]
            tensor = np.pad(tensor, ((0, 0), (0, 0), (0, side - h), (0, side - w)))
        try:
            # Synchronous request. OpenVINO copies incompatible/read-only arrays.
            request.infer([tensor], share_inputs=True, share_outputs=True)
            output = request.get_output_tensor().data
            return output[:, :, :h, :w] if static else output
        except Exception as exc:
            raise OpenVIONError(traceback.format_exc()) from exc

    return _infer


for _module in (infer_engine, ocr_utils, text_detect, text_cls, text_recognize):
    vars(_module)["OpenVINOInferSession"] = _create_session


class DetectorInput:
    """RapidOCR postprocessing maps the probability map back to the crop source."""

    def __init__(self, side: int):
        self.side = side
        # Match the pinned PP-OCR detector's (x / 255 - .5) / .5 exactly.
        self.lut = np.arange(256, dtype=np.float32) * np.float32(1 / 255) * 2 - 1

    def __call__(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        ratio = min(1.0, self.side / max(h, w))
        width = max(32, round(w * ratio / 32) * 32)
        height = max(32, round(h * ratio / 32) * 32)
        if (width, height) != (w, h):
            image = cv2.resize(image, (width, height))
        tensor = np.empty((1, 3, height, width), np.float32)
        for dest, channel in zip(tensor[0], cv2.split(image)):
            cv2.LUT(channel, self.lut, dst=dest)
        return tensor


def _load_engine(core: ov.Core, device: str, threads: int) -> RapidOCR:
    devices = {}
    for stage in ("det", "cls", "rec"):
        value = _stage_device(stage)
        devices[stage] = (
            _resolve_device(value, core.available_devices) if value else device
        )
    token = _SESSION_TARGET.set((core, devices))
    try:
        engine = RapidOCR(
            inference_num_threads=threads,
            det_limit_type="max",
            use_cls=_flag("OCR_USE_CLS", True),
            rec_batch_num=_integer("OCR_REC_BATCH", 6),
            cls_batch_num=_integer("OCR_CLS_BATCH", 6),
        )
        engine.max_side_len = _integer("OCR_CROP_SIDE", 1920, 1920)
        if engine.max_side_len > 3840:
            raise ValueError("OCR_CROP_SIDE cannot exceed 3840")
        preprocess = DetectorInput(_det_side())
        engine.text_det.get_preprocess = lambda _: preprocess
        if _flag("OCR_WARMUP"):
            sample = np.full((160, 480, 3), 255, dtype=np.uint8)
            cv2.putText(
                sample, "Glyph", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3
            )
            engine(sample)
        return engine
    finally:
        _SESSION_TARGET.reset(token)


@dataclass
class ResultCache:
    """Bound the serialized payload and entry count. Only the event loop mutates it."""

    budget: int
    ttl: int
    entries: OrderedDict[bytes, tuple[float, bytes]] = field(
        default_factory=OrderedDict
    )
    used: int = 0

    def get(self, key: bytes) -> Result | None:
        if key not in self.entries:
            return None
        expires, data = self.entries[key]
        if expires <= perf_counter():
            self.used -= len(data)
            del self.entries[key]
            return None
        self.entries.move_to_end(key)
        return Result.model_validate_json(data)

    def put(self, key: bytes, result: Result) -> None:
        if not self.budget:
            return
        data = result.model_dump_json().encode()
        if len(data) > self.budget:
            return
        if key in self.entries:
            self.used -= len(self.entries.pop(key)[1])
        while self.used + len(data) > self.budget or len(self.entries) >= 256:
            self.used -= len(self.entries.popitem(last=False)[1][1])
        self.entries[key] = (perf_counter() + self.ttl, data)
        self.used += len(data)


@dataclass
class Pool:
    """Bounded async pool of RapidOCR engines with request queue backpressure."""

    executor: ThreadPoolExecutor
    available: asyncio.Queue[RapidOCR]
    capacity: int
    timeout: float
    cache: ResultCache
    coalesce: bool
    flights: dict[bytes, asyncio.Future[Result | None]] = field(default_factory=dict)
    admitted: int = 0
    pending: int = 0

    async def acquire(self, deadline: float | None = None) -> RapidOCR:
        """Acquire an idle OCR engine or raise HTTP 503 on full queue or timeout.

        Callers must return every acquired engine via release after native inference
        finishes.
        """
        if self.pending >= self.capacity:
            raise HTTPException(503, "queue_full", headers={"Retry-After": "1"})
        self.pending += 1
        try:
            async with asyncio.timeout_at(
                deadline
                if deadline is not None
                else asyncio.get_running_loop().time() + self.timeout
            ):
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

        cache = ResultCache(
            _integer("OCR_RESULT_CACHE_MB", 0, 0) * 1024**2,
            _integer("OCR_RESULT_TTL", 60),
        )
        pool = Pool(
            executor,
            asyncio.Queue(instances),
            instances + size,
            timeout,
            cache,
            _flag("OCR_COALESCE", True),
        )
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


def _long(w: int, h: int) -> bool:
    return max(w, h) > 2048 and max(w, h) > 3.5 * min(w, h)


def _decode(data: bytes) -> tuple[np.ndarray, int, int]:
    """Return contiguous BGR and original dimensions, even for reduced JPEGs."""
    try:
        with (
            BytesIO(data) as stream,
            closing(
                Image.open(stream, formats=("JPEG", "PNG", "WEBP", "GIF"))
            ) as image,
        ):
            w, h = image.size
            if w * h > Image.MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Image dimensions too large")
            if max(w, h) > 50 * min(w, h):
                raise HTTPException(400, "Unsupported aspect ratio")
            if (
                image.format in {"JPEG", "PNG"}
                and image.mode == "RGB"
                and "transparency" not in image.info
                and not getattr(image, "is_animated", False)
            ):
                flags = cv2.IMREAD_COLOR
                if (
                    image.format == "JPEG"
                    and not _long(w, h)
                    and _flag("OCR_JPEG_REDUCE")
                ):
                    limit = _integer("OCR_CROP_SIDE", 1920)
                    if max(h, w) >= limit * 2:
                        flags = cv2.IMREAD_REDUCED_COLOR_2
                decoded = cv2.imdecode(
                    np.frombuffer(data, np.uint8), flags | cv2.IMREAD_IGNORE_ORIENTATION
                )
                if decoded is None:
                    raise ValueError("Decode failed")
                return decoded, w, h
            image.seek(0)
            if "A" in image.getbands() or "transparency" in image.info:
                with (
                    image.convert("RGBA") as rgba,
                    Image.new("RGB", image.size, "white") as rgb,
                ):
                    rgb.paste(rgba, mask=rgba)
                    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), w, h
            with image.convert("RGB") as rgb:
                return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), w, h
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image dimensions too large") from exc
    except (OSError, ValueError, SyntaxError, EOFError, cv2.error) as exc:
        raise HTTPException(400, "Invalid JPEG, PNG, GIF or WebP image") from exc


def _recognize_tile(
    engine: RapidOCR,
    bgr: np.ndarray,
    x: int,
    y: int,
    original: tuple[int, int] | None = None,
) -> list[Line]:
    h, w = bgr.shape[:2]
    if _flag("OCR_SKIP_BLANK", True) and not cv2.meanStdDev(bgr)[1].any():
        return []
    limit = _integer("OCR_CROP_SIDE", 1920)
    if max(h, w) > limit:
        scale = limit / max(h, w)
        bgr = cv2.resize(
            bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    if original:
        w, h = original
    sy, sx = h / bgr.shape[0], w / bgr.shape[1]
    rows, timing = engine(bgr)
    if timing:
        log.debug(
            "event=tile x=%d y=%d det_ms=%.2f cls_ms=%.2f rec_ms=%.2f",
            x,
            y,
            *(t * 1000 for t in timing),
        )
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
    start = perf_counter()
    bgr, w, h = _decode(data)
    log.debug(
        "event=decode width=%d height=%d decode_ms=%.2f",
        w,
        h,
        1000 * (perf_counter() - start),
    )
    length = max(h, w)
    if _long(w, h):
        lines: list[Line] = []
        for start in range(0, length, _TILE - _OVERLAP):
            if h > w:
                tile = _recognize_tile(engine, bgr[start : start + _TILE], 0, start)
            else:
                tile = _recognize_tile(engine, bgr[:, start : start + _TILE], start, 0)
            _merge_overlap(lines, tile, int(h > w), start)
            if start + _TILE >= length:
                break
        lines.sort(key=lambda line: (_bounds(line)[1], _bounds(line)[0]))
    else:
        lines = _recognize_tile(engine, bgr, 0, 0, (w, h))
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
    if pool.admitted >= pool.capacity:
        request.state.event = "queue_full"
        raise HTTPException(503, "queue_full", headers={"Retry-After": "1"})
    pool.admitted += 1
    try:
        return await _dispatch(pool, request, file)
    except HTTPException as exc:
        if exc.status_code == 503:
            request.state.event = exc.detail
        raise
    finally:
        pool.admitted -= 1


async def _dispatch(pool: Pool, request: Request, file: UploadFile) -> Result:
    start = perf_counter()
    key = None
    shared = None
    loop = asyncio.get_running_loop()
    deadline = loop.time() + pool.timeout
    if pool.coalesce or pool.cache.budget:
        digest = hashlib.sha256()
        while chunk := await file.read(256 * 1024):
            digest.update(chunk)
        await file.seek(0)
        key = digest.digest()
        cached = pool.cache.get(key)
        if cached is not None:
            request.state.event = "cache_hit"
            request.state.wait_ms = (perf_counter() - start) * 1000
            return cached
        if pool.coalesce:
            while key in pool.flights:
                try:
                    async with asyncio.timeout_at(deadline):
                        result = await asyncio.shield(pool.flights[key])
                except TimeoutError as exc:
                    raise HTTPException(
                        503, "queue_timeout", headers={"Retry-After": "1"}
                    ) from exc
                finally:
                    request.state.wait_ms = (perf_counter() - start) * 1000
                if result is not None:
                    request.state.event = "coalesced"
                    return result
            shared = pool.flights[key] = loop.create_future()

    def finish(result: Result | None) -> None:
        if shared is not None:
            del pool.flights[key]
            shared.set_result(result)
        if key is not None and result is not None:
            pool.cache.put(key, result)

    engine = None
    try:
        engine = await pool.acquire(deadline)
        request.state.wait_ms = (perf_counter() - start) * 1000
        started = perf_counter()
        data = await file.read()
        future = loop.run_in_executor(pool.executor, _recognize, engine, data)
    except BaseException:
        if engine is not None:
            pool.release(engine)
        finish(None)
        request.state.wait_ms = (perf_counter() - start) * 1000
        raise

    def done(task: asyncio.Future[Result]) -> None:
        # Client cancellation cannot stop the native request or release its engine.
        pool.release(engine)
        finish(None if task.cancelled() or task.exception() else task.result())

    future.add_done_callback(done)
    try:
        return await asyncio.shield(future)
    finally:
        request.state.run_ms = (perf_counter() - started) * 1000
