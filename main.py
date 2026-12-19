import asyncio
import logging
import math
import os
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
from rapidocr_openvino import RapidOCR

log = logging.getLogger("glyph")
log.addHandler(logging.StreamHandler())
log.propagate = False
log.handlers[0].setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))


class Line(BaseModel):
    text: str
    score: float
    box: list[tuple[float, float]]


class Result(BaseModel):
    text: str
    lines: list[Line]


def _integer(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, str(default))
    if not raw.isdecimal() or int(raw) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(raw)


@dataclass
class Pool:
    available: asyncio.Queue[RapidOCR]
    capacity: int
    timeout: float
    pending: int = 0

    async def acquire(self) -> RapidOCR:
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
        self.available.task_done()
        self.available.put_nowait(engine)
        self.pending -= 1


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR")
    log.setLevel(level)
    instances = _integer("OCR_INSTANCES", 1)
    cpus = os.cpu_count() or 1
    threads = _integer("OCR_NUM_THREADS", min(2, cpus))
    if threads > cpus:
        raise ValueError(f"OCR_NUM_THREADS cannot exceed {cpus} CPUs")
    size = _integer("OCR_QUEUE_SIZE", 8, minimum=0)
    try:
        timeout = float(os.getenv("OCR_QUEUE_TIMEOUT", "15"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError
    except ValueError:
        raise ValueError("OCR_QUEUE_TIMEOUT must be positive finite seconds") from None

    cv2.setNumThreads(1)
    pool = Pool(asyncio.Queue(instances), instances + size, timeout)
    log.info("event=loading instances=%d threads=%d", instances, threads)
    for _ in range(instances):
        engine = await asyncio.to_thread(RapidOCR, inference_num_threads=threads)
        pool.available.put_nowait(engine)
    app.state.pool = pool
    log.info(
        "event=ready instances=%d threads=%d queue_size=%d timeout_s=%g",
        instances,
        threads,
        size,
        timeout,
    )
    yield
    del app.state.pool


app = FastAPI(title="Glyph API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def _decode(data: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 16_000_000 or max(image.size) > 8192:
                raise HTTPException(413, "Image dimensions too large")
            if max(image.size) > 50 * min(image.size):
                raise HTTPException(400, "Unsupported aspect ratio")
            # Composite onto white before converting to BGR for RapidOCR.
            rgb = Image.new("RGB", image.size, "white")
            rgba = image.convert("RGBA")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            return np.asarray(rgb)[:, :, ::-1].copy()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image dimensions too large") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Invalid JPEG, PNG or WebP image") from exc


def _recognize(engine: RapidOCR, data: bytes) -> Result:
    rows, _ = engine(_decode(data))
    lines = [Line(box=box, text=text, score=score) for box, text, score in rows or []]
    return Result(text="\n".join(line.text for line in lines), lines=lines)


@app.middleware("http")
async def access_log(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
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
    """Recognize text in a JPEG, PNG or WebP image."""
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
            None, _recognize, engine, data
        )
        # Cancellation cannot stop native inference; release the engine when it finishes.
        future.add_done_callback(lambda _: pool.release(engine))

        return await asyncio.shield(future)
    finally:
        if future is None:
            pool.release(engine)
        request.state.run_ms = (perf_counter() - started) * 1000
