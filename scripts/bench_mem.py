"""Linux RSS regression run using the service's real CPU engine and executor."""

import asyncio
import os
import random
import resource
import sys
from io import BytesIO
from pathlib import Path
from statistics import linear_regression, mean
from threading import Event, Thread

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import _recognize, app, lifespan


def rss_mb() -> float:
    with open("/proc/self/statm") as stats:
        return int(stats.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def sample(kind: str, rng: random.Random) -> bytes:
    if kind == "long":
        size = (720, 10000)
    elif kind == "gif":
        size = (640, 480)
    else:
        size = (rng.randint(360, 2600), rng.randint(360, 2600))
    with Image.new("RGB", size, "white") as image, BytesIO() as buf:
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=32)
        for y in range(30, size[1] - 40, 240):
            draw.text(
                (20, y), f"Glyph {rng.randrange(100000)}", font=font, fill="black"
            )
        if kind == "gif":
            with Image.new("RGB", size, "blue") as second:
                image.save(
                    buf, "GIF", save_all=True, append_images=[second], duration=100
                )
        else:
            image.save(buf, "PNG", compress_level=1)
        return buf.getvalue()


async def run() -> None:
    os.environ["OCR_DEVICE"] = "CPU"
    rng = random.Random(42)
    cases = ["random"] * 200 + ["long"] * 20 + ["gif"] * 10
    rng.shuffle(cases)
    values = []
    peaks = []

    def monitor(stop: Event) -> None:
        while not stop.wait(0.005):
            peaks[-1] = max(peaks[-1], rss_mb())

    async with lifespan(app):
        pool = app.state.pool
        loop = asyncio.get_running_loop()
        for i, kind in enumerate(cases, 1):
            data = sample(kind, rng)
            engine = await pool.acquire()
            if kind == "long":
                peaks.append(rss_mb())
                stop = Event()
                sampler = Thread(target=monitor, args=(stop,))
                sampler.start()
            try:
                result = await loop.run_in_executor(
                    pool.executor, _recognize, engine, data
                )
                if not result.lines:
                    raise RuntimeError(f"No text recognized for case {i} ({kind})")
            finally:
                pool.release(engine)
                if kind == "long":
                    stop.set()
                    sampler.join()
            values.append(rss_mb())
            if i % 20 == 0 or i == len(cases):
                print(
                    f"requests={i} rss_mb={values[-1]:.1f} long_peak_mb={max(peaks, default=0):.1f}",
                    flush=True,
                )

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    steady = values[50:]
    slope = linear_regression(range(len(steady)), steady).slope
    growth = mean(steady[-40:]) - mean(steady[:40])
    print(
        f"warmup=50 slope_mb_per_request={slope:.3f} growth_mb={growth:.1f} process_peak_mb={peak:.1f} long_peak_mb={max(peaks):.1f}"
    )
    if peak > 2560 or (growth > 128 and slope > 0.5):
        raise SystemExit("RSS budget or post-warmup growth threshold exceeded")


if __name__ == "__main__":
    asyncio.run(run())
