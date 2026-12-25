"""Measure uncached OCR end-to-end and per-stage latency, accuracy and memory."""

import argparse
import json
import os
import resource
import sys
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def samples(font_path=None):
    for name, size, step, font_size in [
        ("sparse", (1920, 1080), 240, 32),
        ("dense", (1080, 1920), 55, 32),
        ("long", (720, 10000), 240, 32),
        ("small", (1500, 900), 65, 16),
        ("jpeg", (3840, 2160), 210, 52),
        ("blank", (720, 10000), 0, 32),
    ]:
        with Image.new("RGB", size, "white") as img, BytesIO() as buf:
            draw = ImageDraw.Draw(img)
            font = (
                ImageFont.truetype(font_path, font_size)
                if font_path
                else ImageFont.load_default(size=font_size)
            )
            lines = []
            for y in range(20, size[1] - font_size - 8, step) if step else ():
                text = (
                    f"订单编号 {y} 合计 123.45"
                    if font_path
                    else f"Glyph order {y} subtotal 123.45"
                )
                lines.append(text)
                draw.text((20, y), text, font=font, fill="black")
            img.save(buf, "JPEG" if name == "jpeg" else "PNG")
            yield name, buf.getvalue(), "\n".join(lines)


def dataset(directory):
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
            yield (
                path.name,
                path.read_bytes(),
                path.with_suffix(".txt").read_text().rstrip(),
            )


def edits(a, b):
    if a == b:
        return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--font", help="Chinese TrueType font for synthetic cases")
    parser.add_argument(
        "--data", type=Path, help="images and same-stem .txt ground truth"
    )
    parser.add_argument("--cases", nargs="+")
    parser.add_argument(
        "--max-cer",
        type=float,
        help="Fail if whitespace-normalized character error rate exceeds this fraction",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    main.cv2.setNumThreads(1)
    core = main.ov.Core()
    available = list(core.available_devices)
    device = main._resolve_device(os.getenv("OCR_DEVICE", "CPU").upper(), available)
    threads = main._integer("OCR_NUM_THREADS", 4)
    main._configure_core(core, available, device, threads, "")
    start = perf_counter()
    engine = main._load_engine(core, device, threads)
    print(
        json.dumps(
            {
                "device": device,
                "threads": threads,
                "load_ms": round((perf_counter() - start) * 1000),
                "settings": {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    in {
                        "OCR_CPU_PINNING",
                        "OCR_CLS_BATCH",
                        "OCR_REC_MODEL",
                        "OCR_CLS_MODEL",
                        "OCR_REC_DEVICE",
                        "OCR_CLS_DEVICE",
                        "OCR_JPEG_REDUCE",
                        "OCR_BUCKET_REC",
                        "OCR_CROP_SIDE",
                        "OCR_NUM_STREAMS",
                        "OCR_SKIP_BLANK",
                        "OCR_WARMUP",
                        "OCR_CORE_TYPE",
                        "OCR_REC_BATCH",
                        "OCR_DET_SIDE",
                        "OCR_USE_CLS",
                        "OCR_DET_DEVICE",
                        "OCR_DET_MODEL",
                        "OCR_STATIC_DET",
                    }
                },
            }
        ),
        flush=True,
    )
    timings = {}

    def timed(fn, key):
        def call(*args, **kwargs):
            start = perf_counter()
            out = fn(*args, **kwargs)
            timings[key] = timings.get(key, 0) + (perf_counter() - start) * 1000
            return out

        return call

    main._decode = timed(main._decode, "decode")
    for key in ("text_det", "text_cls", "text_rec"):
        setattr(engine, key, timed(getattr(engine, key), key))
    cases = dataset(args.data) if args.data else samples(args.font)
    total_chars = total_errors = count = 0
    for name, data, truth in cases:
        if args.cases and name not in args.cases:
            continue
        count += 1
        main._recognize(engine, data)
        records = []
        for _ in range(args.repeat):
            timings.clear()
            result = timed(main._recognize, "total")(engine, data)
            records.append(timings.copy())
        times = [r["total"] for r in records]
        stats = {
            k + "_ms": round(median(r.get(k, 0) for r in records), 2) for k in timings
        }
        expected = "".join(truth.split())
        actual = "".join(result.text.split())
        errors = edits(expected, actual)
        total_errors += errors
        total_chars += len(expected)
        print(
            json.dumps(
                dict(
                    case=name,
                    **stats,
                    p95_ms=round(float(np.percentile(times, 95)), 2),
                    rps=round(1000 * len(times) / sum(times), 2),
                    peak_mb=round(
                        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                    ),
                    lines=len(result.lines),
                    chars=len(expected),
                    errors=errors,
                    exact=result.text == truth,
                )
            ),
            flush=True,
        )
    if not count:
        parser.error("No matching images")
    cer = total_errors / max(1, total_chars)
    print(
        json.dumps(
            {
                "cases": count,
                "normalized_cer": cer,
                "errors": total_errors,
                "chars": total_chars,
            }
        )
    )
    if args.max_cer is not None and cer > args.max_cer:
        raise SystemExit("Character error rate exceeds threshold")


if __name__ == "__main__":
    run()
