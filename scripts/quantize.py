"""Offline NNCF calibration on actual OCR stage inputs, one model per invocation."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import nncf
import numpy as np
import openvino as ov
import rapidocr_openvino

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["det", "rec", "cls"])
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    if args.limit < 1 or args.output.suffix != ".xml":
        parser.error("Choose a positive sample count and .xml output")
    if args.output.exists() or args.output.with_suffix(".bin").exists():
        parser.error("Choose an unused output path")
    if main._flag("OCR_STATIC_DET"):
        parser.error("Calibrate dynamically before enabling static detection")
    core = ov.Core()
    main.cv2.setNumThreads(1)
    main._configure_core(core, core.available_devices, "CPU", 4, "")
    engine = main._load_engine(core, "CPU", 4)
    stage = getattr(engine, "text_" + args.stage)
    attr = "session" if args.stage == "rec" else "infer"
    infer = getattr(stage, attr)
    models = Path(rapidocr_openvino.__file__).parent / "models"
    source = os.getenv(f"OCR_{args.stage.upper()}_MODEL") or str(
        next(models.glob("*_" + args.stage + "_infer.onnx"))
    )
    with tempfile.TemporaryDirectory() as temp:
        files = []

        def collect(tensor):
            if len(files) < args.limit:
                dest = Path(temp) / f"{len(files)}.npy"
                np.save(dest, tensor)
                files.append(dest)
            return infer(tensor)

        setattr(stage, attr, collect)
        for path in sorted(args.images.iterdir()):
            if len(files) >= args.limit:
                break
            if path.suffix.lower() in {".jpg", ".jpeg", ".webp", ".gif", ".png"}:
                main._recognize(engine, path.read_bytes())
        if not files:
            parser.error("No samples reached the requested stage")
        print(f"Calibrating {source} on {len(files)} batches")
        model = nncf.quantize(
            core.read_model(source),
            nncf.Dataset(files, np.load),
            subset_size=len(files),
            preset=nncf.QuantizationPreset.MIXED,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(model, str(args.output), compress_to_fp16=False)


if __name__ == "__main__":
    run()
