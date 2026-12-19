import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from main import app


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


def check() -> None:
    with TestClient(app) as client:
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

    _check_invalid_instances()
    _check_no_queue(png.getvalue())


if __name__ == "__main__":
    check()
