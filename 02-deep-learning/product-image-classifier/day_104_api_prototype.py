import io
import json
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import torch

from day_100_preprocessing import preprocess_pil_image
from day_102_training import main as run_training_main
from day_103_evaluation import load_classifier_from_checkpoint


class ProductClassifierService:
    """Encapsulates model weights, preprocessing metadata, and image inference."""

    def __init__(
        self,
        checkpoint_path: str | Path = "artifacts/product_classifier_best.pt",
        device: torch.device | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not self.checkpoint_path.exists():
            run_training_main()

        (
            self.model,
            self.label_to_idx,
            self.idx_to_label,
            self.mean,
            self.std,
            self.img_size,
            ckpt_meta,
        ) = load_classifier_from_checkpoint(self.checkpoint_path, device=self.device)

        self.model.eval()
        self.checkpoint_epoch = int(ckpt_meta.get("epoch", 0))
        self.checkpoint_val_acc = float(ckpt_meta.get("val_acc", 0.0))

    def health_status(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "device": str(self.device),
            "img_size": self.img_size,
            "categories": [self.idx_to_label[i] for i in range(len(self.idx_to_label))],
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_epoch": self.checkpoint_epoch,
            "checkpoint_val_acc": round(self.checkpoint_val_acc, 4),
        }

    @torch.no_grad()
    def predict_bytes(self, image_bytes: bytes, top_k: int = 4) -> dict[str, Any]:
        """Validates raw image bytes, runs preprocessing + CNN inference, and returns predictions."""
        if not image_bytes:
            raise ValueError("Uploaded image payload is empty.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                pil_rgb = opened.convert("RGB").copy()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Invalid or unreadable image file: {exc}") from exc

        tensor_chw = preprocess_pil_image(
            pil_rgb,
            img_size=self.img_size,
            mean=self.mean,
            std=self.std,
        )
        batch_x = tensor_chw.unsqueeze(0).to(self.device)

        logits = self.model(batch_x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

        k = max(1, min(int(top_k), probs.shape[0]))
        top_probs, top_indices = torch.topk(probs, k=k, dim=0)

        predictions = [
            {
                "class_id": int(idx),
                "category": self.idx_to_label[int(idx)],
                "confidence": round(float(prob), 4),
            }
            for prob, idx in zip(top_probs.tolist(), top_indices.tolist())
        ]

        return {
            "predicted_category": predictions[0]["category"],
            "confidence": predictions[0]["confidence"],
            "predictions": predictions,
        }


def create_fastapi_app(service: ProductClassifierService) -> Any:
    """Builds a FastAPI app when fastapi/python-multipart are available."""
    from fastapi import FastAPI, File, HTTPException, Query, UploadFile

    app = FastAPI(title="AI Product Image Classifier API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return service.health_status()

    @app.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        top_k: int = Query(default=4, ge=1, le=10),
    ) -> dict[str, Any]:
        raw_bytes = await file.read()
        try:
            return service.predict_bytes(raw_bytes, top_k=top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def run_stdlib_server(service: ProductClassifierService, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Fallback HTTP server using Python's standard library (no extra packages required)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    class ClassifierHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, service.health_status())
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/predict":
                self._send_json(404, {"error": "Not found"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            qs = parse_qs(parsed.query)
            top_k = int(qs.get("top_k", ["4"])[0])

            try:
                result = service.predict_bytes(raw_body, top_k=top_k)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), ClassifierHandler)
    print(f"Serving stdlib classifier API on http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _sample_png_bytes(img_size: int = 64) -> bytes:
    """Creates valid in-memory PNG bytes for local smoke testing."""
    img = Image.new("RGB", (img_size, img_size), color=(210, 140, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    service = ProductClassifierService(checkpoint_path="artifacts/product_classifier_best.pt")

    print("--- Day 104: AI Product Image Classifier API Prototype ---")
    print("Health check:", json.dumps(service.health_status(), indent=2))

    sample_bytes = _sample_png_bytes(img_size=service.img_size)
    sample_pred = service.predict_bytes(sample_bytes, top_k=4)
    print("\nSample /predict payload result:", json.dumps(sample_pred, indent=2))

    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401

        app = create_fastapi_app(service)
        print("\nFastAPI app ready (`uvicorn day_104_api_prototype:app --reload` or start server).")
    except ImportError:
        print("\nFastAPI/uvicorn not installed; `run_stdlib_server(service)` is ready for local HTTP serving.")