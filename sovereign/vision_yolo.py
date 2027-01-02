"""Sovereign Vision Reflex: YOLO11n (Intel OpenVINO INT8 @ 320px).

Fast offline object-detection "eyes" for JARVIS:
  - Exports `yolo11n.pt` -> OpenVINO INT8 @ imgsz=320 (~3-6 MB, 20-50 FPS on Intel CPU/iGPU)
  - Detects 80 COCO object classes with exact bounding boxes & confidence scores
  - Supports single-image inspection or live webcam feed (`--camera 0`)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


DEFAULT_MODEL_DIR = Path("sovereign/models/vision")
DEFAULT_PT = DEFAULT_MODEL_DIR / "yolo11n.pt"
DEFAULT_OV_DIR = DEFAULT_MODEL_DIR / "yolo11n_int8_openvino_model"


def check_deps() -> dict[str, Any]:
    status: dict[str, Any] = {}
    for pkg in ("ultralytics", "openvino", "cv2", "onnxruntime"):
        try:
            m = __import__(pkg)
            status[pkg] = {"installed": True, "version": getattr(m, "__version__", "ok")}
        except ImportError:
            status[pkg] = {"installed": False, "version": None}
    return status


def export_openvino_int8(
    pt_path: Path | str = DEFAULT_PT,
    imgsz: int = 320,
) -> dict[str, Any]:
    """Download/load yolo11n.pt and export Intel OpenVINO INT8 model at imgsz=320."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: pip install ultralytics openvino"
        ) from exc

    pt = Path(pt_path)
    pt.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(pt if pt.is_file() else "yolo11n.pt"))
    exported = model.export(format="openvino", int8=True, imgsz=imgsz)
    return {
        "exported_path": str(exported),
        "imgsz": imgsz,
        "int8": True,
    }


def detect_image(
    image_path: Path | str,
    model_path: Path | str | None = None,
    imgsz: int = 320,
    conf: float = 0.35,
) -> dict[str, Any]:
    """Run YOLO11n detection on a single image and return structured detections."""
    img = Path(image_path)
    if not img.is_file():
        return {"ok": False, "reason": f"image_not_found:{img}"}

    try:
        from ultralytics import YOLO
    except ImportError:
        return {
            "ok": False,
            "reason": "missing_ultralytics: run `pip install ultralytics openvino`",
        }

    chosen = Path(model_path) if model_path else (
        DEFAULT_OV_DIR if DEFAULT_OV_DIR.is_dir() else (DEFAULT_PT if DEFAULT_PT.is_file() else Path("yolo11n.pt"))
    )
    t0 = time.perf_counter()
    model = YOLO(str(chosen), task="detect")
    results = model.predict(source=str(img), imgsz=imgsz, conf=conf, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    dets: list[dict[str, Any]] = []
    if results:
        r0 = results[0]
        names = r0.names
        for b in r0.boxes:
            cls_id = int(b.cls[0].item())
            xyxy = [round(float(v), 1) for v in b.xyxy[0].tolist()]
            dets.append({
                "label": names.get(cls_id, str(cls_id)),
                "conf": round(float(b.conf[0].item()), 4),
                "box_xyxy": xyxy,
            })

    return {
        "ok": True,
        "model": str(chosen),
        "imgsz": imgsz,
        "count": len(dets),
        "detections": dets,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def run_camera(
    cam_index: int = 0,
    model_path: Path | str | None = None,
    imgsz: int = 320,
    conf: float = 0.35,
) -> None:
    """Live webcam detection window (press 'q' to quit)."""
    import cv2
    from ultralytics import YOLO

    chosen = Path(model_path) if model_path else (
        DEFAULT_OV_DIR if DEFAULT_OV_DIR.is_dir() else (DEFAULT_PT if DEFAULT_PT.is_file() else Path("yolo11n.pt"))
    )
    model = YOLO(str(chosen), task="detect")
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {cam_index}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            res = model.predict(source=frame, imgsz=imgsz, conf=conf, verbose=False)
            fps = 1.0 / max(1e-6, time.perf_counter() - t0)
            annotated = res[0].plot()
            cv2.putText(
                annotated, f"Sovereign Vision | {fps:.1f} FPS | imgsz={imgsz}",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2,
            )
            cv2.imshow("JARVIS Vision (YOLO11n OpenVINO)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--export-ov", action="store_true")
    ap.add_argument("--image", help="Path to image file for detection")
    ap.add_argument("--camera", type=int, default=None, help="Webcam index (e.g. 0)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    if args.status:
        print(json.dumps(check_deps(), indent=2))
        return
    if args.export_ov:
        print(json.dumps(export_openvino_int8(imgsz=args.imgsz), indent=2))
        return
    if args.image:
        print(json.dumps(detect_image(args.image, model_path=args.model, imgsz=args.imgsz, conf=args.conf), indent=2))
        return
    if args.camera is not None:
        run_camera(cam_index=args.camera, model_path=args.model, imgsz=args.imgsz, conf=args.conf)
        return
    print(json.dumps(check_deps(), indent=2))


if __name__ == "__main__":
    main()
