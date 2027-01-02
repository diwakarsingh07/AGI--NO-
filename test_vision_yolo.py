"""Unit tests for Sovereign Vision Reflex (YOLO11n OpenVINO wrapper)."""
from __future__ import annotations

import unittest

from sovereign.vision_yolo import check_deps, detect_image


class VisionYoloTests(unittest.TestCase):
    def test_check_deps_reports_expected_keys(self) -> None:
        deps = check_deps()
        for k in ("ultralytics", "openvino", "cv2", "onnxruntime"):
            self.assertIn(k, deps)

    def test_detect_missing_image_graceful(self) -> None:
        res = detect_image("definitely_missing_image_xyz.jpg")
        self.assertFalse(res["ok"])
        self.assertIn("image_not_found", res["reason"])


if __name__ == "__main__":
    unittest.main()
