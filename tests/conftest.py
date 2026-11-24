from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.cvhub_vision_ocr.config.config_loader import OcrConfigLoader


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def ocr_config_path(project_root: Path) -> Path:
    """Return the shared OCR configuration file path."""
    return project_root / "config" / "ocr_config.yml"


@pytest.fixture
def ocr_config(ocr_config_path: Path) -> dict[str, Any]:
    """Load an independent OCR configuration for each test."""
    return OcrConfigLoader(ocr_config_path).load()


def _load_image(image_path: Path) -> np.ndarray:
    """Load a test image in BGR format."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Test image not found: {image_path}")

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise ValueError(f"Test image could not be decoded: {image_path}")

    return image


@pytest.fixture
def det_test_image(project_root: Path) -> np.ndarray:
    """Load a fresh detection image for each test."""
    image_path = project_root / "tests" / "assets" / "images" / "det_test.png"
    return _load_image(image_path)


@pytest.fixture
def rec_test_image(project_root: Path) -> np.ndarray:
    """Load a fresh recognition image for each test."""
    image_path = project_root / "tests" / "assets" / "images" / "rec_test.png"
    return _load_image(image_path)
