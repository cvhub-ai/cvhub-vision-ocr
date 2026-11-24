from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class ImageInput:
    image_id: str
    data: bytes
    mime_type: str
    filename: str = ""


@dataclass(frozen=True, slots=True)
class OcrOptions:
    language: str = ""


@dataclass(frozen=True, slots=True)
class TextRegion:
    vertices: tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
    ]
    detection_confidence: float
    text: str
    recognition_confidence: float


@dataclass(frozen=True, slots=True)
class ImageResult:
    image_width: int
    image_height: int
    regions: list[TextRegion]
    processing_time_ms: int
    pipeline_version: str


class ItemErrorCode(StrEnum):
    INVALID_IMAGE = "invalid_image"
    UNSUPPORTED_FORMAT = "unsupported_format"
    IMAGE_TOO_LARGE = "image_too_large"
    PROCESSING_FAILED = "processing_failed"


@dataclass(frozen=True, slots=True)
class ItemError:
    code: ItemErrorCode
    message: str


@dataclass(frozen=True, slots=True)
class BatchItemOutcome:
    image_id: str
    result: ImageResult | None = None
    error: ItemError | None = None


@dataclass(frozen=True, slots=True)
class ServiceCapabilities:
    service_name: str
    service_version: str
    pipeline_version: str
    supported_mime_types: tuple[str, ...]
    max_image_width: int
    max_image_height: int
    max_image_size_bytes: int
    max_batch_size: int
    supports_batch_processing: bool
