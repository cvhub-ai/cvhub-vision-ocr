from __future__ import annotations

import logging
import threading
from time import perf_counter
from typing import TYPE_CHECKING

from src.__version__ import PIPELINE_VERSION, SERVICE_VERSION

from src.cvhub_vision_ocr.config.settings import (
    MAX_BATCH_SIZE,
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_SIZE_BYTES,
    MAX_IMAGE_WIDTH,
    SERVICE_NAME,
)
from src.cvhub_vision_ocr.services.contracts import (
    BatchItemOutcome,
    ImageInput,
    ImageResult,
    ItemError,
    ItemErrorCode,
    OcrOptions,
    ServiceCapabilities,
    TextRegion,
)
from src.cvhub_vision_ocr.services.exceptions import (
    ImageTooLargeError,
    InvalidImageError,
    InvalidOcrRequestError,
    OcrProcessingError,
    UnsupportedFormatError,
)
from src.cvhub_vision_ocr.services.image_handler import ImageHandler
from src.shared.constants.constants import SUPPORTED_IMAGE_MIME_TYPES

if TYPE_CHECKING:
    from src.cvhub_vision_ocr.ocr.pipeline.pipeline import OcrPipeline

logger = logging.getLogger(__name__)


class OcrService:
    """Application service for OCR requests."""

    def __init__(self, ocr_pipeline: OcrPipeline) -> None:
        self._ocr_pipeline = ocr_pipeline
        self._image_handler = ImageHandler()

        # Protect the shared pipeline from concurrent inference calls.
        self._pipeline_lock = threading.Lock()

    def process_single(
        self,
        image: ImageInput,
        options: OcrOptions,
    ) -> ImageResult:
        self._validate_options(options)

        decoded_image = self._image_handler.decode(image)
        height, width = decoded_image.shape[:2]

        start_time = perf_counter()

        try:
            with self._pipeline_lock:
                ocr_results = self._ocr_pipeline.process(decoded_image)

            regions = [self._to_text_region(ocr_result) for ocr_result in ocr_results]

        except Exception as exception:
            logger.exception(
                "OCR processing failed. image_id=%s",
                image.image_id,
            )
            raise OcrProcessingError("OCR processing failed.") from exception

        processing_time_ms = int((perf_counter() - start_time) * 1000)

        return ImageResult(
            image_width=width,
            image_height=height,
            regions=regions,
            processing_time_ms=processing_time_ms,
            pipeline_version=PIPELINE_VERSION,
        )

    def process_batch(
        self,
        images: list[ImageInput],
        options: OcrOptions,
    ) -> list[BatchItemOutcome]:
        self._validate_options(options)
        self._validate_batch(images)

        outcomes: list[BatchItemOutcome] = []

        for image in images:
            try:
                result = self.process_single(image, options)

                outcomes.append(
                    BatchItemOutcome(
                        image_id=image.image_id,
                        result=result,
                    )
                )

            except ImageTooLargeError as exception:
                outcomes.append(
                    self._error_outcome(
                        image.image_id,
                        ItemErrorCode.IMAGE_TOO_LARGE,
                        str(exception),
                    )
                )

            except UnsupportedFormatError as exception:
                outcomes.append(
                    self._error_outcome(
                        image.image_id,
                        ItemErrorCode.UNSUPPORTED_FORMAT,
                        str(exception),
                    )
                )

            except InvalidImageError as exception:
                outcomes.append(
                    self._error_outcome(
                        image.image_id,
                        ItemErrorCode.INVALID_IMAGE,
                        str(exception),
                    )
                )

            except OcrProcessingError:
                outcomes.append(
                    self._error_outcome(
                        image.image_id,
                        ItemErrorCode.PROCESSING_FAILED,
                        "OCR processing failed.",
                    )
                )

        return outcomes

    def get_capabilities(self) -> ServiceCapabilities:
        return ServiceCapabilities(
            service_name=SERVICE_NAME,
            service_version=SERVICE_VERSION,
            pipeline_version=PIPELINE_VERSION,
            supported_mime_types=tuple(sorted(SUPPORTED_IMAGE_MIME_TYPES)),
            max_image_width=MAX_IMAGE_WIDTH,
            max_image_height=MAX_IMAGE_HEIGHT,
            max_image_size_bytes=MAX_IMAGE_SIZE_BYTES,
            max_batch_size=MAX_BATCH_SIZE,
            supports_batch_processing=True,
        )

    @staticmethod
    def _validate_options(options: OcrOptions) -> None:
        if options.language.strip():
            raise InvalidOcrRequestError(
                "Per-request language selection is not supported."
            )

    @staticmethod
    def _validate_batch(images: list[ImageInput]) -> None:
        if not images:
            raise InvalidOcrRequestError("Image batch must contain at least one image.")

        if len(images) > MAX_BATCH_SIZE:
            raise InvalidOcrRequestError(
                f"Batch size exceeds the maximum of {MAX_BATCH_SIZE}."
            )

        image_ids = [
            image.image_id.strip() for image in images if image.image_id.strip()
        ]

        if len(image_ids) != len(set(image_ids)):
            raise InvalidOcrRequestError("Image IDs must be unique within a batch.")

    @staticmethod
    def _to_text_region(ocr_result: object) -> TextRegion:
        vertices = ocr_result.det_result.vertices

        return TextRegion(
            vertices=(
                (int(vertices[0][0]), int(vertices[0][1])),
                (int(vertices[1][0]), int(vertices[1][1])),
                (int(vertices[2][0]), int(vertices[2][1])),
                (int(vertices[3][0]), int(vertices[3][1])),
            ),
            detection_confidence=float(ocr_result.det_result.confidence),
            text=ocr_result.rec_result.text,
            recognition_confidence=float(ocr_result.rec_result.confidence),
        )

    @staticmethod
    def _error_outcome(
        image_id: str,
        code: ItemErrorCode,
        message: str,
    ) -> BatchItemOutcome:
        return BatchItemOutcome(
            image_id=image_id,
            error=ItemError(
                code=code,
                message=message,
            ),
        )
