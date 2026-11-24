import cv2
import numpy as np

from src.cvhub_vision_ocr.config.settings import (
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_SIZE_BYTES,
    MAX_IMAGE_WIDTH,
)
from src.cvhub_vision_ocr.services.contracts import ImageInput
from src.cvhub_vision_ocr.services.exceptions import (
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedFormatError,
)
from src.shared.constants.constants import SUPPORTED_IMAGE_MIME_TYPES


class ImageHandler:
    """Validate and decode incoming image data."""

    def decode(self, image_input: ImageInput) -> np.ndarray:
        self._validate_input(image_input)

        encoded_image = np.frombuffer(
            image_input.data,
            dtype=np.uint8,
        )

        try:
            image = cv2.imdecode(
                encoded_image,
                cv2.IMREAD_COLOR,
            )
        except cv2.error as exception:
            raise InvalidImageError(
                f"Image data could not be decoded. image_id={image_input.image_id}"
            ) from exception

        if image is None:
            raise InvalidImageError(
                f"Image data could not be decoded. image_id={image_input.image_id}"
            )

        height, width = image.shape[:2]

        if width > MAX_IMAGE_WIDTH:
            raise ImageTooLargeError(
                f"Image width exceeds {MAX_IMAGE_WIDTH} pixels. "
                f"actual_width={width}, "
                f"image_id={image_input.image_id}"
            )

        if height > MAX_IMAGE_HEIGHT:
            raise ImageTooLargeError(
                f"Image height exceeds {MAX_IMAGE_HEIGHT} pixels. "
                f"actual_height={height}, "
                f"image_id={image_input.image_id}"
            )

        return image

    @staticmethod
    def _validate_input(image_input: ImageInput) -> None:
        if not image_input.image_id.strip():
            raise InvalidImageError("Image ID must not be empty.")

        if not image_input.data:
            raise InvalidImageError(
                f"Image data must not be empty. image_id={image_input.image_id}"
            )

        if len(image_input.data) > MAX_IMAGE_SIZE_BYTES:
            raise ImageTooLargeError(
                f"Image size exceeds {MAX_IMAGE_SIZE_BYTES} bytes. "
                f"image_id={image_input.image_id}"
            )

        mime_type = image_input.mime_type.strip().lower()

        if not mime_type:
            raise InvalidImageError(
                f"MIME type must not be empty. image_id={image_input.image_id}"
            )

        if mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
            raise UnsupportedFormatError(
                f"Unsupported MIME type: {mime_type}. image_id={image_input.image_id}"
            )
