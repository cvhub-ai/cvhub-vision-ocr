class OcrServiceError(Exception):
    """Base exception for OCR service errors."""


class InvalidOcrRequestError(OcrServiceError):
    """The OCR request is invalid."""


class InvalidImageError(InvalidOcrRequestError):
    """The input image is invalid."""


class UnsupportedFormatError(InvalidImageError):
    """The image format is not supported."""


class ImageTooLargeError(InvalidImageError):
    """The image exceeds the configured size limit."""


class OcrProcessingError(OcrServiceError):
    """The OCR processing operation failed."""
