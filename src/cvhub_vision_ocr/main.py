import logging
import signal
import threading
from pathlib import Path
from types import FrameType

from src.cvhub_vision_ocr.ocr.engine.engine_factory import EngineFactory
from src.cvhub_vision_ocr.ocr.pipeline.pipeline import OcrPipeline

from cvhub_vision_ocr.logging.logging_config import LoggingConfig
from src.cvhub_vision_ocr.config.config_loader import OcrConfigLoader
from src.cvhub_vision_ocr.config.settings import CONFIG_PATH, LOG_LEVEL
from src.cvhub_vision_ocr.grpc_service.server import OcrGrpcServer
from src.cvhub_vision_ocr.grpc_service.servicer import OcrServicer
from src.cvhub_vision_ocr.services.ocr_service import OcrService

logger = logging.getLogger(__name__)


def create_ocr_pipeline() -> OcrPipeline:
    """Initialize the existing OCR pipeline."""

    config_path = Path(CONFIG_PATH).expanduser().resolve()

    config_loader = OcrConfigLoader(config_path)

    (
        pipeline_config,
        detector_config,
        recognizer_config,
    ) = config_loader.load()

    ocr_engine = EngineFactory.create_engine(
        pipeline_config,
        detector_config,
        recognizer_config,
    )

    return OcrPipeline(ocr_engine)


def main() -> None:
    """Start and manage the OCR microservice."""

    LoggingConfig.configure(log_level=LOG_LEVEL)

    logger.info("Initializing OCR pipeline...")

    ocr_pipeline = create_ocr_pipeline()

    logger.info("OCR pipeline initialized.")

    # Initialize application service.
    ocr_service = OcrService(ocr_pipeline=ocr_pipeline)

    # Initialize gRPC interface.
    ocr_servicer = OcrServicer(ocr_service=ocr_service)

    grpc_server = OcrGrpcServer(servicer=ocr_servicer)

    # Handle graceful shutdown.
    shutdown_event = threading.Event()

    def handle_shutdown(
        signum: int,
        _frame: FrameType | None,
    ) -> None:
        logger.info("Received shutdown signal: %s", signum)
        shutdown_event.set()

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    try:
        grpc_server.start()

        logger.info("OCR microservice is ready.")

        shutdown_event.wait()

    finally:
        grpc_server.stop()


if __name__ == "__main__":
    main()
