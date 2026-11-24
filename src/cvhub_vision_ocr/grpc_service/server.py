import logging
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from src.cvhub_vision_ocr.config.settings import (
    HOST,
    MAX_BATCH_SIZE,
    MAX_IMAGE_SIZE_BYTES,
    PORT,
)
from src.cvhub_vision_ocr.grpc_service.generated import ocr_pb2, ocr_pb2_grpc

logger = logging.getLogger(__name__)


class OcrGrpcServer:
    def __init__(self, servicer: ocr_pb2_grpc.OcrServiceServicer) -> None:
        self._host = HOST
        self._port = PORT
        self._started = False

        max_request_bytes = MAX_IMAGE_SIZE_BYTES * MAX_BATCH_SIZE + 1024 * 1024

        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=4),
            options=[
                ("grpc.max_receive_message_length", max_request_bytes),
            ],
        )

        # Register OCR RPCs
        ocr_pb2_grpc.add_OcrServiceServicer_to_server(servicer, self._server)

        # Register standard gRPC Health Service
        self._health_servicer = health.HealthServicer()
        health_pb2_grpc.add_HealthServicer_to_server(
            self._health_servicer, self._server
        )

        self._service_name = ocr_pb2.DESCRIPTOR.services_by_name["OcrService"].full_name

        self._set_health_status(health_pb2.HealthCheckResponse.NOT_SERVING)

        # add address to the server
        address = f"{self._host}:{self._port}"
        self._server.add_insecure_port(address)

    def _set_health_status(self, status: int) -> None:
        self._health_servicer.set("", status)
        self._health_servicer.set(self._service_name, status)

    def start(self) -> None:
        if self._started:
            raise RuntimeError("Server is already started")

        self._server.start()
        self._started = True

        self._set_health_status(health_pb2.HealthCheckResponse.SERVING)

        logger.info(
            "OCR gRPC server started on %s:%s",
            self._host,
            self._port,
        )

    def wait_for_termination(self) -> None:
        self._server.wait_for_termination()

    def stop(self, grace_seconds: float = 5.0) -> None:
        if not self._started:
            return

        logger.info("Stopping OCR gRPC server...")

        self._set_health_status(health_pb2.HealthCheckResponse.NOT_SERVING)

        shutdown_event = self._server.stop(grace_seconds)
        shutdown_event.wait()
        self._started = False

        logger.info(
            "OCR gRPC server stopped on %s:%s",
            self._host,
            self._port,
        )
