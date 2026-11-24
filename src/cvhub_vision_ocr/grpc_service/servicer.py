import logging

import grpc

from src.cvhub_vision_ocr.grpc_service.generated import ocr_pb2, ocr_pb2_grpc
from src.cvhub_vision_ocr.grpc_service.mapper import ProtoMapper
from src.cvhub_vision_ocr.services.exceptions import InvalidOcrRequestError
from src.cvhub_vision_ocr.services.ocr_service import OcrService

logger = logging.getLogger(__name__)


class OcrServicer(ocr_pb2_grpc.OcrServiceServicer):
    def __init__(self, ocr_service: OcrService) -> None:
        self._ocr_service = ocr_service

    def ProcessSingleImage(
        self,
        request: ocr_pb2.ProcessSingleImageRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.ProcessSingleImageResponse:
        try:
            image = ProtoMapper.to_image_input(request.image)
            options = ProtoMapper.to_options(request.options)

            result = self._ocr_service.process_single(image, options)

            return ocr_pb2.ProcessSingleImageResponse(
                context=ProtoMapper.to_response_context(request.context),
                result=ProtoMapper.to_image_result(result),
            )
        except InvalidOcrRequestError as exception:
            logger.warning("Invalid OCR request: %s", exception)
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                str(exception),
            )
        except Exception:
            logger.exception("Single-image OCR processing failed.")
            context.abort(
                grpc.StatusCode.INTERNAL,
                "Internal OCR processing error.",
            )

    def ProcessBatchImages(
        self,
        request: ocr_pb2.ProcessBatchImagesRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.ProcessBatchImagesResponse:
        try:
            images = [ProtoMapper.to_image_input(image) for image in request.images]
            options = ProtoMapper.to_options(request.options)

            outcomes = self._ocr_service.process_batch(images, options)

            return ocr_pb2.ProcessBatchImagesResponse(
                context=ProtoMapper.to_response_context(request.context),
                results=[ProtoMapper.to_batch_item(outcome) for outcome in outcomes],
            )

        except InvalidOcrRequestError as exception:
            logger.warning("Invalid OCR batch request: %s", exception)
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                str(exception),
            )

        except Exception:
            logger.exception("Batch OCR processing failed.")
            context.abort(
                grpc.StatusCode.INTERNAL,
                "Internal OCR batch processing error.",
            )

    def GetCapabilities(
        self,
        request: ocr_pb2.GetCapabilitiesRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.GetCapabilitiesResponse:
        try:
            capabilities = self._ocr_service.get_capabilities()

            return ProtoMapper.to_capabilities_response(
                capabilities,
                request.context,
            )
        except Exception:
            logger.exception("Failed to retrieve OCR capabilities.")
            context.abort(
                grpc.StatusCode.INTERNAL,
                "Failed to retrieve OCR capabilities.",
            )
