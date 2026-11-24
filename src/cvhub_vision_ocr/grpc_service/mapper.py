from src.cvhub_vision_ocr.grpc_service.generated import ocr_pb2
from src.cvhub_vision_ocr.services.contracts import (
    BatchItemOutcome,
    ImageInput,
    ImageResult,
    ItemErrorCode,
    OcrOptions,
    ServiceCapabilities,
)


class ProtoMapper:
    @staticmethod
    def to_image_input(image: ocr_pb2.ImageInput) -> ImageInput:
        return ImageInput(
            image_id=image.image_id,
            data=image.data,
            mime_type=image.mime_type,
            filename=image.filename,
        )

    @staticmethod
    def to_options(options: ocr_pb2.OcrOptions) -> OcrOptions:
        return OcrOptions(language=options.language)

    @staticmethod
    def to_response_context(
        request_context: ocr_pb2.RequestContext,
    ) -> ocr_pb2.ResponseContext:
        return ocr_pb2.ResponseContext(
            request_id=request_context.request_id,
            client_id=request_context.client_id,
        )

    @staticmethod
    def to_image_result(result: ImageResult) -> ocr_pb2.ImageResult:
        regions = []

        for region in result.regions:
            top_left, top_right, bottom_right, bottom_left = region.vertices

            regions.append(
                ocr_pb2.TextRegion(
                    bounding_box=ocr_pb2.DetectionRegion(
                        top_left=ocr_pb2.Point(
                            x=top_left[0],
                            y=top_left[1],
                        ),
                        top_right=ocr_pb2.Point(
                            x=top_right[0],
                            y=top_right[1],
                        ),
                        bottom_right=ocr_pb2.Point(
                            x=bottom_right[0],
                            y=bottom_right[1],
                        ),
                        bottom_left=ocr_pb2.Point(
                            x=bottom_left[0],
                            y=bottom_left[1],
                        ),
                    ),
                    detection_confidence=region.detection_confidence,
                    text=region.text,
                    recognition_confidence=region.recognition_confidence,
                )
            )

        return ocr_pb2.ImageResult(
            image_width=result.image_width,
            image_height=result.image_height,
            regions=regions,
            metadata=ocr_pb2.ProcessingMetadata(
                processing_time_ms=result.processing_time_ms,
                pipeline_version=result.pipeline_version,
            ),
        )

    @staticmethod
    def to_batch_item(
        outcome: BatchItemOutcome,
    ) -> ocr_pb2.BatchItemResult:
        if outcome.error is not None:
            error_codes = {
                ItemErrorCode.INVALID_IMAGE: ocr_pb2.ITEM_ERROR_CODE_INVALID_IMAGE,
                ItemErrorCode.UNSUPPORTED_FORMAT: ocr_pb2.ITEM_ERROR_CODE_UNSUPPORTED_FORMAT,
                ItemErrorCode.IMAGE_TOO_LARGE: ocr_pb2.ITEM_ERROR_CODE_IMAGE_TOO_LARGE,
                ItemErrorCode.PROCESSING_FAILED: ocr_pb2.ITEM_ERROR_CODE_PROCESSING_FAILED,
            }

            return ocr_pb2.BatchItemResult(
                image_id=outcome.image_id,
                error=ocr_pb2.ItemError(
                    code=error_codes[outcome.error.code],
                    message=outcome.error.message,
                ),
            )

        if outcome.result is not None:
            return ocr_pb2.BatchItemResult(
                image_id=outcome.image_id,
                result=ProtoMapper.to_image_result(outcome.result),
            )

        raise ValueError("Batch item must contain a result or an error.")

    @staticmethod
    def to_capabilities_response(
        capabilities: ServiceCapabilities,
        request_context: ocr_pb2.RequestContext,
    ) -> ocr_pb2.GetCapabilitiesResponse:
        return ocr_pb2.GetCapabilitiesResponse(
            context=ProtoMapper.to_response_context(request_context),
            service_name=capabilities.service_name,
            service_version=capabilities.service_version,
            pipeline_version=capabilities.pipeline_version,
            supported_mime_types=capabilities.supported_mime_types,
            max_image_width=capabilities.max_image_width,
            max_image_height=capabilities.max_image_height,
            max_image_size_bytes=capabilities.max_image_size_bytes,
            max_batch_size=capabilities.max_batch_size,
            supports_batch_processing=capabilities.supports_batch_processing,
        )
