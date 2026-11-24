import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"


class OnnxEngine:
    """Generic ONNX Runtime inference engine."""

    def __init__(
        self,
        model_path: str | Path,
        provider: str = CUDA_PROVIDER,
        device_id: int = 0,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()

        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        if provider not in (CUDA_PROVIDER, CPU_PROVIDER):
            raise ValueError(f"Unsupported execution provider: {provider}")

        if device_id < 0:
            raise ValueError("Device ID must not be negative.")

        self.provider = provider
        self.device_id = device_id

        providers = self._configure_providers()

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        try:
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=session_options,
                providers=providers,
                enable_fallback=False,
            )
        except Exception as exception:
            raise RuntimeError(
                f"Failed to load ONNX model: {self.model_path}"
            ) from exception

        active_providers = self._session.get_providers()

        if self.provider not in active_providers:
            raise RuntimeError(
                f"Requested execution provider {self.provider} "
                f"was not initialized. Active: {active_providers}"
            )

        self.input_names = tuple(
            model_input.name for model_input in self._session.get_inputs()
        )

        self.output_names = tuple(
            model_output.name for model_output in self._session.get_outputs()
        )

        logger.info(
            "ONNX model loaded: %s, providers=%s",
            self.model_path,
            active_providers,
        )

    def _configure_providers(self) -> list:
        """Configure execution providers in priority order."""

        available_providers = ort.get_available_providers()

        if self.provider not in available_providers:
            raise RuntimeError(
                f"Execution provider {self.provider} is unavailable. "
                f"Available: {available_providers}"
            )

        if self.provider == CPU_PROVIDER:
            return [CPU_PROVIDER]

        # Load CUDA and cuDNN libraries from installed NVIDIA packages.
        ort.preload_dlls(directory="")

        return [
            (CUDA_PROVIDER, {"device_id": self.device_id}),
            CPU_PROVIDER,
        ]

    def run(
        self,
        input_tensors: Mapping[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Execute inference and return named output tensors."""

        if not input_tensors:
            raise ValueError("Input tensors must not be empty.")

        try:
            output_tensors = self._session.run(
                self.output_names,
                dict(input_tensors),
            )
        except Exception as exception:
            raise RuntimeError(
                f"ONNX inference failed: {self.model_path}"
            ) from exception

        results: dict[str, np.ndarray] = {}

        for output_name, output_tensor in zip(
            self.output_names,
            output_tensors,
            strict=True,
        ):
            if not isinstance(output_tensor, np.ndarray):
                raise TypeError(
                    f"Unexpected ONNX output type for {output_name}: "
                    f"{type(output_tensor).__name__}"
                )

            results[output_name] = output_tensor

        return results
