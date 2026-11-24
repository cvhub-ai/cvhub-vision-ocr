from pathlib import Path
from typing import Any

import yaml


class OcrConfigLoader:
    """Read and validate OCR configuration without initializing model runtime."""

    def __init__(self, config_path: str | Path) -> None:
        self._project_root = Path(__file__).resolve().parents[3]
        self._config_path = self._resolve_path(config_path)

    def load(self) -> dict[str, Any]:
        config = self._load_yaml()
        runtime = self._require_mapping(config, "runtime")
        detector = self._require_mapping(config, "detector")
        recognizer = self._require_mapping(config, "recognizer")

        provider = runtime.get("provider")
        if provider not in ("CUDAExecutionProvider", "CPUExecutionProvider"):
            raise ValueError(
                "runtime.provider must be CUDAExecutionProvider or CPUExecutionProvider."
            )

        device_id = runtime.get("device_id")
        if type(device_id) is not int or device_id < 0:
            raise ValueError("runtime.device_id must be a non-negative integer.")

        return {
            "runtime": {
                "provider": provider,
                "device_id": device_id,
            },
            "detector": {
                "model_path": self._parse_file_path(detector, "detector", "model_path"),
                "inference_config_path": self._parse_file_path(
                    detector, "detector", "inference_config_path"
                ),
            },
            "recognizer": {
                "model_path": self._parse_file_path(
                    recognizer, "recognizer", "model_path"
                ),
                "inference_config_path": self._parse_file_path(
                    recognizer, "recognizer", "inference_config_path"
                ),
            },
        }

    def _load_yaml(self) -> dict[str, Any]:
        if not self._config_path.exists():
            raise FileNotFoundError(f"OCR config does not exist: {self._config_path}")

        if not self._config_path.is_file():
            raise ValueError(f"OCR config path is not a file: {self._config_path}")

        with self._config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise TypeError("OCR config must be a mapping.")

        return config

    @staticmethod
    def _require_mapping(config: dict[str, Any], section: str) -> dict[str, Any]:
        if section not in config:
            raise ValueError(f"OCR config section is missing: {section}")

        value = config[section]
        if not isinstance(value, dict):
            raise TypeError(f"OCR config section must be a mapping: {section}")

        return value

    def _parse_file_path(
        self,
        config: dict[str, Any],
        section: str,
        field: str,
    ) -> Path:
        value = config.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{section}.{field} must be a non-empty path string.")

        # Resolve paths here; actual file loading belongs to the consuming component.
        return self._resolve_path(value)

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self._project_root / path
        return path.resolve()
