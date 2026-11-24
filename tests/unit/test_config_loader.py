from pathlib import Path
from typing import Any

import pytest
import yaml

from src.cvhub_vision_ocr.config.config_loader import OcrConfigLoader

PATH_FIELDS = (
    ("detector", "model_path"),
    ("detector", "inference_config_path"),
    ("recognizer", "model_path"),
    ("recognizer", "inference_config_path"),
)


@pytest.fixture
def valid_config() -> dict[str, Any]:
    return {
        "runtime": {
            "provider": "CUDAExecutionProvider",
            "device_id": 0,
        },
        "detector": {
            "model_path": "models/ppocrv6_medium/detection/inference.onnx",
            "inference_config_path": "models/ppocrv6_medium/detection/inference.yml",
        },
        "recognizer": {
            "model_path": "models/ppocrv6_medium/recognition/inference.onnx",
            "inference_config_path": "models/ppocrv6_medium/recognition/inference.yml",
        },
    }


def _write_config(tmp_path: Path, content: Any) -> Path:
    config_path = tmp_path / "ocr_config.yml"
    config_path.write_text(
        yaml.safe_dump(content, allow_unicode=True),
        encoding="utf-8",
    )
    return config_path


@pytest.mark.parametrize("provider", ["CPUExecutionProvider", "CUDAExecutionProvider"])
def test_load_valid_config(
    tmp_path: Path,
    valid_config: dict[str, Any],
    project_root: Path,
    provider: str,
) -> None:
    valid_config["runtime"]["provider"] = provider
    valid_config["runtime"]["device_id"] = 1
    config_path = _write_config(tmp_path, valid_config)

    config = OcrConfigLoader(config_path).load()

    assert config["runtime"] == {"provider": provider, "device_id": 1}
    for section, field in PATH_FIELDS:
        assert (
            config[section][field]
            == (project_root / valid_config[section][field]).resolve()
        )


def test_relative_model_paths_ignore_working_directory(
    tmp_path: Path,
    valid_config: dict[str, Any],
    project_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path, valid_config)
    monkeypatch.chdir(tmp_path)

    config = OcrConfigLoader(config_path).load()

    for section, field in PATH_FIELDS:
        assert (
            config[section][field]
            == (project_root / valid_config[section][field]).resolve()
        )


def test_absolute_model_paths_do_not_require_existing_files(
    tmp_path: Path,
    valid_config: dict[str, Any],
) -> None:
    for section, field in PATH_FIELDS:
        valid_config[section][field] = str(tmp_path / section / field)
    config_path = _write_config(tmp_path, valid_config)

    config = OcrConfigLoader(config_path).load()

    for section, field in PATH_FIELDS:
        expected = Path(valid_config[section][field])
        assert not expected.exists()
        assert config[section][field] == expected.resolve()


def test_home_directory_is_expanded(
    tmp_path: Path,
    valid_config: dict[str, Any],
) -> None:
    valid_config["detector"]["model_path"] = "~/ocr-test-models/inference.onnx"
    config_path = _write_config(tmp_path, valid_config)

    config = OcrConfigLoader(str(config_path)).load()

    assert (
        config["detector"]["model_path"]
        == (Path.home() / "ocr-test-models" / "inference.onnx").resolve()
    )


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="OCR config does not exist"):
        OcrConfigLoader(tmp_path / "missing.yml").load()


def test_config_path_is_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="OCR config path is not a file"):
        OcrConfigLoader(tmp_path).load()


@pytest.mark.parametrize("content", [None, [], "text"])
def test_yaml_root_must_be_mapping(tmp_path: Path, content: Any) -> None:
    config_path = _write_config(tmp_path, content)
    with pytest.raises(TypeError, match="OCR config must be a mapping"):
        OcrConfigLoader(config_path).load()


def test_invalid_yaml_syntax(tmp_path: Path) -> None:
    config_path = tmp_path / "ocr_config.yml"
    config_path.write_text("runtime: [", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        OcrConfigLoader(config_path).load()


@pytest.mark.parametrize("section", ["runtime", "detector", "recognizer"])
def test_required_section_missing(
    tmp_path: Path,
    valid_config: dict[str, Any],
    section: str,
) -> None:
    del valid_config[section]
    config_path = _write_config(tmp_path, valid_config)
    with pytest.raises(ValueError, match=f"section is missing: {section}"):
        OcrConfigLoader(config_path).load()


@pytest.mark.parametrize("section", ["runtime", "detector", "recognizer"])
def test_section_must_be_mapping(
    tmp_path: Path,
    valid_config: dict[str, Any],
    section: str,
) -> None:
    valid_config[section] = []
    config_path = _write_config(tmp_path, valid_config)
    with pytest.raises(TypeError, match=f"section must be a mapping: {section}"):
        OcrConfigLoader(config_path).load()


@pytest.mark.parametrize(
    "field, value",
    [
        ("provider", "cuda"),
        ("provider", None),
        ("device_id", -1),
        ("device_id", True),
        ("device_id", 0.5),
        ("device_id", "0"),
        ("device_id", None),
    ],
)
def test_invalid_runtime_setting(
    tmp_path: Path,
    valid_config: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    valid_config["runtime"][field] = value
    config_path = _write_config(tmp_path, valid_config)
    with pytest.raises(ValueError, match=rf"runtime\.{field}"):
        OcrConfigLoader(config_path).load()


@pytest.mark.parametrize("section, field", PATH_FIELDS)
def test_required_path_missing(
    tmp_path: Path,
    valid_config: dict[str, Any],
    section: str,
    field: str,
) -> None:
    del valid_config[section][field]
    config_path = _write_config(tmp_path, valid_config)
    with pytest.raises(ValueError, match=rf"{section}\.{field}"):
        OcrConfigLoader(config_path).load()


@pytest.mark.parametrize("section, field", PATH_FIELDS)
@pytest.mark.parametrize("value", ["", "   ", None, 123])
def test_invalid_path_value(
    tmp_path: Path,
    valid_config: dict[str, Any],
    section: str,
    field: str,
    value: Any,
) -> None:
    valid_config[section][field] = value
    config_path = _write_config(tmp_path, valid_config)
    with pytest.raises(ValueError, match=rf"{section}\.{field}"):
        OcrConfigLoader(config_path).load()
