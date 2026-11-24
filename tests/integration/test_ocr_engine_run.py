from typing import Any

import numpy as np
import pytest

from src.cvhub_vision_ocr.ocr.runtime.onnx_engine import OnnxEngine


def _create_engine(config: dict[str, Any], model_key: str) -> OnnxEngine:
    return OnnxEngine(
        model_path=config[model_key]["model_path"],
        provider=config["runtime"]["provider"],
        device_id=config["runtime"]["device_id"],
    )


@pytest.mark.parametrize(
    "model_key, input_shape, expected_output_shape",
    [
        pytest.param("detector", (1, 3, 64, 96), (1, 1, 64, 96), id="detection-64x96"),
        pytest.param(
            "detector", (1, 3, 96, 128), (1, 1, 96, 128), id="detection-96x128"
        ),
        pytest.param(
            "recognizer", (1, 3, 48, 160), (1, None, 18710), id="recognition-batch1"
        ),
        pytest.param(
            "recognizer", (2, 3, 48, 320), (2, None, 18710), id="recognition-batch2"
        ),
    ],
)
def test_onnx_engine_runs_ppocrv6_model(
    ocr_config: dict[str, Any],
    model_key: str,
    input_shape: tuple[int, ...],
    expected_output_shape: tuple[int | None, ...],
) -> None:
    # Initialization also checks that the requested provider was initialized.
    engine = _create_engine(ocr_config, model_key)
    assert engine.input_names == ("x",)
    assert engine.output_names == ("fetch_name_0",)

    input_tensor = np.zeros(input_shape, dtype=np.float32)
    results = engine.run({"x": input_tensor})

    assert set(results) == {"fetch_name_0"}
    output = results["fetch_name_0"]
    assert isinstance(output, np.ndarray)
    assert output.dtype == np.float32
    assert output.ndim == len(expected_output_shape)

    for actual, expected in zip(output.shape, expected_output_shape, strict=True):
        if expected is None:
            assert actual > 0
        else:
            assert actual == expected

    assert np.isfinite(output).all()


@pytest.mark.parametrize("model_key", ["detector", "recognizer"])
def test_onnx_engine_rejects_invalid_inputs(
    ocr_config: dict[str, Any],
    model_key: str,
) -> None:
    engine = _create_engine(ocr_config, model_key)

    with pytest.raises(ValueError, match="Input tensors must not be empty"):
        engine.run({})

    with pytest.raises(RuntimeError, match="ONNX inference failed") as error:
        engine.run({"unknown_input": np.zeros((1,), dtype=np.float32)})

    # Preserve the original runtime error for debugging.
    assert error.value.__cause__ is not None
