import os
import numpy as np
import pandas as pd
import pytest

from detector import AnomalyDetector


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "lstm_autoencoder.onnx")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "threshold.json")


@pytest.fixture
def detector():
    return AnomalyDetector(
        MODEL_PATH,
        SCALER_PATH,
        THRESHOLD_PATH
    )


def test_model_loading(detector):
    assert detector.n_features == 38
    assert detector.window_size == 30


def test_prediction_shape(detector):
    data = pd.DataFrame(
        np.random.rand(40, 38),
        columns=[f"feature_{i}" for i in range(38)]
    )

    result = detector.predict(data)

    assert len(result) == 11
    assert list(result.columns) == [
        "window_end",
        "anomaly_score",
        "prediction",
        "status"
    ]


def test_prediction_values(detector):
    data = pd.DataFrame(
        np.random.rand(40, 38),
        columns=[f"feature_{i}" for i in range(38)]
    )

    result = detector.predict(data)

    assert set(result["prediction"].unique()).issubset({0, 1})


def test_wrong_feature_count(detector):
    data = pd.DataFrame(np.random.rand(40, 9))

    with pytest.raises(ValueError, match="ожидает 38 признаков"):
        detector.predict(data)


def test_insufficient_rows(detector):
    data = pd.DataFrame(np.random.rand(20, 38))

    with pytest.raises(ValueError, match="минимум 30 строк"):
        detector.predict(data)


def test_missing_values(detector):
    data = pd.DataFrame(np.random.rand(40, 38))
    data.iloc[0, 0] = np.nan

    with pytest.raises(ValueError, match="пропущенные значения"):
        detector.predict(data)