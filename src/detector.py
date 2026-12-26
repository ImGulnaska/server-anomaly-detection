
import json
import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd


class AnomalyDetector:
    def __init__(self, model_path, scaler_path, threshold_path):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.scaler = joblib.load(scaler_path)

        with open(threshold_path, "r", encoding="utf-8") as file:
            threshold_data = json.load(file)

        if isinstance(threshold_data, dict):
            self.threshold = float(
                threshold_data.get(
                    "threshold",
                    threshold_data.get("value")
                )
            )
        else:
            self.threshold = float(threshold_data)

        input_shape = self.session.get_inputs()[0].shape
        self.window_size = int(input_shape[1])
        self.n_features = int(input_shape[2])

    def predict(self, dataframe):
        data = dataframe.select_dtypes(include=[np.number])

        if data.shape[1] != self.n_features:
            raise ValueError(
                f"Модель ожидает {self.n_features} признаков, "
                f"получено {data.shape[1]}."
            )

        if data.isnull().any().any():
            raise ValueError("В данных присутствуют пропущенные значения.")

        values = data.to_numpy(dtype=np.float32)
        scaled = self.scaler.transform(values).astype(np.float32)

        if len(scaled) < self.window_size:
            raise ValueError(
                f"Для анализа необходимо минимум {self.window_size} строк."
            )

        windows = np.array([
            scaled[i:i + self.window_size]
            for i in range(len(scaled) - self.window_size + 1)
        ], dtype=np.float32)

        reconstructed = self.session.run(
            [self.output_name],
            {self.input_name: windows}
        )[0]

        errors = np.mean(
            np.square(windows - reconstructed),
            axis=(1, 2)
        )

        predictions = (errors > self.threshold).astype(int)

        result = pd.DataFrame({
            "window_end": np.arange(
                self.window_size,
                len(dataframe) + 1
            ),
            "anomaly_score": errors,
            "prediction": predictions,
            "status": np.where(
                predictions == 1,
                "Аномалия",
                "Норма"
            )
        })

        return result
