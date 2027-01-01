
import os
import joblib
from pathlib import Path
from typing import Any

import pandas as pd


class ModelAdapter:
    """
    Responsável por carregar o modelo treinado e executar predições.
    """

    def __init__(self, model: Any, metadata: dict):
        self._model = model
        self._metadata = metadata

    @classmethod
    def load(cls) -> "ModelAdapter":
        """
        Carrega o artefato disponibilizado pelo SageMaker.

        O arquivo contém um dicionário com:
        - model: pipeline treinado.
        - meta: metadados do modelo.
        """
        model_dir = Path(
            os.getenv("SM_MODEL_DIR", "/opt/ml/model")
        )

        model_filename = os.getenv(
            "MODEL_FILENAME",
            "model.joblib",
        )

        model_path = model_dir / model_filename

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Modelo não encontrado: {model_path}"
            )

        artifact = joblib.load(model_path)

        if isinstance(artifact, dict):
            if "model" not in artifact:
                raise ValueError(
                    "Artefato não contém a chave 'model'."
                )

            model = artifact["model"]
            metadata = artifact.get("meta", {})

        else:
            model = artifact
            metadata = {}

        if not hasattr(model, "predict"):
            raise ValueError(
                "Artefato carregado não possui método predict()."
            )

        return cls(
            model=model,
            metadata=metadata,
        )
    

    def predict(self, dataframe: pd.DataFrame) -> dict:
            """
            Executa a predição e retorna um resultado padronizado.
            """

            prediction = self._model.predict(dataframe)

            predicted_class = int(prediction[0])

            probabilities = self.predict_proba(dataframe)

            classes = list(self._model.classes_)

            if 1 not in classes:
                raise ValueError(
                    "Modelo não possui a classe 1 para representar churn."
                )

            churn_index = classes.index(1)

            churn_probability = float(
                probabilities[0][churn_index]
            )

            prediction_confidence = max(
                churn_probability,
                1 - churn_probability,
            )

            return {
                "prediction": predicted_class,
                "churn_probability": churn_probability,
                "prediction_confidence": prediction_confidence,
            }

    def predict_proba(self, dataframe: pd.DataFrame):
        """
        Retorna as probabilidades previstas pelo modelo.
        """
        if not hasattr(self._model, "predict_proba"):
            raise NotImplementedError(
                "O modelo não disponibiliza predict_proba."
            )

        return self._model.predict_proba(dataframe)

    @property
    def metadata(self) -> dict:
        return self._metadata
