from abc import ABC, abstractmethod
import pandas as pd


class BaseIngestion(ABC):
    @abstractmethod
    def extract(self) -> pd.DataFrame:
        """Lê a fonte original."""

    @abstractmethod
    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Normaliza nomes, valores e tipos."""

    @abstractmethod
    def validate(self, dataframe: pd.DataFrame) -> None:
        """Interrompe a carga se os dados forem inválidos."""

    @abstractmethod
    def s3_key(self) -> str:
        """Retorna a chave de destino no S3."""
