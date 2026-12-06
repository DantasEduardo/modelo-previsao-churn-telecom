from io import BytesIO
import pandas as pd


class ParquetConverter:
    @staticmethod
    def convert(dataframe: pd.DataFrame) -> BytesIO:
        buffer = BytesIO()
        
        dataframe.to_parquet(
            buffer,
            engine="pyarrow",
            index=False,
            compression="snappy",
        )
        buffer.seek(0)
        return buffer
