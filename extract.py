import pandas as pd
import os

def load_data(path: str = "data/train.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Файл {path} не найден. Скачайте датасет и поместите в папку data.")
    # low_memory=False убирает DtypeWarning и смешанные типы
    df = pd.read_csv(path, low_memory=False)
    print(f"Данные загружены. Размер: {df.shape}")
    return df

if __name__ == "__main__":
    df = load_data()
    print(df.head())