import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import joblib
import os
from extract import load_data

MAX_CATEGORY_CARDINALITY = 100   # <-- Порог уникальных значений для One-Hot

def preprocess(df: pd.DataFrame, target_col: str = "Credit_Score"):
    # 1. Удалим неинформативные столбцы
    drop_cols = ["ID", "Customer_ID", "Name", "SSN"]
    existing_drop = [col for col in drop_cols if col in df.columns]
    df = df.drop(columns=existing_drop, errors="ignore")

    # 2. Отделяем целевую переменную
    y = df[target_col].copy()
    X = df.drop(columns=[target_col])

    # 3. Разделим признаки на числовые и категориальные
    num_cols = []
    cat_cols = []

    for col in X.select_dtypes(include=["object"]).columns:
        numeric_series = pd.to_numeric(X[col], errors='coerce')
        if numeric_series.notna().any():
            X[col] = numeric_series
            num_cols.append(col)
        else:
            cat_cols.append(col)

    num_cols += X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    num_cols = list(dict.fromkeys(num_cols))

    # 4. Удаляем категориальные признаки с слишком большим количеством уникальных значений
    cols_to_drop = []
    for col in cat_cols:
        nunique = X[col].nunique()
        print(f"Категориальная колонка {col}: {nunique} уникальных значений")
        if nunique > MAX_CATEGORY_CARDINALITY:
            cols_to_drop.append(col)
    if cols_to_drop:
        print(f"Удаляем колонки с высокой кардинальностью: {cols_to_drop}")
        X = X.drop(columns=cols_to_drop)
        cat_cols = [c for c in cat_cols if c not in cols_to_drop]

    # 5. Приводим оставшиеся категориальные к строковому типу
    if cat_cols:
        X[cat_cols] = X[cat_cols].astype(str)

    # 6. Пайплайны
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])

    # 7. Применяем преобразование
    X_processed = preprocessor.fit_transform(X)

    # 8. Имена колонок
    feature_names = num_cols.copy()
    if cat_cols:
        cat_feature_names = preprocessor.named_transformers_["cat"]["onehot"].get_feature_names_out(cat_cols)
        feature_names += list(cat_feature_names)

    X_processed = pd.DataFrame(X_processed, columns=feature_names)

    # 9. Кодируем целевую
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    return X_processed, y_enc, preprocessor, le

if __name__ == "__main__":
    df = load_data()
    X, y, preproc, le = preprocess(df)
    os.makedirs("models", exist_ok=True)
    joblib.dump(preproc, "models/preprocessor.pkl")
    joblib.dump(le, "models/label_encoder.pkl")
    processed = X.copy()
    processed["target"] = y
    processed.to_csv("data/processed_credit.csv", index=False)
    print("Предобработка завершена. Данные сохранены.")
    print(f"Размер обработанных данных: {processed.shape}")