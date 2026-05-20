import pandas as pd
import numpy as np
import joblib
import os
import mlflow
import h2o
from h2o.automl import H2OAutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from transform import preprocess
from extract import load_data

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("credit_scoring_automl")

def train():
    # Загрузка и предобработка
    df = load_data()
    X, y, preprocessor, label_encoder = preprocess(df)

    # Разделение на обучение и тест
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Сохраняем тестовые данные для мониторинга
    test_df = X_test.copy()
    test_df["target"] = y_test
    test_df.to_csv("data/test_credit.csv", index=False)

    # Запуск H2O
    h2o.init(max_mem_size="1G")
    train_h2o = h2o.H2OFrame(pd.concat([X_train, pd.Series(y_train, name="target")], axis=1))
    test_h2o = h2o.H2OFrame(pd.concat([X_test, pd.Series(y_test, name="target")], axis=1))

    x_cols = X_train.columns.tolist()
    y_col = "target"
    train_h2o[y_col] = train_h2o[y_col].asfactor()
    test_h2o[y_col] = test_h2o[y_col].asfactor()

    # AutoML
    aml = H2OAutoML(max_models=10, seed=42, sort_metric="AUC", nfolds=5, balance_classes=True)
    aml.train(x=x_cols, y=y_col, training_frame=train_h2o)

    best_model = aml.leader
    print(f"Лучшая модель: {best_model.model_id}")

    # Предсказания на обучающей выборке
    preds_h2o = best_model.predict(train_h2o)
    preds_df = preds_h2o.as_data_frame()
    preds = preds_df["predict"].values
    y_true = train_h2o[y_col].as_data_frame().values.flatten()

    # Убираем NaN
    mask = ~pd.isna(y_true) & ~pd.isna(preds)
    y_clean = y_true[mask]
    preds_clean = preds[mask]

    # Метрики
    accuracy = accuracy_score(y_clean, preds_clean)
    precision = precision_score(y_clean, preds_clean, average='weighted', zero_division=0)
    recall = recall_score(y_clean, preds_clean, average='weighted', zero_division=0)
    f1 = f1_score(y_clean, preds_clean, average='weighted', zero_division=0)

    # === AUC ===
    auc = 0.0
    prob_cols = [c for c in preds_df.columns if c != 'predict']
    if prob_cols:
        probs_full = preds_df[prob_cols].values.astype(float)
        probs_clean = probs_full[mask]            # <-- теперь размер совпадает с y_clean
        row_sums = probs_clean.sum(axis=1)
        if np.allclose(row_sums, 1.0, atol=1e-3):
            le_auc = LabelEncoder()
            y_num = le_auc.fit_transform(y_clean)
            try:
                auc = roc_auc_score(y_num, probs_clean, multi_class='ovr', average='macro')
            except Exception as e:
                print(f"ROC AUC error: {e}")
        else:
            print("Вероятности не суммируются к 1.")
    else:
        print("Нет вероятностных столбцов.")

    print(f"AUC: {auc:.4f}, Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

    # === Матрица ошибок ===
    perf = best_model.model_performance(train_h2o)
    cm = perf.confusion_matrix()

    # Определяем настоящие имена классов по целевой переменной
    unique_classes = sorted(set(y_clean))
    n_classes = len(unique_classes)

    # Берём только первые n_classes строк и столбцов (игнорируем строку/столбец "Totals" и пр.)
    cm_array = np.array(cm.cell_values)[:n_classes, :n_classes]

    # Явно преобразуем значения в числа (на случай, если там строки)
    try:
        cm_array = cm_array.astype(float)
    except ValueError:
        # Если не вышло, чистим вручную
        def safe_float(x):
            try:
                return float(x)
            except:
                return 0.0
        cm_array = np.array([[safe_float(cell) for cell in row] for row in cm_array])

    # Создаём DataFrame с правильными метками
    class_labels = [str(cls) for cls in unique_classes]   # гарантируем строковые метки
    cm_df = pd.DataFrame(cm_array, columns=class_labels, index=class_labels)

    # Рисуем тепловую карту
    plt.figure(figsize=(8,6))
    sns.heatmap(cm_df, annot=True, fmt='.0f')
    plt.title("Confusion Matrix (Train)")
    os.makedirs("images", exist_ok=True)
    plt.savefig("images/confusion_matrix.png")
    plt.close()
    print("Confusion matrix saved.")

    # === ROC-кривые ===
    try:
        if prob_cols and np.allclose(row_sums, 1.0, atol=1e-3):
            le_roc = LabelEncoder()
            y_clean_num = le_roc.fit_transform(y_clean)
            plt.figure(figsize=(8,6))
            for i, cls in enumerate(le_roc.classes_):
                fpr, tpr, _ = roc_curve((y_clean_num == i).astype(int), probs_clean[:, i])
                roc_auc = roc_auc_score((y_clean_num == i).astype(int), probs_clean[:, i])
                plt.plot(fpr, tpr, label=f'{cls} (AUC={roc_auc:.2f})')
            plt.plot([0,1], [0,1], 'k--')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves (Train)')
            plt.legend()
            plt.savefig("images/roc_curve.png")
            plt.close()
            print("ROC curve saved.")
        else:
            print("Нет вероятностей для ROC-кривых.")
    except Exception as e:
        print(f"Не удалось построить ROC-кривые: {e}")

    # === Логирование в MLflow ===
    with mlflow.start_run():
        mlflow.log_param("model_type", "H2O AutoML Best Model")
        mlflow.log_metric("AUC", auc)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_artifact("images/roc_curve.png")
        mlflow.log_artifact("images/confusion_matrix.png")

        mojo_path = best_model.download_mojo(path="./models", get_genmodel_jar=True)
        mlflow.log_artifact(mojo_path)

        joblib.dump(preprocessor, "models/preprocessor.pkl")
        joblib.dump(label_encoder, "models/label_encoder.pkl")
        mlflow.sklearn.log_model(preprocessor, "preprocessor")

    h2o.cluster().shutdown()

if __name__ == "__main__":
    train()