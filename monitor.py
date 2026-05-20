import pandas as pd
import matplotlib.pyplot as plt
import os

def monitor():
    # Загружаем обучающую выборку (processed)
    train = pd.read_csv("data/processed_credit.csv")
    # Загружаем тестовую выборку (или, если её нет, дублируем train для примера)
    if os.path.exists("data/test_credit.csv"):
        test = pd.read_csv("data/test_credit.csv")
    else:
        print("Файл test_credit.csv не найден. Используем половину train для имитации новых данных.")
        test = train.sample(frac=0.5, random_state=42)

    # Исключаем целевую переменную для анализа признаков
    train_X = train.drop("target", axis=1)
    test_X = test.drop("target", axis=1)

    # Сравнение средних и стандартных отклонений
    comparison = pd.DataFrame({
        "train_mean": train_X.mean(),
        "test_mean": test_X.mean(),
        "train_std": train_X.std(),
        "test_std": test_X.std()
    })
    comparison["mean_diff"] = comparison["test_mean"] - comparison["train_mean"]
    comparison["std_diff"] = comparison["test_std"] - comparison["train_std"]

    # Сохраняем отчёт в CSV и TXT
    os.makedirs("images", exist_ok=True)
    comparison.to_csv("images/data_drift_comparison.csv")
    with open("images/data_drift_report.txt", "w") as f:
        f.write("Отчёт о дрейфе данных (сравнение train/test)\n")
        f.write("Признаки с наибольшим изменением среднего:\n")
        f.write(comparison.sort_values("mean_diff", ascending=False).head(10).to_string())
        f.write("\n\nПризнаки с наибольшим изменением std:\n")
        f.write(comparison.sort_values("std_diff", ascending=False).head(10).to_string())

    # График: распределение первого признака (как пример)
    first_col = train_X.columns[0]
    plt.figure()
    train_X[first_col].hist(alpha=0.5, label="Train")
    test_X[first_col].hist(alpha=0.5, label="Test")
    plt.title(f"Сравнение распределения: {first_col}")
    plt.legend()
    plt.savefig("images/data_drift_example.png")
    plt.close()

    print("Мониторинг завершён. Отчёты сохранены в images/")
    print("Сводка изменений средних значений:")
    print(comparison.describe())

if __name__ == "__main__":
    monitor()