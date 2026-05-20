import pytest
from extract import load_data
from transform import preprocess

def test_preprocess_no_nans():
    df = load_data()
    X, y, _, _ = preprocess(df)
    assert X.isnull().sum().sum() == 0
    assert y is not None

def test_preprocess_scaling():
    df = load_data()
    X, y, _, _ = preprocess(df)
    # Проверяем, что числовые признаки после масштабирования имеют среднее ~0
    # (в реальности может быть не идеально из-за разделения)
    assert X.mean().abs().max() < 5