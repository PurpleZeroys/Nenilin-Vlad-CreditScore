import pytest
from extract import load_data

def test_load_data_exists():
    with pytest.raises(FileNotFoundError):
        load_data("nonexistent.csv")

def test_load_data_shape():
    df = load_data()
    assert df.shape[0] > 100
    assert "Credit_Score" in df.columns