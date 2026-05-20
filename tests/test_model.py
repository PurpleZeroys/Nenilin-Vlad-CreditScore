import pytest
import joblib
import h2o
import pandas as pd

@pytest.fixture(scope="module")
def setup_h2o_and_model():
    h2o.init()
    yield
    h2o.cluster().shutdown()

def test_h2o_init(setup_h2o_and_model):
    assert h2o.connection().connected == True