import numpy as np
import pandas as pd
import pytest

from stock_pred_using_lstm import prepare


def series(values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values)))


def test_scaler_only_sees_training_prices():
    *_, scaler, split = prepare(series(np.arange(200.0)), look_back=10)
    assert split == 160
    assert scaler.data_max_[0] == 159  # not 199, the highest price in the test period


def test_every_test_day_is_predicted_from_the_days_before_it():
    X_train, y_train, X_test, y_test, scaler, split = prepare(series(np.arange(200.0)), look_back=10)
    assert len(y_test) == 200 - split
    window = scaler.inverse_transform(X_test[0]).ravel()
    target = scaler.inverse_transform([[y_test[0]]])[0, 0]
    assert window == pytest.approx(np.arange(150, 160))
    assert target == pytest.approx(160)


def test_too_little_data():
    with pytest.raises(ValueError):
        prepare(series(np.arange(50.0)))
