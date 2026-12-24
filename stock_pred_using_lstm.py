"""
Predict the next day's closing price with an LSTM, and compare it with a naive baseline.

Usage: python stock_pred_using_lstm.py prices.csv [--epochs 30] [--plot chart.png]
The CSV needs a 'date' and a 'close' column.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

LOOK_BACK = 100  # days of history the model sees for each prediction


def load_prices(path):
    df = pd.read_csv(path, index_col="date", parse_dates=True).sort_index()
    return df["close"].dropna()


def create_windows(values, look_back):
    """Turn a series into (previous `look_back` values, next value) pairs."""
    X = np.array([values[i - look_back:i] for i in range(look_back, len(values))])
    return X[..., np.newaxis], values[look_back:]


def prepare(close, look_back=LOOK_BACK, train_share=0.8):
    """Split by time, then scale using the training part only."""
    values = close.to_numpy(dtype=float).reshape(-1, 1)
    split = int(len(values) * train_share)
    if split <= look_back or split >= len(values):
        raise ValueError(f"Not enough rows: {len(values)} for a look-back of {look_back} days")

    # Fitting on all rows would leak the test period's price range into training
    scaler = MinMaxScaler().fit(values[:split])
    scaled = scaler.transform(values).ravel()

    X_train, y_train = create_windows(scaled[:split], look_back)
    # The first test window reaches back into the training days, which are already known by then
    X_test, y_test = create_windows(scaled[split - look_back:], look_back)
    return X_train, y_train, X_test, y_test, scaler, split


def build_model(look_back=LOOK_BACK):
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.layers import LSTM, Dense

    model = Sequential([
        Input((look_back, 1)),
        LSTM(50, return_sequences=True),
        LSTM(50),
        Dense(1),
    ])
    model.compile(loss="mean_squared_error", optimizer="adam")
    return model


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--plot", help="save the chart to this file instead of showing it")
    args = parser.parse_args()

    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.utils import set_random_seed

    set_random_seed(42)
    close = load_prices(args.csv)
    X_train, y_train, X_test, y_test, scaler, split = prepare(close)

    model = build_model()
    # Keras takes the validation share from the end of the training data, so it stays in time order
    model.fit(X_train, y_train, epochs=args.epochs, batch_size=64, validation_split=0.1, verbose=2,
              callbacks=[EarlyStopping(patience=5, restore_best_weights=True)])

    def to_price(values):
        return scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()

    actual = to_price(y_test)
    predicted = to_price(model.predict(X_test, verbose=0))
    yesterday = to_price(X_test[:, -1, 0])

    print(f"Test days:                        {len(actual)}")
    print(f"LSTM RMSE:                        {rmse(actual, predicted):.2f}")
    print(f"Baseline RMSE (same as yesterday): {rmse(actual, yesterday):.2f}")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))
    plt.plot(close.index, close, label="Actual")
    plt.plot(close.index[split:], predicted, label="LSTM prediction (test period)")
    plt.title("Next-day closing price")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.savefig(args.plot) if args.plot else plt.show()


if __name__ == "__main__":
    main()
