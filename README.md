# Stock Prediction Using LSTM

Predicts a stock's next closing price from the previous 100 days with a two-layer LSTM, then checks whether it beats a simple baseline.

A learning project, not a trading tool.

## Run it

```bash
pip install -r requirements.txt
python stock_pred_using_lstm.py prices.csv
```

The CSV needs a `date` and a `close` column. The project was first built on a Kaggle dataset of Netflix prices from 2014 to 2023, which is not included here.

Options: `--epochs 30` sets the maximum number of training rounds, and `--plot chart.png` saves the chart.

## How it works

1. **Split by time.** The first 80% of days are for training and the last 20% for testing. Shuffling would let the model learn from the future.
2. **Scale with training data only.** Fitting the scaler on every row would leak the test period's price range into training.
3. **Build windows.** Each example is 100 days of prices, and the target is the next day's price.
4. **Train.** Two LSTM layers of 50 units and one output. Training stops early when the validation loss stops improving.
5. **Compare with a baseline.** The baseline says tomorrow's price will equal today's.

## Reading the result

The script prints the RMSE, the typical error in price units, for the LSTM and for the baseline. Daily prices are close to a random walk, so the baseline is hard to beat. If the LSTM's error is not lower, it has not learned anything useful, however good the chart looks.

## Tests

```bash
pytest
```
