import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.models import load_model
from src.data_loader import load_stock_data
from src.preprocessing import preprocess_data

def plot_predictions(y_train, y_train_pred, y_test, y_test_pred, scaler):
    # Inverse transform
    y_train = scaler.inverse_transform(y_train.reshape(-1, 1))
    y_train_pred = scaler.inverse_transform(y_train_pred)
    y_test = scaler.inverse_transform(y_test.reshape(-1, 1))
    y_test_pred = scaler.inverse_transform(y_test_pred)

    # Plot with simple indices instead of dates
    plt.figure(figsize=(10, 6))
    plt.plot(y_train, label="Train Actual")
    plt.plot(y_train_pred, label="Train Predicted")
    plt.plot(range(len(y_train), len(y_train) + len(y_test)), y_test, label="Test Actual")
    plt.plot(range(len(y_train), len(y_train) + len(y_test)), y_test_pred, label="Test Predicted")
    plt.legend()
    plt.show()




# def forecast_future(df, model, scaler, time_step=100, future_days=30):
#     # Make sure index is datetime
#     df.index = pd.to_datetime(df.index)
#
#     # Start from the last known sequence
#     input_seq = df['Close'].values[-time_step:]
#     input_seq = scaler.transform(input_seq.reshape(-1, 1)).reshape(1, time_step, 1)
#
#     forecast = []
#
#     for _ in range(future_days):
#         pred = model.predict(input_seq, verbose=0)
#         forecast.append(pred[0, 0])  # store scalar
#
#         # reshape pred to (1, 1, 1) before appending
#         input_seq = np.append(input_seq[:, 1:, :], pred.reshape(1, 1, 1), axis=1)
#
#     # Inverse transform predictions
#     forecast = scaler.inverse_transform(np.array(forecast).reshape(-1, 1)).flatten()
#
#     # Generate proper future dates
#     last_date = df.index[-1]
#     future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
#                                  periods=future_days, freq="B")  # Business days
#
#     # Return as DataFrame
#     forecast_df = pd.DataFrame({
#         "Date": future_dates,
#         "Predicted_Close": forecast
#     })
#
#     return forecast_df

def forecast_future(df, model, scaler, time_step=100, future_days=30):
    # Last sequence from dataset
    last_sequence = df['Close'].values[-time_step:]
    input_seq = scaler.transform(last_sequence.reshape(-1, 1)).reshape(1, time_step, 1)

    preds = []
    for _ in range(future_days):
        pred = model.predict(input_seq, verbose=0)  # shape (1,1)
        preds.append(pred[0, 0])  # store scalar

        # reshape prediction to match (1,1,1)
        pred_reshaped = pred.reshape(1, 1, 1)

        # append correctly
        input_seq = np.append(input_seq[:, 1:, :], pred_reshaped, axis=1)

    # Inverse transform predictions
    preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1))

    # Ensure index is datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")

    # 🔑 Generate future dates based on last date in dataset
    last_date = df.index[-1]  # assumes Date is index
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                 periods=future_days, freq="B")  # B = business days

    forecast_df = pd.DataFrame({"Date": future_dates, "Predicted_Close": preds.flatten()})
    return forecast_df


def main(file_path,future_days=30):
    # 1. Load dataset
    df = load_stock_data(file_path)
    if 'Date' not in df.columns:
        df = df.copy().reset_index()
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)

    # 2. Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df, time_step=100)

    # 3. Load trained model
    model = load_model("models/saved/lstm_stock.h5")
    print("Trained model loaded successfully")

    # 4. Train/Test Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 5. Plot train/test comparison
    plot_predictions(y_train, y_train_pred, y_test, y_test_pred, scaler)

    # 6. Forecast future prices
    forecast_df = forecast_future(df, model, scaler, time_step=100, future_days=future_days)
    print("\nFuture Forecast:")
    print(forecast_df.head())

    # Plot future forecast
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Close'], label="Historical Prices")
    plt.plot(forecast_df['Date'], forecast_df['Predicted_Close'], label="Future Forecast", color="orange")
    plt.legend()
    plt.title("Stock Price Forecast (Next 30 Days)")
    plt.xlabel("Date")
    plt.ylabel("Stock Price")
    plt.show()


if __name__ == "__main__":
    main()


