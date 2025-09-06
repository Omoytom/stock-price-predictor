import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.models import load_model
from src.data_loader import load_stock_data
from src.preprocessing import preprocess_data

def plot_predictions(df, train_predict, test_predict, y_test_inv, time_step=100):
    # Ensure index is datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    # Create empty arrays for plotting
    train_plot = np.empty_like(df['Close'])
    train_plot[:] = np.nan
    train_plot[time_step:len(train_predict)+time_step] = train_predict.flatten()

    test_plot = np.empty_like(df['Close'])
    test_plot[:] = np.nan
    test_plot[len(train_predict)+(time_step*2):len(df)] = test_predict.flatten()

    # Plot
    plt.figure(figsize=(12,6))
    plt.plot(df.index, df['Close'], label="Actual Price")
    plt.plot(df.index, train_plot, label="Train Prediction")
    plt.plot(df.index, test_plot, label="Test Prediction")
    plt.legend()
    plt.show()



def forecast_future(df, model, scaler, time_step=100, future_days=30):
    # Make sure index is datetime
    df.index = pd.to_datetime(df.index)

    # Start from the last known sequence
    input_seq = df['Close'].values[-time_step:]
    input_seq = scaler.transform(input_seq.reshape(-1, 1)).reshape(1, time_step, 1)

    forecast = []

    for _ in range(future_days):
        pred = model.predict(input_seq, verbose=0)
        forecast.append(pred[0, 0])
        # Update input sequence with prediction
        input_seq = np.append(input_seq[:, 1:, :], [[pred]], axis=1)

    # Inverse transform predictions
    forecast = scaler.inverse_transform(np.array(forecast).reshape(-1, 1)).flatten()

    # Generate proper future dates
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                 periods=future_days, freq="B")  # Business days

    # Return as DataFrame
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted_Close": forecast
    })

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


