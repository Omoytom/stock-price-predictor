import os
from tensorflow.keras.callbacks import EarlyStopping
from src.data_loader import load_stock_data
from src.preprocessing import preprocess_data
from src.model import create_lstm

def main(file_path):
    # Load and preprocess data
    df = load_stock_data(file_path)
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    # Build model
    model = create_lstm(X_train)

    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    # Save final model
    os.makedirs("models/saved", exist_ok=True)
    model.save("models/saved/lstm_stock.h5")
    print(" Model saved in models/saved/")

