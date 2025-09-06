This folder contains the core source code for the Stock Price Predictor project.

## Files
- **data_loader.py** → Functions to load raw stock data.
- **preprocessing.py** → Preprocessing pipeline (scaling, feature extraction, sequence creation).
- **model.py** → Defines the LSTM model architecture.
- **train.py** → Training script with checkpointing and final model saving.
- **predict.py** → Loads a trained model and generates predictions.


## Usage
- Train the model:
  python src/train.py