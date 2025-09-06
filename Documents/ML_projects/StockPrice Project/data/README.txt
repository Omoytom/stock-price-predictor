This folder contains the datasets used in the **Stock Price Predictor** project.  
The data covers **two stocks from 2015-01-01 to 2025-06-22**.

## Structure
- **raw/** → Contains the original datasets downloaded from [Yahoo Finance](https://finance.yahoo.com/).
- **processed/** → Contains cleaned and preprocessed datasets used for training and testing the prediction model.

## Notes
- Large datasets may be excluded from this repository. If so, only a sample file is included for testing, while the full dataset can be downloaded separately.
- Each CSV file includes standard stock data columns such as:
  - `Date`
  - `Open`
  - `High`
  - `Low`
  - `Close`
  - `Volume`