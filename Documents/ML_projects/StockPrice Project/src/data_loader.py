import pandas as pd


# def load_stock_data(path):
#     # Parse the first column (index) as dates
#     df = pd.read_csv(path, index_col=0, parse_dates=True)
#     df.reset_index(inplace=True)  # move 'Date' from index into a column
#     return df

def load_stock_data(path):
    # Read CSV, skip the second header row (Ticker ...)
    df = pd.read_csv(path, header=[0, 1], index_col=0)

    # Flatten multi-level columns (e.g., ('Price','TSLA') → 'Price')
    df.columns = [col[0] for col in df.columns]

    # Ensure index is datetime
    df.index = pd.to_datetime(df.index, errors="coerce")

    # Drop rows where index is NaT (bad/missing dates)
    df = df[~df.index.isna()]

    # Optional: reset index if you want "Date" as a column
    df = df.reset_index().rename(columns={"index": "Date"})

    return df





