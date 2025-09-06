import pandas as pd

import pandas as pd

def load_stock_data(path):
    # Parse the first column (index) as dates
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.reset_index(inplace=True)  # move 'Date' from index into a column
    return df


