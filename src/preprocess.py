import pandas as pd

def load_and_preprocess(path):
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df['time_index'] = range(1, len(df) + 1)
    return df
