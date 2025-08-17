import pandas as pd
import numpy as np

def load_ratings(path='ratings.csv'):
    df = pd.read_csv(path)
    expected = {'UserId','ProductId','Rating','Timestamp'}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"ratings.csv must contain columns {expected}")
    df = df.dropna(subset=['UserId','ProductId','Rating']).copy()
    df['UserId'] = df['UserId'].astype(str)
    df['ProductId'] = df['ProductId'].astype(str)
    try:
        if np.issubdtype(df['Timestamp'].dtype, np.number):
            ts = df['Timestamp'].astype(np.int64)
            df['Timestamp'] = pd.to_datetime(np.where(ts>1e12, ts, ts*1000), unit='ms', errors='coerce')
        else:
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    except Exception:
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Timestamp'] = df['Timestamp'].fillna(df['Timestamp'].dropna().median())
    return df

def ratings_split_train_test(ratings):
    ratings = ratings.sort_values(['UserId','Timestamp']).reset_index(drop=True)
    last_idx = ratings.groupby('UserId').tail(1).index
    train_df = ratings.drop(index=last_idx)
    test_df = ratings.loc[last_idx]
    return train_df, test_df
