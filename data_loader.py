import pandas as pd

def load_data(file_path="Advertising.csv"):
    """
    Load advertising dataset
    """
    return pd.read_csv(file_path)

def prepare_data(df):
    """
    Split features and target
    """
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    return X, y
