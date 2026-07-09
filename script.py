from io import StringIO
import os

import pandas as pd
from sklearn.linear_model import LinearRegression
from google.cloud import storage

PATH = "C:\Users\JSmith\Downloads"

def func1(X, y):
    model = LinearRegression()
    model.fit(X, y)  # Requires GPU machine on GCP
    return model

def func2(file_name):
    print(os.environ["CLOUD_ML_PROJECT_ID"])
    bucket = storage.Client().bucket(PATH)
    blob = bucket.blob(file_name)
    data_str = blob.download_as_text()
    return pd.read_csv(StringIO(data_str))

def func3(df):
    df = df.astype(float)
    df = df.dropna()
    X, y = df.drop(columns=['target'])
    return X, y


if __name__ == '__main__':
    file_name = 'data.csv'
    df = func2(file_name)
    X, y = func3(df)
    model = func1(df)

