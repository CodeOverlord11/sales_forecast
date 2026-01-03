import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

from pandas.api.types import is_numeric_dtype   # ✅ FIXED

from sklearn.model_selection import train_test_split
from sf_utils import detect_sales_column,prepare_data

class LSTModel:
    def __init__(self, df, n_steps, future_dates):
        self.df = df
        self.n_steps = n_steps
        self.future_dates = future_dates
        self.scaler = MinMaxScaler()

    def create_sequence(self, data):
        data_size=len(self.df)
        
        if data_size>=365:
            seq_length=90
        elif data_size>=100:
            seq_length=30
        else:
            seq_length=max(3,data_size//10)
        X, y = [], []
        
        for i in range(len(data) - seq_length):
            X.append(data[i:i+seq_length])
            y.append(data[i+seq_length])
        return np.array(X), np.array(y)

    def prepare_data(self):
        sales_col = detect_sales_column(self.df)
        values = self.df[sales_col].values.reshape(-1,1)

        scaled = self.scaler.fit_transform(values)
        X, y = self.create_sequence(scaled)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        return X,y,X_train, X_test, y_train, y_test

    def build_model(self, seq_length=3):
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(seq_length,1)),
            Dropout(0.2),
            LSTM(50),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def train_model(self, model, X,y,X_train, y_train, X_test, y_test):
        es = EarlyStopping(
            restore_best_weights=True,
            patience=10
        )
        model.fit(
            X, y,
            validation_data=(X_test, y_test),
            epochs=50,
            batch_size=32,
            callbacks=[es],
            verbose=0
        )

    def evaluate(self, y_true, y_pred):
        y_true = self.scaler.inverse_transform(y_true.reshape(-1,1))
        y_pred = self.scaler.inverse_transform(y_pred)

        return {
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred))
        }

    def forecast_future(self, model, last_seq):
        forecast = []
        current = last_seq.copy()

        for _ in range(self.n_steps):
            pred = model.predict(current.reshape(1,-1,1), verbose=0)
            forecast.append(pred[0,0])
            current = np.append(current[1:], pred)

        forecast = self.scaler.inverse_transform(
            np.array(forecast).reshape(-1,1)
        )

        return pd.DataFrame({
            "date": self.future_dates,
            "sales": forecast.flatten()
        })

    def execute_lstm(self):
        X,y,X_train, X_test, y_train, y_test = self.prepare_data()
        model = self.build_model()
        self.train_model(model, X,y,X_train, y_train, X_test, y_test)

        y_pred = model.predict(X_test)
        metrics = self.evaluate(y_test, y_pred)

        forecast_df = self.forecast_future(model, X[-1])
        return metrics, forecast_df

        
            
        
                
    

