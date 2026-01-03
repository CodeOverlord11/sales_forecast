from sf_utils import detect_sales_column
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller,acf

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import numpy as np
import pandas as pd


class ARIMAModel:
    def __init__(self, df, steps, future_dates):
        self.df = df
        self.steps = steps
        self.future_dates = future_dates
        

    
    def check_stationary(self, series):
        p_value = adfuller(series.dropna())[1]
        return p_value <= 0.05

    def make_stationary(self, series, max_diff=2):
        diff_series = series.copy()
        d = 0
        while not self.check_stationary(diff_series) and d < max_diff:
            diff_series = diff_series.diff().dropna()
            d += 1
        return diff_series, d


    def find_best_parameters(self, series, d, max_p=5, max_q=5):
        best_aic = np.inf
        best_order = None

        for p in range(max_p):
            for q in range(max_q):
                try:
                    model = SARIMAX(series, order=(p, d, q))
                    fitted = model.fit()
                    if fitted.aic < best_aic:
                        best_aic = fitted.aic
                        best_order = (p, d, q)
                except:
                    continue
        return best_order
    
    def prepare_data(self):
        sales_col = detect_sales_column(self.df)
        series = self.df[sales_col].fillna(self.df[sales_col].mean())

        if 'date' in [c.lower() for c in self.df.columns]:
            date_col = [c for c in self.df.columns if c.lower() == 'date'][0]
            self.df[date_col] = pd.to_datetime(self.df[date_col])
            self.df = self.df.sort_values(date_col)
            series = self.df[sales_col]

        return series
    def detect_seasonality(self,data):
        
        n_lags=min(len(data)//2,31)
        acf_values=acf(data,nlags=n_lags)
        
        if n_lags>=7 and acf_values[7]>0.4:
            return 7
        if n_lags>=30 and acf_values[30]>0.4:
            return 30
        return 0

    def split_data(self, data, test_size=0.2):
        split_idx = int(len(data) * (1 - test_size))
        return data[:split_idx], data[split_idx:]
    
    def fit_sarimax(self, data,s_order):
        stationary_series, d = self.make_stationary(data)
        s_period=self.detect_seasonality(data)
        
        order = self.find_best_parameters(data, d)

        if order is None:
            order = (1, d, 1)

        model = SARIMAX(data, order=order,seasonal_order=(s_order)).fit()
        return model
    
    def forecast(self,model):
        if model is None:
            raise ValueError("Model not fitted yet")
        return model.forecast(steps=self.steps)

    
    def evaluate(self, y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2_score": r2
        }

    
    def execute_arima(self):
        series = self.prepare_data()
        train, test = self.split_data(series)
        seasonal_order=self.detect_seasonality(series)
        
        if seasonal_order>0:
            s_order=(1,1,1,seasonal_order)
        
        else:
            s_order=(0,0,0,0)

        model=self.fit_sarimax(train,s_order)

        test_forecast = model.forecast(steps=len(test))
        metrics = self.evaluate(test, test_forecast)

        model2=self.fit_sarimax(series,s_order)
        
        future_forecast = self.forecast(model2)
        forecast_df = pd.DataFrame({
            "date": self.future_dates,
            "sales": future_forecast.values
        })

        return metrics, forecast_df
