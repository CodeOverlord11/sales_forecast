from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sf_utils import detect_sales_column
import pandas as pd
import numpy as np
import logging

logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
class ProphetModel:
    def __init__(self, df, steps, future_dates):
        self.df = df.copy()
        self.steps = steps
        self.future_dates = future_dates

    def prepare_data(self):
        df = self.df.copy()

    
        sales_col = detect_sales_column(df)
        date_col = [c for c in df.columns if c.lower() == "date"][0]

    
        df[date_col] = pd.to_datetime(df[date_col])

        
        df = df.rename(columns={
            sales_col: "y",
            date_col: "ds"
        })

        
        df = df[["ds", "y"]].dropna().sort_values("ds")

        self.df_prepared = df

    def train_and_evaluate(self):
        df = self.df_prepared

    
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        model = Prophet(yearly_seasonality=True,weekly_seasonality=True,daily_seasonality=False)
        model.fit(self.df_prepared)

        future = model.make_future_dataframe(periods=len(test_df))
        forecast = model.predict(future)

        y_true = test_df["y"].values
        y_pred = forecast["yhat"].iloc[-len(test_df):].values

        metrics = {
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred)
        }

        return metrics, model

    def predict_future(self, model):
        future = model.make_future_dataframe(periods=self.steps)
        forecast = model.predict(future)

        forecast_df = forecast[["ds", "yhat"]].tail(self.steps)
        forecast_df = forecast_df.rename(
            columns={"ds": "date", "yhat": "sales"}
        )

        forecast_df["model"] = "Prophet"
        forecast_df["type"] = "Forecast"

        return forecast_df

    def execute_prophet(self):
        self.prepare_data()
        metrics, model = self.train_and_evaluate()
        forecast_df = self.predict_future(model)
        return metrics, forecast_df
