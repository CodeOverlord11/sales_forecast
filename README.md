📈 LSTM-Based Sales Forecasting System

A deep learning–based time series forecasting project that predicts future sales using an LSTM (Long Short-Term Memory) neural network.
The system automatically detects the sales-related column, preprocesses data, trains an LSTM model, evaluates performance, and generates future forecasts.

🚀 Features

✅ Automatic sales column detection using heuristics

✅ Time series preprocessing with missing value handling

✅ MinMax scaling for neural network stability

✅ Sequence-based LSTM modeling

✅ Early stopping to prevent overfitting

✅ Multiple evaluation metrics (R², MAE, MSE, RMSE)

✅ Future forecasting for configurable time steps

🧠 Model Overview

The project uses a stacked LSTM architecture to capture temporal dependencies in sales data.

Model architecture:

LSTM layer (50 units, ReLU)
Dropout (0.2)
LSTM layer (50 units, ReLU)
Dropout (0.2)
Dense layers for final regression output

The model is trained using the Adam optimizer and Mean Squared Error (MSE) loss.

📂 Project Structure
.
├── main.py / notebook
├── train.csv
├── README.md

⚠️ This is the original (monolithic) version of the project.
Refactoring into a modular, production-style architecture is planned.

🛠️ Technologies Used

Python
TensorFlow / Keras
NumPy
Pandas
Scikit-learn

📊 Data Requirements

Input data must be in CSV format

Dataset should contain:

•	A numeric column representing sales (e.g., sales, revenue, amount)
•	Missing values are handled automatically
•	Data is scaled to the range (0, 1) before training

⚙️ How It Works

•	Detects sales column using name and statistical heuristics
•	Handles missing values using mean imputation
•	Scales data using MinMaxScaler
•	Creates sequential windows for LSTM input
•	Trains the LSTM model with early stopping
•	Evaluates performance on test data
•	Forecasts future sales using recursive prediction

▶️ Usage
forecaster = LSTMSalesForecaster(df)
results = forecaster.execute_lstm()


metrics = results["metrics"]
future_forecast = results["future_forecast"]

📈 Evaluation Metrics
•	R² Score
•	Mean Absolute Error (MAE)
•	Mean Squared Error (MSE)
•	Root Mean Squared Error (RMSE)
Metrics are computed after inverse-scaling predictions back to original units.

🔮 Future Forecasting

The model generates future predictions by:

Taking the last observed sequence
Predicting the next value
Appending the prediction back into the sequence
Repeating for n future steps
This enables multi-step forecasting without future ground truth.

⚠️ Limitations

Random train-test split (not time-series safe)
Single-feature forecasting
No seasonality decomposition
No model persistence (saving/loading)
Not production-optimized

These limitations are intentionally left for future improvements.

🔧 Future Improvements
•	Time-series aware train/test splitting
•	Modular architecture
•	Multiple feature support
•	Model versioning and persistence
•	REST API for inference
•	Unit tests and logging
•	ARIMA / Transformer model comparison

📌 Disclaimer

This project is intended for educational and experimental purposes and demonstrates the application of LSTM networks to time series forecasting.
