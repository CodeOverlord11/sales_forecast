import pandas as pd
import streamlit as st
import altair as alt

from sf_arima import ARIMAModel
from sf_lstm import LSTModel
from sf_prophet import ProphetModel
from sf_utils import detect_sales_column, detect_date_column,prepare_data


st.title("Sales Forecaster")
st.subheader("Predict sales for a custom time period")

uploaded_file = st.file_uploader("Upload existing sales data (CSV)")


if uploaded_file is not None:
    try:
    
        df = pd.read_csv(uploaded_file)
        sales_col = detect_sales_column(df)
        date_col = detect_date_column(df)

        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)
        st.write("Uploaded file:", uploaded_file)
        st.write("Type:", type(uploaded_file))


        steps = st.number_input(
        "Prediction horizon (days)",
        min_value=1,
        max_value=3650,
        value=30
        )


        last_date = df[date_col].max()
        freq = pd.infer_freq(df[date_col]) or "D"

        future_dates = pd.date_range(
        start=last_date + pd.tseries.frequencies.to_offset(freq),
        periods=steps,
        freq=freq
        )

        with st.status("Training models....",expanded=True) as status:
            st.write("Training ARIMA...")
            arima = ARIMAModel(df, steps, future_dates)
            arima_metrics, arima_forecast = arima.execute_arima()
            
            st.write("Training LSTM(50 epochs)")
            lstm = LSTModel(df, steps, future_dates)
            lstm_metrics, lstm_forecast = lstm.execute_lstm()
            
            st.write("Training Prophet")
            prophet = ProphetModel(df, steps, future_dates)
            prophet_metrics, prophet_forecast = prophet.execute_prophet()


        actual_plot_df = df[[date_col, sales_col]].rename(
        columns={date_col: "date", sales_col: "sales"}
    )


        actual_plot_df["model"] = "Actual"
        arima_forecast["model"] = "ARIMA"
        lstm_forecast["model"] = "LSTM"
        prophet_forecast["model"] = "Prophet"

        plot_df = pd.concat(
        [actual_plot_df, arima_forecast, lstm_forecast, prophet_forecast],
        ignore_index=True
        )


        chart = (
        alt.Chart(plot_df)
        .mark_line()
        .encode(
            x="date:T",
            y="sales:Q",
            color="model:N"
        )
        .properties(width=900, height=450)
        )

        st.altair_chart(chart, use_container_width=True)


        st.subheader(" Model Performance")

        st.write("**ARIMA**", arima_metrics)
        st.write("**LSTM**", lstm_metrics)
        st.write("**Prophet**", prophet_metrics)
    except Exception as e:
        st.write(f"Oops!\nError reading file:{e}")
else:
    st.info("Please upload a CSV file")
    st.stop()
    
