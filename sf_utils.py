from pandas.api.types import is_numeric_dtype
import pandas as pd

from pandas.api.types import is_numeric_dtype
import pandas as pd
from statsmodels.tsa.stattools import acf


def detect_sales_column(df):
    names = ['sales', 'revenue', 'demand', 'quantity',
            'money', 'output', 'profit', 'profits', 'y']

    best_score = -1
    sales_col = None

    for col in df.columns:
        score = 0

        if col.lower().strip() in names:
            score += 5

        if is_numeric_dtype(df[col]):
            score += 3
            val = df[col].dropna()
            if len(val) > 0 and 1 < val.mean() < 1e6:
                score += 2

        if score > best_score:
            best_score = score
            sales_col = col

    if sales_col is None:
        raise ValueError("Could not detect sales column")

    # Rename once
    df.rename(columns={sales_col: "sales"}, inplace=True)

    return "sales"


def detect_date_column(df):
    for col in df.columns:
        col_l = col.lower()
        if col_l in ['date', 'datetime', 'timestamp', 'time', 'ds']:
            df.rename(columns={col: "date"}, inplace=True)
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            return "date"

    # Fallback: try datetime conversion
    for col in df.columns:
        try:
            converted = pd.to_datetime(df[col], errors='coerce')
            if converted.notna().mean() > 0.8:
                df.rename(columns={col: "date"}, inplace=True)
                df["date"] = converted
                return "date"
        except:
            pass

    raise ValueError("Could not detect date column")


    
    
def prepare_data():
    sales_col=detect_sales_column()
    date_col=detect_date_column()
    df=df.rename(columns={sales_col:"sales"})
    df["sales"]=df["sales"].fillna(df["sales"].mean())
    if 'date' in [col.lower() for col in df.columns]:
        date_col=[col for col in df.columns if col.lower()=='date'][0]
        df[date_col]=pd.to_datetime(df[date_col])
        df=df.sort_values(df[date_col])
        sales_data=df[sales_col]
    return sales_data
