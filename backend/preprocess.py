import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess(df):
    df = df.copy()

    # 🔍 Detect columns
    datetime_col = None
    target_col = None

    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            datetime_col = col

        if "load" in col.lower() or "demand" in col.lower():
            target_col = col

    if target_col is None:
        raise Exception("No target column (load/demand) found!")

    # 🕒 Handle datetime
    if datetime_col:
        df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
        df['hour'] = df[datetime_col].dt.hour
        df['day'] = df[datetime_col].dt.dayofweek
        df = df.drop(columns=[datetime_col])

    # Keep only numeric
    df = df.select_dtypes(include=['number'])

    # Fill missing values
    df = df.fillna(df.mean())

    # ✅ USE detected column
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler