import pandas as pd
import os

def load_kaggle_data():
    """
    Loads the smart grid dataset from local data folder.
    Automatically handles file existence and gives clear errors.
    """

    # File path (with space handled correctly)
    file_path = os.path.join("data", "continuous dataset.csv")

    # ❌ If file not found → give clear error
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset not found at {file_path}. "
            "Make sure 'continuous dataset.csv' is inside the 'data' folder."
        )

    # ✅ Load dataset
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise Exception(f"Error reading CSV file: {e}")

    # ✅ Basic cleaning (optional but useful)
    df.columns = df.columns.str.strip()  # remove spaces in column names

    return df