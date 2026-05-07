import pandas as pd

class DataPreProcessor:
    
    def __init__(self):
        self.stock_columns = {"open", "high", "low", "close", "volume", "adj close", "symbol", "ticker"}
        self.known_tickers = {"AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"}

    def is_time_series(self, df):
        for col in df.columns:
            if pd.to_datetime(df[col], errors='coerce', utc=True).notna().sum() > len(df) * 0.9:
                return True
        return False
    
    def get_date_col(self,df):
        for col in df.columns:
            if pd.to_datetime(df[col], errors='coerce', utc=True).notna().sum() > len(df) * 0.9:
                return col

    def has_stock_columns(self, df):
        df.columns = df.columns.str.lower()

        if self.stock_columns.intersection(df.columns):
            print("Standard stock columns detected.")
            return True
        else:
            print("No standard stock columns found.")
            return False

    def infer_column_roles(self, df):
        column_roles = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                if df[col].between(0, 10000).all():
                    column_roles[col] = "price"
                elif df[col].between(0, 1e12).all() and df[col].dtype == "int64":
                    column_roles[col] = "volume"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                column_roles[col] = "date"
            elif df[col].astype(str).str.match(r"^[A-Z]+$").all():  
                column_roles[col] = "symbol"
        return column_roles

    def has_stock_behavior(self, df, price_col, volume_col):
        if price_col in df.columns:
            price_changes = df[price_col].pct_change().dropna()
            if price_changes.std() < 0.01:  # Low volatility
                print("Low volatility detected.")
                return False
        if volume_col in df.columns:
            if df[volume_col].max() < 1e6:  # Low volume
                print("Low volume detected.")
                return False
        print("Dataset exhibits stock-like behavior.")
        return True

    def is_stock_data(self, df):
        
        if self.has_stock_columns(df):
            return True

        column_roles = self.infer_column_roles(df)
        print("Inferred column roles:", column_roles)

        if "date" not in column_roles or "price" not in column_roles:
            print("Missing required columns (date or price).")
            return False

        price_col = [col for col, role in column_roles.items() if role == "price"][0]
        volume_col = [col for col, role in column_roles.items() if role == "volume"][0] if "volume" in column_roles else None
        if not self.has_stock_behavior(df, price_col, volume_col):
            return False

        print("Dataset is likely stock data.")
        return True




