import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.seasonal import seasonal_decompose

class Characteristics:
    # Check for stationarity using Augmented Dickey-Fuller (ADF) test
    def check_stationarity(self, series):
        adf_test = adfuller(series)
        p_value = adf_test[1]
        is_stationary = p_value < 0.05  # p-value < 0.05 means stationary
        return is_stationary
    
    # Function to calculate and return ACF values for a single series
    def get_acf_values(self, series):
        max_lag = min(len(series) // 2, 10)  # Ensure max_lag does not exceed 50% of series length
        acf_values = acf(series, nlags=max_lag, fft=False)
        return acf_values

    # Function to calculate and return ACF values for all columns
    def get_acf_values_for_all_columns(self, df, date_col):
        acf_dict = {}
        
        # Iterate through each column in the DataFrame (excluding the date column)
        for col in df.columns:
            if col != date_col:
                series = df.set_index(date_col)[col] 
                acf_values = self.get_acf_values(series)  
                acf_dict[col] = acf_values  
        
        
        acf_df = pd.DataFrame(acf_dict)
        
        return acf_df
    
    # Function to check for seasonality using ACF
    def check_seasonality(self, series):
        acf_values = self.get_acf_values(series)
        strong_seasonality = any(acf_values[1:] > 0.5)  # Look for significant autocorrelations
        return strong_seasonality
    
    # Function to plot the seasonal decomposition (using additive model)
    def plot_seasonal_decomposition(self, df, date_col, target_cols=None):
        if not target_cols:
            target_cols = df.columns.tolist()
            if date_col in target_cols:
                target_cols.remove(date_col)
        df[date_col] = pd.to_datetime(df[date_col],errors="coerce",utc=True).dt.date
        figures = []

        for col in target_cols:
            series = df.set_index(date_col)[col]
            period = min(12, len(series) // 2)  # Use half the length of the series as the period if it's less than 12

            try:
                if len(series) >= period:  # Only decompose if there are enough observations
                    result = seasonal_decompose(series, model='additive', period=period)
                    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
                    axes[0, 0].plot(result.observed)
                    axes[0, 0].set_title('Observed')

                    axes[0, 1].plot(result.trend)
                    axes[0, 1].set_title('Trend')

                    axes[1, 0].plot(result.seasonal)
                    axes[1, 0].set_title('Seasonal')

                    axes[1, 1].plot(result.resid)
                    axes[1, 1].set_title('Residual')

                    
                    for ax in axes.flat:
                        ax.tick_params(axis='x', labelsize=4)

                    
                    fig.suptitle(f"Seasonal Decomposition of {col}", fontsize=18)
                    plt.tight_layout()
                    figures.append(fig)

                else:
                    print(f"Skipping seasonal decomposition for {col} due to insufficient data (only {len(series)} observations).")

            except ValueError as e:
                print(f"Error in seasonal decomposition for {col}: {e}")

        return figures


    def analyze_time_series(self, df, date_col, target_cols=None):
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(by=date_col).reset_index(drop=True)
        
        if target_cols is None:
            target_cols = [col for col in df.columns if col != date_col]
        
        combined_series = df[target_cols].mean(axis=1)
        
        # Check for stationarity of the combined series
        is_stationary = self.check_stationarity(combined_series)

        # Check for seasonality of the combined series
        has_seasonality = self.check_seasonality(combined_series)

        model_suggestion = ""

        # Recommend model based on stationarity and seasonality of the combined series
        if combined_series.nunique() == 1:  # If all values are constant, recommend Prophet
            model_suggestion = "Prophet"
        elif is_stationary and has_seasonality:
            model_suggestion = "Prophet + GluonTS"
        elif not is_stationary and has_seasonality:
            model_suggestion = "LSTM + GluonTS + Prophet"
        elif is_stationary and not has_seasonality:
            model_suggestion = "Prophet + GluonTS"
        else:
            model_suggestion = "TVAE + LSTM + GluonTS"
        
        return model_suggestion
