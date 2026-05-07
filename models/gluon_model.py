import pandas as pd
import numpy as np
from gluonts.evaluation import make_evaluation_predictions
from gluonts.model.seasonal_naive import SeasonalNaivePredictor
from gluonts.dataset.common import ListDataset
from typing import List, Dict
import logging
 
class SeasonalNaiveForecast:
    def __init__(self, season_length: int = 7):
        """Initialize the SeasonalNaive forecasting class with configurable season length"""
        self.predictor = None
        self.date_column = None
        self.season_length = season_length
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
 
 
    def prepare_data(self, df: pd.DataFrame, target_columns: List[str],date) -> tuple:
        """Prepare the dataset for forecasting multiple targets"""
       
        if self.date_column is None:
            self.date_column = date
            if self.date_column is None:
                raise ValueError("No date column detected. Please check your dataset.")
 
        # Convert dates and sort efficiently
        df[self.date_column] = pd.to_datetime(df[self.date_column], utc=True).dt.date
        df = df.sort_values(by=self.date_column)
 
        # Prepare dataset for GluonTS with separate time series for each target
        time_series = df[[self.date_column] + target_columns].dropna()
        start_date = pd.Timestamp(time_series[self.date_column].min())
       
        # Create a list of datasets, one for each target column
        datasets = [
            {
                'start': start_date,
                'target': time_series[col].values.astype(np.float64)
            }
            for col in target_columns
        ]
       
        return ListDataset(datasets, freq='D'), time_series, target_columns
 
    def generate_forecast(self, df: pd.DataFrame, target_input: List[str],
                         forecast_days: int,date) -> pd.DataFrame:
        """Generate forecast for multiple target columns using SeasonalNaive model"""
        target_columns = [col.strip() for col in target_input.split(',')]
        dataset, time_series, target_cols = self.prepare_data(df, target_columns,date)
       
        last_date = pd.Timestamp(time_series[self.date_column].max())
 
        self.predictor = SeasonalNaivePredictor(
            prediction_length=forecast_days,
            season_length=self.season_length
        )
       
        # Generate predictions
        forecast_it, _ = make_evaluation_predictions(
            dataset=dataset,
            predictor=self.predictor,
            num_samples=100
        )
        forecasts = list(forecast_it)
 
        # Generate forecast dates
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=forecast_days,
            freq='D'
        ).date
 
        # Create forecast DataFrame
        forecast_data = {self.date_column: forecast_dates}
        for i, col in enumerate(target_cols):
            forecast_data[col] = forecasts[i].mean.tolist()
 
        forecast_df = pd.DataFrame(forecast_data)
        self.logger.info(f"Successfully generated forecast for {len(target_columns)} columns")
        return forecast_df