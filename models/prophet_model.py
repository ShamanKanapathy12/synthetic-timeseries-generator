import pandas as pd
from prophet import Prophet

class Prophet_Forecast:
    def prepare_data(self,df, date_col, value_col, class_col=None):
        df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.date
        df.rename(columns={date_col: 'ds', value_col: 'y'}, inplace=True)
        if class_col:
            df.rename(columns={class_col: 'class'}, inplace=True)
        return df

# Function to train and forecast for a single class
    def train_and_forecast_single_class(self,df, periods,target,date):
        model = Prophet(daily_seasonality=True)
        model.fit(df[['ds', 'y']])
        
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        forecast['ds'] = pd.to_datetime(forecast['ds']).dt.date
        forecast.rename(columns={'yhat': target,'ds':date},inplace=True)
        forecast = forecast[[date,target]]
        forecast = forecast[len(forecast)-periods:]
        forecast = forecast.reset_index(drop = True)
        return forecast

    # Function to train and forecast for multiple classes
    def train_and_forecast_multiple_classes(self,df, periods,target,date):
        results = pd.DataFrame()
        classes = df['class'].unique()
        
        for cls in classes:
            class_df = df[df['class'] == cls]
            class_df = class_df.sort_values(by='ds')
            
            model = Prophet(daily_seasonality=True)
            model.fit(class_df[['ds', 'y']])
            
            future = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)
            
            forecast['class'] = cls
            results = pd.concat([results, forecast[['ds', 'yhat', 'class']]], ignore_index=True)
        
        results['ds'] = pd.to_datetime(results['ds']).dt.date
        results.rename(columns={'yhat': target,'ds':date},inplace=True)
        results = results[[date,target]]
        results = results[len(results)-periods]
        results = results.reset_index(drop = True)
        return results