import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
 
class LSTMForecast:
    def generate_forecast(self, df, date_column, close_column, num_days, epochs, seq_length):
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")
        df = df.dropna(subset=[date_column, close_column])
       
        last_date = df[date_column].iloc[-1].strftime('%Y-%m-%d')
        data = df[[close_column]].dropna()
 
        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(data)
 
        def create_sequences(data, seq_length):
            X = []
            for i in range(len(data) - seq_length):
                X.append(data[i:i+seq_length])
            return np.array(X)
 
        X_train = create_sequences(data_scaled, seq_length)
        y_train = data_scaled[seq_length:]
 
        model = Sequential([
            LSTM(128, activation='relu', input_shape=(seq_length, 1), return_sequences=True),
            LSTM(64, activation='relu', return_sequences=False),
            Dense(64, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
 
        early_stop = EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
        model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=1, callbacks=[early_stop])
 
        last_sequence = data_scaled[-seq_length:]
        future_predictions = []
        for _ in range(num_days):
            pred = model.predict(last_sequence.reshape(1, seq_length, 1))
            future_predictions.append(pred[0])
            last_sequence = np.vstack([last_sequence[1:], pred[0]])
 
        future_prices = scaler.inverse_transform(future_predictions)
        future_dates = pd.date_range(start=last_date, periods=num_days)
 
        forecast_df = pd.DataFrame(future_prices, columns=[close_column])
        forecast_df.insert(0, date_column, future_dates)
        return forecast_df