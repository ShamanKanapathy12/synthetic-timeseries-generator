import pandas as pd
import numpy as np

class Compare_Data:

    def Test_data(self,real_data,generated_data,date,target):
        real_data.columns = real_data.columns.map(str.lower)
        generated_data.columns = generated_data.columns.map(str.lower)
        target = target.lower()
        date = date.lower()
        real_data[date] = pd.to_datetime(real_data[date],utc=True).dt.date
        real_data[date] = pd.to_datetime(real_data[date])
        generated_data[date] = pd.to_datetime(generated_data[date],utc=True).dt.date
        generated_data[date] = pd.to_datetime(generated_data[date])
        real_data[target] = pd.to_numeric(real_data[target],downcast='float')
        mae = np.mean(np.abs(real_data[target] - generated_data[target]))
        mae_percent = (mae/np.mean(real_data[target]))*100
        smape = (
    np.mean(
        
            np.abs(real_data[target] - generated_data[target]) /
            ((np.abs(real_data[target]) + np.abs(generated_data[target])) / 2)
        )
) * 100
        return f"""MAE Value: {mae_percent:.2f}%
                 SMAPE VALUE : {smape:.2f}%"""
        

