import numpy as np
import pandas as pd
from sdv.single_table import TVAESynthesizer

from sdv.metadata import Metadata

class TVAE:
    def generate_data(self,date,data,epochs,samples,target):
        data[date]= pd.to_datetime(data[date], errors="coerce")
        n = len(data)
        last_date = data[date][n-1].strftime('%Y-%m-%d')
        data = data.drop(date,axis=1)

        dates = pd.date_range(start=last_date,periods=samples+1, freq='D')
        dates = dates[1:]
        string_date = []
        for i in range(len(dates)):
            string_date.append(dates.strftime('%m/%d/%Y, %r')[i][0:10])

        metadata = Metadata()
        metadata = metadata.detect_from_dataframe(data)
        synthesizer = TVAESynthesizer(metadata,epochs = epochs)
        synthesizer.fit(data)
        synthesized_data = synthesizer.sample(samples)
        synthesized_data.insert(loc=0, column=date, value=string_date)
        if target:
            if ',' in target:
                target = target.split(',')
                target.insert(0,date)
                synthesized_data = synthesized_data[target]
            else:
                synthesized_data = synthesized_data[[date,target]].copy()
        return synthesized_data