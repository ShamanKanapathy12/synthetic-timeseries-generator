import numpy as np
import pandas as pd

class Hybrid:

    def Combine_predictions_2(self, model1_predictions, model2_predictions):

        weight1 = 0.4
        weight2 = 0.6

        combined_predictions = model1_predictions.copy()

        # Handle numeric columns (int and float)
        for column in model1_predictions.select_dtypes(include=['int64', 'float64']).columns:
            combined_predictions[column] = (weight1 * model1_predictions[column] + weight2 * model2_predictions[column]) / (weight1 + weight2)

        # Handle string and boolean columns
        string_bool_columns = model1_predictions.select_dtypes(include=['object', 'bool']).columns

        def select_string_value(row):
            for column in string_bool_columns:
                model1_col = f"{column}_model1"
                model2_col = f"{column}_model2"
                if row[model1_col] == row[model2_col]:
                    row[column] = row[model1_col]
                else:
                    row[column] = row[model1_col] if weight1 > weight2 else row[model2_col]
            return row

        # Create temporary columns for string and boolean predictions
        for column in string_bool_columns:
            combined_predictions[f"{column}_model1"] = model1_predictions[column]
            combined_predictions[f"{column}_model2"] = model2_predictions[column]

        # Apply the selection logic
        combined_predictions = combined_predictions.apply(select_string_value, axis=1)

        # Drop the temporary columns used for selection
        combined_predictions.drop(columns=[f"{col}_model1" for col in string_bool_columns] + [f"{col}_model2" for col in string_bool_columns], inplace=True)

        return combined_predictions
    
    def Combine_predictions_3(self, model1_predictions, model2_predictions, model3_predictions):

        
        weight1 = 0.3
        weight2 = 0.3
        weight3 = 0.4

        # Copy model1 predictions to start combining
        combined_predictions = model1_predictions.copy()

        # Handle numeric columns (int and float)
        for column in model1_predictions.select_dtypes(include=['int64', 'float64']).columns:
            combined_predictions[column] = (weight1 * model1_predictions[column] + 
                                            weight2 * model2_predictions[column] + 
                                            weight3 * model3_predictions[column]) / (weight1 + weight2 + weight3)

        # Handle string and boolean columns
        string_bool_columns = model1_predictions.select_dtypes(include=['object', 'bool']).columns

        def select_string_value(row):
            for column in string_bool_columns:
                # Temporary columns for each model's predictions
                model1_col = f"{column}_model1"
                model2_col = f"{column}_model2"
                model3_col = f"{column}_model3"
                
                # If all models agree, use that value
                if row[model1_col] == row[model2_col] == row[model3_col]:
                    row[column] = row[model1_col]
                else:
                    # Use the model with the highest weight
                    if weight1 >= max(weight2, weight3):
                        row[column] = row[model1_col]
                    elif weight2 >= max(weight1, weight3):
                        row[column] = row[model2_col]
                    else:
                        row[column] = row[model3_col]
            return row

        # Create temporary columns for string and boolean predictions
        for column in string_bool_columns:
            combined_predictions[f"{column}_model1"] = model1_predictions[column]
            combined_predictions[f"{column}_model2"] = model2_predictions[column]
            combined_predictions[f"{column}_model3"] = model3_predictions[column]

        # Apply the selection logic for string and boolean columns
        combined_predictions = combined_predictions.apply(select_string_value, axis=1)

        # Drop the temporary columns used for selection
        combined_predictions.drop(columns=[f"{col}_model1" for col in string_bool_columns] + 
                                        [f"{col}_model2" for col in string_bool_columns] + 
                                        [f"{col}_model3" for col in string_bool_columns], inplace=True)

        return combined_predictions


