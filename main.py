import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from streamlit_utils.page_style_config import PageStyleConfig
from modules.data_pre_processor import DataPreProcessor
from modules.data_generation import DataGenerator
from modules.data_post_processing import DataPostProcessor
from modules.data_characterstics import Characteristics
from prompts.data_generation_prompt import DataGeneratorPrompt
from models.hybrid_model import Hybrid
from models.tvae_synthesizer import TVAE
from models.prophet_model import Prophet_Forecast
from models.lstm_model import LSTMForecast
from models.gluon_model import SeasonalNaiveForecast
from evaluation.test_generated_data import Compare_Data
import json

# Initialize page and style configurations
PageStyleConfig()

with open('config.json', 'r') as f:
    config = json.load(f)

data_pre_processor = DataPreProcessor()
data_generator = DataGenerator()
data_post_processor = DataPostProcessor()
data_generator_prompt = DataGeneratorPrompt()
data_characterstics = Characteristics()
hybrid_model = Hybrid()
tvae_synthesizer = TVAE()
prophet_fc = Prophet_Forecast()
lstm_forecaster = LSTMForecast()
gluonts_forecaster = SeasonalNaiveForecast()
evaluation = Compare_Data()

table_data = {
        "Acceptable Values":['<10%','10-20%','20-30%','>30%'],
        "Performance":['Excellent','Good','Average','Bad']
    }
table_data = pd.DataFrame(table_data).reset_index(drop=True)

def main():
    st.title("Synthetic Data Generator")
    st.divider()

    # Initialize session state variables
    if 'dataset' not in st.session_state:
        st.session_state.dataset = None

    # Upload CSV file (single point)
    uploaded_file = st.file_uploader("Upload Time Series Data (CSV format):", type=["csv"])
    if uploaded_file is not None:
        uploaded_data = pd.read_csv(uploaded_file)
        st.text("Uploaded Data Preview:")
        st.dataframe(uploaded_data)
        date_col = data_pre_processor.get_date_col(uploaded_data)
        figures = data_characterstics.plot_seasonal_decomposition(uploaded_data, date_col)
        col1, _ = st.columns([.5, .5])
        with col1:
            for figure in figures:
                st.pyplot(figure)
        recommended_model = data_characterstics.analyze_time_series(uploaded_data,date_col)
        acf_values = data_characterstics.get_acf_values_for_all_columns(uploaded_data,date_col)
        st.write("ACF-values for n lags : ")
        st.write(acf_values)
        
        

    # Generate Dataset
    st.header("Generate Data")
    st.divider()

    # Model choice (LLMs or Frameworks)
    choice = st.selectbox("Choose between LLM's and frameworks", ['LLMs', 'Frameworks'])
    
    if choice == 'LLMs':
        model = 'OpenAI'
        st.divider()
        
        if model == 'OpenAI':
            st.text("OpenAI")
            col1, col2 = st.columns(2)
            with col1:
                total_rows = st.number_input("Enter total records:", min_value=1, step=1)
            
            if st.button("Generate Data"):
                if uploaded_file is not None:
                    time_series = data_pre_processor.is_time_series(uploaded_data)
                    if time_series:
                        stock_data = data_pre_processor.is_stock_data(uploaded_data)
                        st.session_state.dataset = data_generator.generate_dataset(uploaded_data, total_rows, stock_data, None, data_generator.calculate_chunk_size(uploaded_data))
                        st.success(f"Successfully generated the dataset with {total_rows} records.")
                        st.balloons()
                    else:
                        st.text("Upload a Time Series Data and try again.")

            # Display the generated dataset
            if st.session_state.dataset is not None and not st.session_state.dataset.empty:
                st.subheader("Generated Data")
                st.dataframe(st.session_state.dataset)
                date_col = data_pre_processor.get_date_col(st.session_state.dataset)
                figures = data_characterstics.plot_seasonal_decomposition(st.session_state.dataset, date_col)
                col1, _ = st.columns([.5, .5])
                with col1:
                    for figure in figures:
                        st.pyplot(figure)
            st.divider()
            st.text("Evaluation:")
            test_data = st.file_uploader("Enter Test Data (CSV):", type=["csv"])
            target_col = st.text_input("Enter the target column to test the accuracy: ")

            if st.button("Check Accuracy"):
                if st.session_state.dataset is not None and not st.session_state.dataset.empty and test_data is not None:
                    test_rows = pd.read_csv(test_data)
                    date_col = data_pre_processor.get_date_col(test_rows)
                    evaluation_results = evaluation.Test_data(st.session_state.dataset, test_rows, date_col, target_col) 
                    st.text(evaluation_results)
                    st.table(table_data)

            # Download the generated dataset
            if st.session_state.dataset is not None:
                csv = st.session_state.dataset.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Dataset",
                    data=csv,
                    file_name="synthetic_dataset.csv",
                    mime="text/csv")

    if choice == "Frameworks":
        st.title("Recommended model : " +recommended_model)
        option = st.radio('Select:Do you want to continue with this model?', ['Yes', 'No'])
        if option == "Yes":
            model = recommended_model
        else:
            st.text("Select a model from the dropdown") 
            model = st.selectbox("Select a model", ['LSTM', 'TVAE', 'Prophet', 'GluonTS','Prophet + GluonTS','LSTM + GluonTS + Prophet','TVAE + LSTM + GluonTS'])

        if model in ['LSTM', 'TVAE', 'Prophet', 'GluonTS','Prophet + GluonTS','LSTM + GluonTS + Prophet','TVAE + LSTM + GluonTS']:
            col1, col2 = st.columns(2)
            with col1:
                total_rows = st.number_input("Enter total records:", min_value=1, step=1)
                target_col = st.text_input("Enter target column:")
            
            if st.button("Generate Data"):
                if uploaded_file is not None:
                    time_series = data_pre_processor.is_time_series(uploaded_data)
                    if time_series:
                        date_col = data_pre_processor.get_date_col(uploaded_data)
                        if model == "LSTM":
                            st.session_state.dataset = lstm_forecaster.generate_forecast(uploaded_data, date_col, target_col, total_rows, epochs=800, seq_length=5)
                        elif model == "TVAE":
                            st.session_state.dataset = tvae_synthesizer.generate_data(date_col, uploaded_data, epochs=800, total_rows=total_rows, target=target_col)
                        elif model == "Prophet":
                            dataframe = prophet_fc.prepare_data(uploaded_data, date_col, target_col, None)
                            st.session_state.dataset = prophet_fc.train_and_forecast_single_class(dataframe, total_rows, target_col, date_col)
                        elif model == "GluonTS":
                            st.session_state.dataset = gluonts_forecaster.generate_forecast(uploaded_data, target_col, total_rows, date_col)
                        elif model == "Prophet + GluonTS":
                            model2_df = gluonts_forecaster.generate_forecast(uploaded_data, target_col, total_rows, date_col)
                            dataframe = prophet_fc.prepare_data(uploaded_data, date_col, target_col, None)
                            model1_df = prophet_fc.train_and_forecast_single_class(dataframe, total_rows, target_col, date_col)
                            st.session_state.dataset = hybrid_model.Combine_predictions_2(model1_df,model2_df)
                        elif model == "LSTM + GluonTS + Prophet":
                            model1_df = lstm_forecaster.generate_forecast(uploaded_data, date_col, target_col, total_rows, epochs=50, seq_length=5)
                            model2_df = gluonts_forecaster.generate_forecast(uploaded_data, target_col, total_rows, date_col)
                            dataframe = prophet_fc.prepare_data(uploaded_data, date_col, target_col, None)
                            model3_df = prophet_fc.train_and_forecast_single_class(dataframe, total_rows, target_col, date_col)
                            st.session_state.dataset = hybrid_model.Combine_predictions_3(model1_df,model2_df,model3_df)
                        elif model == "TVAE + LSTM + GluonTS":
                            model1_df = lstm_forecaster.generate_forecast(uploaded_data, date_col, target_col, total_rows, epochs=50, seq_length=5)
                            model2_df = gluonts_forecaster.generate_forecast(uploaded_data, target_col, total_rows, date_col)
                            model3_df = tvae_synthesizer.generate_data(date_col, uploaded_data,300, total_rows , target_col)
                            st.session_state.dataset = hybrid_model.Combine_predictions_3(model1_df,model2_df,model3_df)
                        st.success(f"Successfully generated the dataset with {total_rows} records.")
                        st.balloons()
                    else:
                        st.text("Uploaded data is not time series. Please upload time series data.")

            # Display the generated dataset
            if st.session_state.dataset is not None and not st.session_state.dataset.empty:
                st.subheader("Generated Data")
                st.dataframe(st.session_state.dataset)
                figures = data_characterstics.plot_seasonal_decomposition(st.session_state.dataset, date_col)
                col1, _ = st.columns([.5, .5])
                with col1:
                    for figure in figures:
                        st.pyplot(figure)

            st.divider()
            st.text("Evaluation:")
            test_data = st.file_uploader("Enter Test Data (CSV):", type=["csv"])
            if st.button("Check Accuracy"):
                if st.session_state.dataset is not None and not st.session_state.dataset.empty and test_data is not None:
                    test_rows = pd.read_csv(test_data)
                    date_col = data_pre_processor.get_date_col(test_rows)
                    evaluation_results = evaluation.Test_data(test_rows, st.session_state.dataset, date_col, target_col) 
                    st.text(evaluation_results)
                    st.table(table_data)

            # Download the generated dataset
            if st.session_state.dataset is not None:
                csv = st.session_state.dataset.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Dataset",
                    data=csv,
                    file_name="synthetic_dataset.csv",
                    mime="text/csv")

if __name__ == "__main__":
    main()
