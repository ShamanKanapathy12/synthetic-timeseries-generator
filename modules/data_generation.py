import pandas as pd
import streamlit as st
import tiktoken
from prompts.data_generation_prompt import DataGeneratorPrompt
from modules.data_maintenance import DataMaintainer
from modules.data_post_processing import DataPostProcessor
from clients.openai_client import OpenAIClient

class DataGenerator:
    def __init__(self):
        self.data_generator_prompt = DataGeneratorPrompt()
        self.data_maintainer = DataMaintainer()
        self.data_post_processor = DataPostProcessor()
        self.openai_client = OpenAIClient()
    
    def calculate_chunk_size(self, df):
        try:
            token_limit = self.openai_client.max_tokens
            first_row = df.head(1).to_csv(index=False)
 
            # Calculate token size for one row
            enc = tiktoken.encoding_for_model(self.openai_client.gpt_model)
            token_size_per_row = len(enc.encode(first_row))
 
            # Calculate the number of rows that can fit within the token limit
            rows_per_chunk = token_limit // token_size_per_row
            rounded_chunk_size = (rows_per_chunk // 10) * 10
            return max(1, rounded_chunk_size)
        except AttributeError:
            return None

    def generate_chunk(self, last_chunk, chunk_size, last_values, id_column, current_id_num, current_id_str, stock_data, model):
        prompt = self.data_generator_prompt.generate_prompt(last_chunk.to_csv(index=False), chunk_size, stock_data)
        response_text = self.openai_client.generate_text(prompt)
        if response_text:
            generated_rows = self.data_post_processor.parse_response(response_text, last_chunk.columns)
            generated_rows, current_id_num, current_id_str = self.data_maintainer.handle_ids(generated_rows, id_column, current_id_num, current_id_str)
            last_values = self.data_maintainer.update_last_values(generated_rows, last_chunk.columns, last_values)
            return pd.DataFrame(generated_rows), last_values, current_id_num, current_id_str
        return pd.DataFrame(), last_values, current_id_num, current_id_str
    
    def generate_dataset(self, few_rows, total_rows, stock_data, model, chunk_size=20):
        all_rows = pd.DataFrame()
        total_generated_rows = 0  # Track the total number of rows generated
        current_id_num = None
        current_id_str = None
        id_column = next((col for col in few_rows.columns if "id" in col.lower()), None)  # check if the "ID" column is required
        last_values = self.data_maintainer.initialize_variables(few_rows.columns)
        last_chunk = few_rows
        # Loop to generate data in chunks
        while total_generated_rows < total_rows:
            current_chunk_size = min(chunk_size, total_rows - total_generated_rows)
            generated_chunk, last_values, current_id_num, current_id_str = self.generate_chunk(last_chunk, current_chunk_size, last_values, id_column, current_id_num, current_id_str, stock_data,model)
            if not generated_chunk.empty:
                all_rows = pd.concat([all_rows, generated_chunk], ignore_index=True)
                total_generated_rows += len(generated_chunk)
                last_chunk = generated_chunk.copy()
            else:
                break

        return all_rows