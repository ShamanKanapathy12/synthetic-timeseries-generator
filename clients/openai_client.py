from openai import OpenAI
import json

class OpenAIClient:
    def __init__(self, config_path=r'config.json'):
        self.load_config(config_path)
        api_key = self.config['openai_api_key']
        self.openai_ = OpenAI(api_key=api_key)
        self.gpt_model = self.config['gpt_model']
        self.max_tokens = self.config['max_tokens']

    def load_config(self, config_path):
        try:
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        except Exception as e:
            raise Exception(f"Error loading config: {str(e)}")

    def generate_text(self, prompt):
        try:
            response = self.openai_.chat.completions.create(
                model=self.gpt_model,
                messages=[
                    {"role": "system", "content": "You are an expert synthetic data generator for time series."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"Error with OpenAI API: {str(e)}")