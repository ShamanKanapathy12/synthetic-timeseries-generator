class DataGeneratorPrompt:
    def generate_prompt(self, few_rows, chunk_size, stock_data):
        if stock_data:
            return f'''Forecast {chunk_size} days of additional rows of stock data based on the following examples:
            {few_rows}
            
            Ensure that the forecasted data follows the holidays specific to the given dataset.
            Ensure that the generated data follows the same structure and format and exact column names as the examples provided.
            Provide the data in csv format without any headers, symbols, explanatory text, or additional information.
            '''
        
        return f'''Generate {chunk_size} additional rows of data based on the following examples:
        {few_rows}

        Ensure that the generated data follows the same structure and format exact column names as the examples provided.
        Ensure that you dont mention the thinking process.
        Provide the data in csv format without any headers, symbols, explanatory text, or additional information.
        '''
    