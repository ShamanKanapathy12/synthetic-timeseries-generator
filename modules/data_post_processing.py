class DataPostProcessor:
    def parse_response(self, response_text, columns):
        """
        Parses the response text to extract and clean data rows.

        Parameters
        ----------
        response_text : str
            The response text containing the generated data.
        columns : list
            List of column names.

        Returns
        -------
        list
            A list of dictionaries representing the cleaned data rows.
        """
        lines = response_text.strip().split('\n')
        # Filter lines that have the correct number of commas (one less than the number of columns)
        data_lines = [line for line in lines if line.count(',') == len(columns) - 1]
        data = []
        for row in data_lines:
            cells = row.split(',')
            if len(cells) == len(columns):
                row_data = dict(zip(columns, [self.clean_value(cell) for cell in cells]))
                print(row_data)
                data.append(row_data)
            else:
                print(f"Skipping row due to incorrect number of columns: {row}")
        return data
    
    def clean_value(self, value):
        return value.replace('$', '').replace('₹', '').replace('€', '').replace('£', '').replace('%', '').strip()
    
    def save_dataset(self, dataset, topic):
        filename = f"{topic.lower().replace(' ', '_')}_dataset.csv"
        dataset.to_csv(filename, index=False)
        return f"Dataset saved to {filename}"