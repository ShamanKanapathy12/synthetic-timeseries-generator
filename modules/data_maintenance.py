import re

class DataMaintainer:
    def handle_ids(self, generated_rows, id_column, current_id_num, current_id_str):
        if id_column and generated_rows:
            first_id_value = generated_rows[0][id_column]

            if first_id_value.isdigit():
                if current_id_num is None:
                    current_id_num = int(first_id_value)
                ids = list(range(current_id_num, current_id_num + len(generated_rows)))
                current_id_num += len(generated_rows)
            else:
                if current_id_str is None:
                    # Extract the string part of the ID and ensure correct formatting
                    match = re.match(r'(\D*)(\d+)', first_id_value)
                    if match:
                        prefix, number = match.groups()
                        current_id_str = prefix  # Store only the prefix
                        current_id_num = int(number)

                # Ensure proper formatting without `{}` placeholders
                ids = [f"{current_id_str}{str(i).zfill(4)}" for i in range(current_id_num, current_id_num + len(generated_rows))]
                current_id_num += len(generated_rows)

            # Ensure IDs are properly formatted as strings
            ids = [str(id) for id in ids]

            # Assign generated IDs to each row in the generated data.
            for i, row in enumerate(generated_rows):
                row[id_column] = ids[i]

        return generated_rows, current_id_num, current_id_str

    def initialize_variables(self, columns):
        last_values = {col: None for col in columns}
        return last_values

    def update_last_values(self, generated_rows, columns, last_values):
        for col in columns:
            last_values[col] = generated_rows[-1][col] if generated_rows else last_values[col]
        return last_values
