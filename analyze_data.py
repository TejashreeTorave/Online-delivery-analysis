import pandas as pd

# 1. Load the CSV file into a DataFrame
# Note: Make sure the file name is exactly 'Dataset .csv'
df = pd.read_csv("Dataset .csv") 

# 2. Perform a basic check
print("Data Load Successful!")
print(f"Total Rows: {df.shape[0]}, Total Columns: {df.shape[1]}")

# 3. Display the first few rows
print("\nFirst 3 rows of the data:")
print(df.head(3).to_markdown(index=False))