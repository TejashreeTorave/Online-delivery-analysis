import pandas as pd
import numpy as np

# --- 1. Load Data and Preprocessing ---
file_path = "Dataset .csv"
df = pd.read_csv(file_path)

# Handle missing values in Cuisines (Imputation)
df['Cuisines'].fillna('Unknown', inplace=True)
print("Data loaded and 'Cuisines' missing values handled.\n")

# -------------------------------------------------------------
# Task Part A: Calculate basic statistical measures for numerical columns
# -------------------------------------------------------------
print("--- 1. Basic Statistical Measures for Numerical Columns ---")

# Use the .describe() method and transpose the output for readability
numerical_stats = df.describe().transpose()

# Display only the key statistical measures
print(numerical_stats[['mean', 'std', 'min', 'max', '25%', '50%', '75%']].to_markdown(floatfmt=".2f"))

# -------------------------------------------------------------
# Task Part B & C: Explore the distribution of categorical variables 
# and Identify the top cities/cuisines
# -------------------------------------------------------------
print("\n--- 2. Distribution of Categorical Variables (Top 10 Counts) ---")

# City distribution
city_counts = df['City'].value_counts().head(10).reset_index()
city_counts.columns = ['City', 'Restaurant Count']
print("\n**Top 10 Cities**")
print(city_counts.to_markdown(index=False))

# Country Code distribution
country_counts = df['Country Code'].value_counts().head(10).reset_index()
country_counts.columns = ['Country Code', 'Restaurant Count']
print("\n**Top 10 Country Codes**")
print(country_counts.to_markdown(index=False))

# Identify Top Individual Cuisines (Handling Multi-Value Cell)
# 1. Split the Cuisines string by ', '
# 2. Explode the list into new rows
# 3. Count the frequency of each individual cuisine
cuisine_list = df['Cuisines'].str.split(', ').explode()
top_cuisines = cuisine_list.value_counts().head(10).reset_index()
top_cuisines.columns = ['Cuisine', 'Restaurant Count']

print("\n**Top 10 Individual Cuisines**")
print(top_cuisines.to_markdown(index=False))