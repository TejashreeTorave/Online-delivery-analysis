# Descriptive Analysis for Restaurant Dataset

This small utility computes basic descriptive statistics and categorical distributions for the provided restaurant dataset (`Dataset .csv`).

Files added:
- `descriptive_analysis.py` - main script that loads the CSV and writes summaries to an output folder.
- `requirements.txt` - minimal dependencies.

Quick start
1. (Optional) Create a virtual environment and activate it.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the analysis (default input file name is `Dataset .csv`):

```powershell
python descriptive_analysis.py --input "Dataset .csv" --top-n 30 --output-dir analysis_out
```

Outputs will be CSV files in the specified output directory.

Additional tools

- `eda_preprocessing.py` - runs a full exploratory data analysis and basic preprocessing (missing value report, type conversions, target distribution checks) and writes summary CSVs and a small report.
- `geospatial_analysis.py` - creates a folium map of restaurants (requires `Latitude` and `Longitude`) and summary plots of restaurants per city/country.
- `modeling_example.py` - simple regression example that trains a RandomForestRegressor to predict `Aggregate rating` using engineered features; includes train/test split and evaluation metrics.

Example: run full EDA and preprocessing

```powershell
python eda_preprocessing.py --input "Dataset .csv" --output-dir eda_output
```

The repository now contains small helper scripts for the tasks described in the assignment. They are intentionally lightweight and meant as a starting point for further analysis. If you want, I can run the EDA now and attach key output files.
