# Data

The raw data is not committed: it is about 130 MB and can be downloaded from its source.

1. Download the zip from the UCI Machine Learning Repository (dataset #235, licence CC BY 4.0):
   https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
2. Extract `household_power_consumption.txt` into the **repository root**, next to the notebook:

```
AISE4010_Project_Group11_Notebook.ipynb
household_power_consumption.txt   <- place here
```

On its first run, the notebook converts the `.txt` file (`;`-separated, with `?` marking missing values) to `household_power_consumption.csv`. Both files are listed in `.gitignore`.
