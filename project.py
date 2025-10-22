from pathlib import Path
import pandas as pd
from sklearn import preprocessing

#Import datasets from file
try:
    # Works if running as a Python script
    base_path = Path(__file__).parent
except NameError:
    # Works if running in a Notebook or interactive session
    base_path = Path.cwd()

project_folder = base_path / "Data"

dfob = pd.read_csv(project_folder / "ObesityDataSet.csv")
dfbmi = pd.read_csv(project_folder / "BloomFitbitAndBMIDataset.csv")
dfins = pd.read_csv(project_folder / "insurance.csv")
dflc = pd.read_csv(project_folder / "lung_cancer.csv")

# Matching Gender across the board, both in column title and binary representaion
# Binary for Insurance
dfins["sex"] = dfins["sex"].replace({"male": 0, "female": 1})

# Column name and binary for Lung Cancer
dflc = dflc.rename(columns={"GENDER": "sex"})
dflc["sex"] = dflc["sex"].replace({"M": 0, "F": 1})

# Column name and binary for Obesity
dfob = dfob.rename(columns={"Gender": "sex"})
dfob["sex"] = dfob["sex"].replace({"Male": 0, "Female": 1})

dfbmi = dfbmi.rename(columns={"Sex": "sex"})
dfbmi["sex"] = dfbmi["sex"].replace({"Male": 0, "Female": 1})

# Lowercase Columns across the board
dfbmi.columns = dfbmi.columns.str.lower()
dfins.columns = dfins.columns.str.lower()
dflc.columns = dflc.columns.str.lower()
dfob.columns = dfob.columns.str.lower()

# Looking at the Lung Cancer dataset, it has 1's and 2's instead of binary. The source
# of the dataset recommneded we use LabelEncoder to streamline the process. we can also
# Change "smoking" name to "smoke" for consistency
le = preprocessing.LabelEncoder()
dflc["smoking"] = le.fit_transform(dflc["smoking"])
dflc["yellow_fingers"] = le.fit_transform(dflc["yellow_fingers"])
dflc["anxiety"] = le.fit_transform(dflc["anxiety"])
dflc["peer_pressure"] = le.fit_transform(dflc["peer_pressure"])
dflc["chronic disease"] = le.fit_transform(dflc["chronic disease"])
dflc["fatigue "] = le.fit_transform(dflc["fatigue "])
dflc["allergy "] = le.fit_transform(dflc["allergy "])
dflc["wheezing"] = le.fit_transform(dflc["wheezing"])
dflc["alcohol consuming"] = le.fit_transform(dflc["alcohol consuming"])
dflc["coughing"] = le.fit_transform(dflc["coughing"])
dflc["shortness of breath"] = le.fit_transform(dflc["shortness of breath"])
dflc["swallowing difficulty"] = le.fit_transform(dflc["swallowing difficulty"])
dflc["chest pain"] = le.fit_transform(dflc["chest pain"])
dflc["lung_cancer"] = le.fit_transform(dflc["lung_cancer"])
dflc = dflc.rename(columns={"smoking": "smoke"})

# For Obesity dataset, we can turn their columns from "yes/no" to binary
dfob["family_history_with_overweight"] = le.fit_transform(
    dfob["family_history_with_overweight"]
)
dfob["favc"] = le.fit_transform(dfob["favc"])
dfob["smoke"] = le.fit_transform(dfob["smoke"])
dfob["scc"] = le.fit_transform(dfob["scc"])

# For Medical Insurance, we can change the name of the "smoker" column to match "smoke"
# and change it's responses to binary
dfins = dfins.rename(columns={"smoker": "smoke"})
dfins["smoke"] = le.fit_transform(dfins["smoke"])

# Ensure consistent data types between our keys
dfbmi["sex"] = dfbmi["sex"].astype("int8")
dfins["sex"] = dfins["sex"].astype("int8")
dflc["sex"] = dflc["sex"].astype("int8")
dfob["sex"] = dfob["sex"].astype("int8")

dfbmi["age"] = dfbmi["age"].astype("int8")
dfins["age"] = dfins["age"].astype("int8")
dflc["age"] = dflc["age"].astype("int8")
dfob["age"] = dfob["age"].astype("int8")


# Joining - Not final
merged_df = dfob.merge(dfins, on=["sex", "age"], how="inner", suffixes=("_ob", "_ins"))

# Used left join to keep more data, inner join resduced it too much
merged_df = merged_df.merge(dfbmi, on=["sex", "age"], how="left", suffixes=("", "_bmi"))

df_all = merged_df.merge(
    dflc, on=["sex", "age"], how="left", suffixes=("", "_lc")
).sort_values(by=["age"])

# Dropped duplicates based on most common columns
df_all = df_all.drop_duplicates(subset=["sex", "age", "height", "weight"])


# Might just drop these columns? For now filled with 0s
fill_na_cols = [
    "smoke",
    "yellow_fingers",
    "anxiety",
    "peer_pressure",
    "chronic disease",
    "fatigue ",
    "allergy ",
    "wheezing",
    "alcohol consuming",
    "coughing",
    "shortness of breath",
    "swallowing difficulty",
    "chest pain",
    "lung_cancer",
]

df_all[fill_na_cols] = df_all[fill_na_cols].fillna(0).astype("int8")

# Created a new smoker column that merges the other smoker columns into one.
df_all["is_smoker"] = (
    (df_all["smoke_ob"] == 1) | (df_all["smoke_ins"] == 1) | (df_all["smoke"] == 1)
).astype("int8")

# Created a new drinker column that merges any alcohol consuming rows, the calc row was not "no"
df_all["drinks_alcohol"] = (
    (df_all["alcohol consuming"] == 1) | (df_all["calc"] != "no")
).astype("int8")

# Dropped unneeded columns
df_all.drop(
    columns=[
        "bmi",
        "smoke_ins",
        "nobeyesdad",
        "smoke_ob",
        "mtrans",
        "sid",
        "bmi_bmi",
        "smoke",
        "alcohol consuming",
        "calc",
        "favc",
        "fcvc",
        "ncp",
        "caec",
        "ch2o",
        "scc",
        "faf",
        "tue",
        "thr",
        "fatburn",
        "cardio",
        "peak",
        "class",
        "yellow_fingers",
        "anxiety",
        "peer_pressure",
        "chronic disease",
        "fatigue ",
        "allergy ",
        "wheezing",
        "coughing",
        "shortness of breath",
        "swallowing difficulty",
        "chest pain",
    ],
    inplace=True,
)

df_all["bmi"] = df_all["weight"] / (df_all["height"] ** 2)
# Categorized age and BMI into bins
age_bins = [18, 30, 40, 50, 65]
age_labels = [
    "Young Adult (18-29)",
    "Adult (30-39)",
    "Middle-Aged (40-49)",
    "Older Adult (50-64)",
]
df_all["age_group"] = pd.cut(
    df_all["age"], bins=age_bins, labels=age_labels, right=False
)

bmi_bins = [0, 18.5, 25, 30, 100]
bmi_labels = ["Underweight", "Healthy", "Overweight", "Obese"]
df_all["bmi_category"] = pd.cut(
    df_all["bmi"], bins=bmi_bins, labels=bmi_labels, right=False
)

print(df_all.info())
print(df_all.head())
print("Sex Value Counts\n", df_all['sex'].value_counts())
print("\nBMI Category Value Counts\n", df_all['bmi_category'].value_counts())
print("\nAge Group Value Counts\n",df_all['age_group'].value_counts())
print("\nRegion Value Counts\n", df_all['region'].value_counts())

#Export to csv
try:
    base_path = Path(__file__).parent
except NameError:
    base_path = Path.cwd()

file_path = base_path / "merged_dataset.csv"

df_all.to_csv(file_path, index=False)
