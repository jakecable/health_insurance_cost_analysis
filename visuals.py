import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df_all = pd.read_csv("combined_data.csv")

# 1
plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    df_all["age"],
    df_all["bmi"],
    c=df_all["family_history_with_overweight"],
    cmap="RdYlGn_r",
    alpha=0.6,
)
plt.xlabel("AGE")
plt.ylabel("BMI")
plt.title("AGE vs BMI")
plt.colorbar(scatter, label="History (0=No, 1=Yes)")
plt.show()

# 2
plt.figure(figsize=(15, 10))
sns.countplot(data=df_all, x="bmi_category", hue="region")
plt.show()

# 3
plt.figure(figsize=(15, 10))
sns.barplot(data=df_all, x="region", y="charges", estimator="mean", ci=None)
plt.title("Average Charges by Region")
plt.xlabel("Region")
plt.ylabel("Average Charges")
plt.show()

# 4
plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    df_all["bmi"],
    df_all["charges"],
    c=df_all["is_smoker"],
    cmap="RdYlGn_r",
    alpha=0.6,
    s=30,
)
plt.xlabel("BMI", fontsize=12)
plt.ylabel("Insurance Charges ($)", fontsize=12)
plt.title(
    "BMI vs Insurance Charges (Colored by Smoking Status)",
    fontsize=14,
    fontweight="bold",
)
plt.colorbar(scatter, label="Smoker (0=No, 1=Yes)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
# plt.savefig("bmi_vs_charges.png", dpi=300, bbox_inches="tight")
plt.show()

# 5
plt.figure(figsize=(10, 6))
charge_bins = [0, 10000, 20000, 30000, 50000, 100000]
charge_labels = ["<$10k", "$10-20k", "$20-30k", "$30-50k", ">$50k"]
df_all["charge_category"] = pd.cut(
    df_all["charges"], bins=charge_bins, labels=charge_labels
)
smoker_charge_dist = (
    pd.crosstab(df_all["charge_category"], df_all["is_smoker"], normalize="columns")
    * 100
)
ax = smoker_charge_dist.plot(kind="bar", width=0.8, color=["green", "red"])
plt.title(
    "Insurance Charge Distribution: Smoking Impact",
    fontsize=10,
    fontweight="bold",
    pad=20,
)
plt.xlabel("Insurance Charge Range", fontsize=10)
plt.ylabel("Percentage of Customers", fontsize=10)
plt.legend(["Non-Smokers", "Smokers"], title="Type", fontsize=10, title_fontsize=10)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 6
col_list = [
    "sex",
    "bmi",
    "charges",
    "age",
    "family_history_with_overweight",
    "is_smoker",
]
plt.figure(figsize=(15, 7))
sns.heatmap(
    df_all[col_list].corr(), annot=True, vmin=-1, vmax=1, fmt=".2f", cmap="Spectral"
)
plt.show()
