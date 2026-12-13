"""
Elevate Labs AI & ML Internship - Task 2: Exploratory Data Analysis (EDA)
Dataset: Titanic Passenger Survival Dataset
Tools: Pandas, NumPy, Matplotlib, Seaborn, Plotly
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Ensure output directory exists
os.makedirs("screenshots", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")

# 1. Load Dataset
df = pd.read_csv("data/titanic.csv")
print("=" * 60)
print("1. DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("Data Types & Non-Null Counts:")
print(df.info())

# 2. Summary Statistics (Mean, Median, Std, IQR, Skewness)
print(" " + "=" * 60)
print("2. SUMMARY STATISTICS")
print("=" * 60)
numeric_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
desc = df[numeric_cols].describe().T
desc["median"] = df[numeric_cols].median()
desc["iqr"] = desc["75%"] - desc["25%"]
desc["skewness"] = df[numeric_cols].skew()
print(desc[["count", "mean", "median", "std", "min",
      "25%", "75%", "max", "iqr", "skewness"]].round(2))

# 3. Missing Values Check
print("" + "=" * 60)
print("3. MISSING VALUES ANALYSIS")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame(
    {"Missing Count": missing, "Percentage (%)": missing_pct})
print(missing_df[missing_df["Missing Count"] > 0])

# 4. Categorical & Survival Rate Breakdowns
print("" + "=" * 60)
print("4. SURVIVAL RATES BY KEY FEATURES")
print("=" * 60)
print("By Gender (%):")
print((df.groupby("Sex")["Survived"].mean() * 100).round(2))
print("By Passenger Class (%):")
print((df.groupby("Pclass")["Survived"].mean() * 100).round(2))
print("By Embarkation Port (%):")
print((df.groupby("Embarked")["Survived"].mean() * 100).round(2))

# 5. Visualizations
# 5a. Categorical Survival Analysis
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sns.countplot(data=df, x="Survived",
              ax=axes[0], palette=["#d95f02", "#1b9e77"])
axes[0].set_title("Survival Count (0 = No, 1 = Yes)",
                  fontsize=12, fontweight="bold")
axes[0].set_ylabel("Passenger Count")

sns.countplot(data=df, x="Sex", hue="Survived",
              ax=axes[1], palette=["#d95f02", "#1b9e77"])
axes[1].set_title("Survival by Gender", fontsize=12, fontweight="bold")
axes[1].legend(title="Survived", labels=["No (0)", "Yes (1)"])

sns.countplot(data=df, x="Pclass", hue="Survived",
              ax=axes[2], palette=["#d95f02", "#1b9e77"])
axes[2].set_title("Survival by Passenger Class",
                  fontsize=12, fontweight="bold")
axes[2].legend(title="Survived", labels=["No (0)", "Yes (1)"])

plt.tight_layout()
plt.savefig("screenshots/01_categorical_survival_analysis.png", dpi=150)
plt.close()

# 5b. Histograms with KDE & Mean/Median Lines
hist_cols = ["Age", "Fare", "SibSp", "Parch"]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
colors = ["#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
for i, col in enumerate(hist_cols):
    sns.histplot(df[col].dropna(), kde=True,
                 ax=axes[i], color=colors[i], bins=25)
    axes[i].axvline(df[col].mean(), color="red", linestyle="--",
                    linewidth=1.5, label=f"Mean: {df[col].mean():.2f}")
    axes[i].axvline(df[col].median(), color="black", linestyle="-",
                    linewidth=1.5, label=f"Median: {df[col].median():.2f}")
    axes[i].set_title(
        f"Distribution of {col} (Skewness: {df[col].skew():.2f})", fontsize=12, fontweight="bold")
    axes[i].legend()

plt.tight_layout()
plt.savefig("screenshots/02_numeric_histograms.png", dpi=150)
plt.close()

# 5c. Boxplots for Outliers & Subgroup Comparisons
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.boxplot(data=df, y="Age", ax=axes[0, 0], color="#66c2a5")
axes[0, 0].set_title("Boxplot of Age (Outlier Detection)",
                     fontsize=12, fontweight="bold")

sns.boxplot(data=df, y="Fare", ax=axes[0, 1], color="#fc8d62")
axes[0, 1].set_title(
    "Boxplot of Fare (Extreme Right-Skew Outliers)", fontsize=12, fontweight="bold")

sns.boxplot(data=df, x="Pclass", y="Age", hue="Survived",
            ax=axes[1, 0], palette=["#d95f02", "#1b9e77"])
axes[1, 0].set_title("Age Distribution by Class & Survival",
                     fontsize=12, fontweight="bold")

sns.boxplot(data=df, x="Pclass", y="Fare", hue="Survived",
            ax=axes[1, 1], palette=["#d95f02", "#1b9e77"])
axes[1, 1].set_ylim(0, 260)
axes[1, 1].set_title(
    "Fare Distribution by Class & Survival (Zoomed < 260)", fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig("screenshots/03_numeric_boxplots.png", dpi=150)
plt.close()

# 5d. Correlation Matrix Heatmap
corr_matrix = df[numeric_cols].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, linewidths=0.5, square=True)
plt.title("Feature Correlation Matrix (Titanic Dataset)",
          fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("screenshots/04_correlation_matrix.png", dpi=150)
plt.close()

# 5e. Pairplot
pair_df = df[["Survived", "Pclass", "Age", "Fare", "SibSp"]].dropna()
pair_grid = sns.pairplot(pair_df, hue="Survived", palette={
                         0: "#d95f02", 1: "#1b9e77"}, diag_kind="kde", plot_kws={"alpha": 0.6})
pair_grid.fig.suptitle("Pairplot of Key Features Colored by Survival",
                       y=1.02, fontsize=14, fontweight="bold")
pair_grid.savefig("screenshots/05_feature_pairplot.png", dpi=150)
plt.close()

# 5f. Missing Values Heatmap
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap="viridis")
plt.title("Missing Values Heatmap Across Features",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("screenshots/06_missing_values_heatmap.png", dpi=150)
plt.close()

# 5g. Interactive Plotly Chart (exported to HTML)
fig_plotly = px.scatter(
    df.dropna(subset=["Age"]),
    x="Age",
    y="Fare",
    color=df.dropna(subset=["Age"])["Survived"].map(
        {0: "Did Not Survive", 1: "Survived"}),
    symbol="Sex",
    facet_col="Pclass",
    hover_data=["Name", "SibSp", "Parch", "Embarked"],
    title="Interactive Titanic EDA: Age vs. Fare by Class, Gender & Survival",
    color_discrete_map={"Did Not Survive": "#d95f02", "Survived": "#1b9e77"}
)
fig_plotly.write_html("screenshots/interactive_eda_dashboard.html")
print("All static visualizations and interactive Plotly HTML saved to screenshots/!")
