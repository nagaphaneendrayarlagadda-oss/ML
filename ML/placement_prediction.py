import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================================
# PROJECT FOLDERS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "Data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
REPORT_DIR = os.path.join(OUTPUT_DIR, "Report")

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================================
# LOAD DATASET
# ==========================================================

DATASET_PATH = os.path.join(DATA_DIR, "placement_predict_50k_dataset.csv")

df = pd.read_csv(DATASET_PATH)

# ==========================================================
# DATASET INFORMATION
# ==========================================================

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== LAST 5 ROWS ==========")
print(df.tail())

print("\n========== SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFO ==========")
df.info()

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())

print("\n========== NUMERICAL COLUMNS ==========")
numerical = df.select_dtypes(include=["number"])
print("Count :", len(numerical.columns))
print(numerical.columns.tolist())

print("\n========== CATEGORICAL COLUMNS ==========")
categorical = df.select_dtypes(include=["object", "string", "category"])
print("Count :", len(categorical.columns))
print(categorical.columns.tolist())

# ==========================================================
# GRAPH 1 : BAR CHART
# ==========================================================

plt.figure(figsize=(6,4))

sns.countplot(
    data=df,
    x="PlacementStatus"
)

plt.title("Placement Status Distribution")
plt.xlabel("Placement Status")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(os.path.join(PLOT_DIR,
                         "placement_status_distribution.png"))

plt.show()

plt.close()

# ==========================================================
# GRAPH 2 : HISTOGRAM
# ==========================================================

plt.figure(figsize=(6,4))

plt.hist(
    df["CGPA"],
    bins=10,
    edgecolor="black"
)

plt.title("CGPA Distribution")
plt.xlabel("CGPA")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(os.path.join(PLOT_DIR,
                         "cgpa_histogram.png"))

plt.show()

plt.close()

# ==========================================================
# GRAPH 3 : PIE CHART
# ==========================================================

plt.figure(figsize=(6,6))

plt.pie(
    df["Gender"].value_counts(),
    labels=df["Gender"].value_counts().index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Gender Distribution")

plt.tight_layout()

plt.savefig(os.path.join(PLOT_DIR,
                         "gender_distribution.png"))

plt.show()

plt.close()

print("\n===================================")
print("All graphs generated successfully.")
print("Saved inside:", PLOT_DIR)
print("===================================")
print("\nGenerating Scatter Plot...")

plt.figure(figsize=(6,4))

sns.scatterplot(
    data=df,
    x="CGPA",
    y="AttendancePercent",
    color="blue"
)

plt.title("CGPA vs Attendance Percentage")
plt.xlabel("CGPA")
plt.ylabel("Attendance Percentage")

plt.tight_layout()

plt.savefig(os.path.join(PLOT_DIR,"scatter_cgpa_attendance.png"))

plt.show()

plt.close()
print("Generating Box Plot...")

plt.figure(figsize=(6,4))

sns.boxplot(
    data=df,
    x="PlacementStatus",
    y="CGPA"
)

plt.title("CGPA vs Placement Status")
plt.xlabel("Placement Status")
plt.ylabel("CGPA")

plt.tight_layout()

plt.savefig(os.path.join(PLOT_DIR,"boxplot_cgpa_placement.png"))

plt.show()

plt.close()
print("Generating Count Plot...")

plt.figure(figsize=(6,4))

sns.countplot(
    data=df,
    x="Gender",
    hue="PlacementStatus"
)

plt.title("Gender vs Placement Status")
plt.xlabel("Gender")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig(os.path.join(PLOT_DIR,"gender_vs_placement.png"))

plt.show()

plt.close()
print("Generating Correlation Heatmap...")

plt.figure(figsize=(14,10))

numeric_df = df.select_dtypes(include=['number'])

corr = numeric_df.corr()

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig(os.path.join(PLOT_DIR,"correlation_heatmap.png"))

plt.show()

plt.close()
print("Generating Pair Plot...")

pair_columns = [
    "CGPA",
    "AttendancePercent",
    "CodingTestScore",
    "PlacementStatus"
]

sns.pairplot(
    df[pair_columns],
    hue="PlacementStatus"
)

plt.savefig(os.path.join(PLOT_DIR,"pairplot.png"))

plt.show()

plt.close()
print("\n====================================")
print("ALL ANALYSIS COMPLETED SUCCESSFULLY")
print("Graphs saved in:")
print(PLOT_DIR)
print("====================================")