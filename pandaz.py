# Analyzing Data with Pandas and Visualizing Results with Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ===============================
# Task 1: Load and Explore Dataset
# ===============================

print("=== Task 1: Load and Explore Dataset ===")

try:
    # Load iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # dataframe with features and target
    df['species'] = df['target'].map(dict(zip(range(3), iris.target_names)))  # map numeric target to names
    
    # Show first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Check data types and missing values
    print("\nData Info:")
    print(df.info())
    print("\nMissing values per column:")
    print(df.isnull().sum())
    
    # Clean missing values (if any)
    df = df.dropna()
    print("\nDataset after cleaning (if needed):")
    print(df.head())
    
except Exception as e:
    print(f"Error loading dataset: {e}")


# ===============================
# Task 2: Basic Data Analysis
# ===============================

print("\n=== Task 2: Basic Data Analysis ===")

# Basic statistics
print("\nDescriptive Statistics:")
print(df.describe())

# Group by species and compute mean
grouped = df.groupby("species").mean(numeric_only=True)
print("\nAverage values by species:")
print(grouped)

# Observation example
print("\nObservation: Setosa flowers generally have smaller petal length/width compared to Virginica.")


# ===============================
# Task 3: Data Visualization
# ===============================

print("\n=== Task 3: Data Visualization ===")

# 1. Line Chart - Example: sepal length across first 30 samples
plt.figure(figsize=(8,5))
plt.plot(df.index[:30], df['sepal length (cm)'][:30], marker='o', linestyle='-', label="Sepal Length")
plt.title("Line Chart: Sepal Length for First 30 Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart - Average petal length per species
plt.figure(figsize=(8,5))
grouped['petal length (cm)'].plot(kind="bar", color=['#ff9999','#66b3ff','#99ff99'])
plt.title("Bar Chart: Avg Petal Length by Species")
plt.ylabel("Petal Length (cm)")
plt.xlabel("Species")
plt.show()

# 3. Histogram - Distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=20, edgecolor='black')
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species", palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
