import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # For more visually appealing plots
from sklearn.datasets import load_iris  # Example dataset
import numpy as np  # For numerical operations

# Task 1: Load and Explore the Dataset
# Option 1: Load the Iris Dataset from sklearn
try:
    iris_data = load_iris()
    iris = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
    iris['target'] = iris_data.target  # Add the target/species column
    iris['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)
    print("Iris dataset loaded successfully from sklearn.")

except Exception as e:
    print(f"Error loading Iris dataset from sklearn: {e}")
    iris = None  # Ensure iris is None if loading fails

# Option 2: Load a CSV file (Uncomment and modify for your CSV dataset)
# try:
#     file_path = 'your_data.csv'  # Replace with your file path
#     iris = pd.read_csv(file_path)
#     print(f"Dataset loaded successfully from {file_path}")
# except FileNotFoundError:
#     print(f"Error: File not found at {file_path}")
#     iris = None
# except Exception as e:
#     print(f"Error loading dataset: {e}")
#     iris = None

if iris is not None:
    # Display the first few rows
    print("\nFirst 5 rows of the dataset:")
    print(iris.head())

    # Explore the structure
    print("\nDataset Info:")
    print(iris.info())

    # Check for missing values
    print("\nMissing values:")
    print(iris.isnull().sum())

    # Handle missing values (if any) - Example: Fill with mean for numerical columns
    # for col in iris.columns:
    #    if iris[col].isnull().any() and pd.api.types.is_numeric_dtype(iris[col]):
    #       iris[col].fillna(iris[col].mean(), inplace=True) # Replace nan values with mean
    #    elif iris[col].isnull().any(): # Handling missing values in categorical columns
    #       iris[col].fillna(iris[col].mode()[0], inplace=True) # Fill with the mode


    # Verify missing values are handled
    print("\nMissing values after handling:")
    print(iris.isnull().sum())



    # Task 2: Basic Data Analysis
    print("\nBasic Statistics:")
    print(iris.describe())

    # Grouping and computing the mean
    print("\nMean petal length by species:")
    print(iris.groupby('species')['petal length (cm)'].mean())

    # Additional analysis (e.g., correlation matrix)
    correlation_matrix = iris.corr(numeric_only=True)
    print("\nCorrelation Matrix:")
    print(correlation_matrix)



    # Task 3: Data Visualization
    # Set a consistent style for the plots
    sns.set_style("whitegrid")

    # 1. Line chart (If you have time series data - adapt for your dataset if needed)
    #  In the iris dataset there isn't time series data, so this part will plot the petal length for each row as a line plot
    plt.figure(figsize=(10, 6))
    plt.plot(iris.index, iris['petal length (cm)'], marker='o', linestyle='-', color='skyblue')
    plt.title('Petal Length vs. Sample Index', fontsize=16)
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Petal Length (cm)', fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 2. Bar chart
    plt.figure(figsize=(8, 6))
    species_means = iris.groupby('species')['petal length (cm)'].mean()
    species_means.plot(kind='bar', color=['skyblue', 'lightcoral', 'lightgreen'])
    plt.title('Average Petal Length per Species', fontsize=16)
    plt.xlabel('Species', fontsize=12)
    plt.ylabel('Average Petal Length (cm)', fontsize=12)
    plt.xticks(rotation=0)  # Keep x-axis labels horizontal
    plt.tight_layout()
    plt.show()

    # 3. Histogram
    plt.figure(figsize=(8, 6))
    plt.hist(iris['sepal length (cm)'], bins=10, color='lightcoral', edgecolor='black')
    plt.title('Distribution of Sepal Length', fontsize=16)
    plt.xlabel('Sepal Length (cm)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.show()

    # 4. Scatter plot
    plt.figure(figsize=(8, 6))
    plt.scatter(iris['sepal length (cm)'], iris['petal length (cm)'], c=iris['target'], cmap='viridis')
    plt.title('Sepal Length vs. Petal Length', fontsize=16)
    plt.xlabel('Sepal Length (cm)', fontsize=12)
    plt.ylabel('Petal Length (cm)', fontsize=12)
    plt.colorbar(label='Species')  # Add colorbar to indicate species
    plt.tight_layout()
    plt.show()

    # 5. Box plot (Added as a bonus)
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='species', y='sepal width (cm)', data=iris, palette='pastel')
    plt.title('Sepal Width Distribution by Species', fontsize=16)
    plt.xlabel('Species', fontsize=12)
    plt.ylabel('Sepal Width (cm)', fontsize=12)
    plt.tight_layout()
    plt.show()

    # 6. Pairplot (Added as a bonus - useful for understanding relationships between multiple features)
    sns.pairplot(iris, hue='species', palette='husl')
    plt.suptitle('Pairplot of Iris Dataset Features', y=1.02, fontsize=16)
    plt.tight_layout()
    plt.show()


    # Findings and Observations:

    # The average petal length varies significantly between species.
    # There is a strong positive correlation between sepal length and petal length.
    # The boxplot reveals the distribution of sepal width for each species and highlights potential outliers.
    # The pairplot gives a comprehensive view of the relationship between all the features and species.

else:
    print("No dataset loaded. Please ensure the file path is correct or sklearn is installed.")