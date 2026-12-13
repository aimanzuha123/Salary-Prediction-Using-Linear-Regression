
# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load dataset
url = "https://raw.githubusercontent.com/ybifoundation/Dataset/main/Salary%20Data.csv"
df = pd.read_csv(url)

print(df.head())

# Explore the dataset
print(df.shape)
print(df.columns)
print(df.describe())

# Select the required columns
cdf = df[["Experience Years", "Salary"]]
print(cdf.head())

# Create scatter plot
plt.figure(figsize=(8, 5))
plt.scatter(
    cdf["Experience Years"],
    cdf["Salary"],
    color="red"
)
plt.xlabel("Experience Years")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.show()

# Train and test split
X = cdf[["Experience Years"]]
y = cdf["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
