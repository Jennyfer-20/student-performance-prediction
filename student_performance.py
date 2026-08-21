# ============================================
# Student Performance Prediction
# ============================================

# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# Step 2: Load dataset
data = pd.read_csv("student_data.csv")


# Step 3: Understand the dataset

print("First 5 rows:")
print(data.head())

print("\nDataset information:")
print(data.info())

print("\nMissing values:")
print(data.isnull().sum())


# Step 4: Data Visualization

plt.scatter(data["study_hours"], data["final_score"])

plt.xlabel("Study Hours")
plt.ylabel("Final Score")

plt.title("Study Hours vs Final Score")

plt.show()


# Step 5: Select Features (X)

X = data[
    [
        "study_hours",
        "attendance",
        "previous_score",
        "assignments",
        "sleep_hours"
    ]
]


# Step 6: Select Target (y)

y = data["final_score"]


print("\nFeatures (X):")
print(X)

print("\nTarget (y):")
print(y)


# Step 7: Split data into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTraining data:")
print(X_train)

print("\nTesting data:")
print(X_test)


# Step 8: Create the model

model = LinearRegression()


# Step 9: Train the model

model.fit(X_train, y_train)

print("\nModel training completed!")


# Step 10: Make predictions

predictions = model.predict(X_test)

print("\nPredicted scores:")
print(predictions)


# Step 11: Compare actual and predicted scores

print("\nActual vs Predicted:")

for actual, predicted in zip(y_test, predictions):
    print(
        f"Actual: {actual} | Predicted: {predicted:.2f}"
    )


# Step 12: Evaluate the model

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nModel Performance:")
print("MAE:", mae)
print("R2 Score:", r2)


# Step 13: Save the trained model

pickle.dump(model, open("model.pkl", "wb"))

print("\nModel saved successfully!")