# Project 04: First Machine Learning Classifier (InternCircle)
# Author: Abhijeet Kumar Prajapati

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------------------------------------------
# STEP 1: Load the Dataset
# ---------------------------------------------------------
# Using the classic Iris dataset (150 flower samples, 4 features, 3 classes)
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print("--- Dataset Overview ---")
print(f"Total Samples: {X.shape[0]}, Total Features: {X.shape[1]}")
print(f"Target Classes: {list(iris.target_names)}\n")

# ---------------------------------------------------------
# STEP 2: Train / Test Split
# ---------------------------------------------------------
# Splitting 80% data for training and 20% data for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"Training Samples: {X_train.shape[0]}")
print(f"Testing Samples:  {X_test.shape[0]}\n")

# ---------------------------------------------------------
# STEP 3: Train the Model with Scikit-Learn
# ---------------------------------------------------------
# Initializing and training a Decision Tree Classifier
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)
print("Model training completed successfully!\n")

# ---------------------------------------------------------
# STEP 4: Make Predictions & Evaluate Metrics
# ---------------------------------------------------------
y_pred = model.predict(X_test)

# Calculate Accuracy and Confusion Matrix
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("--- Evaluation Results ---")
print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
print("Confusion Matrix:")
print(cm)
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ---------------------------------------------------------
# STEP 5: Save Confusion Matrix Visualization
# ---------------------------------------------------------
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.title("Decision Tree Classifier - Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("\nSaved 'confusion_matrix.png' in your project folder.")
plt.show()