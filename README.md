# Project 04: First Machine Learning Classifier

**Intern:** Abhijeet Kumar Prajapati  
**Program:** Virtual Internship – Data Science & AI (InternCircle)  

## Objective
Build and evaluate a supervised machine learning classification pipeline using Python and Scikit-Learn.

## Workflow & Implementation
1. **Dataset:** Iris Dataset (`sklearn.datasets.load_iris`) with 150 samples and 4 morphological features across 3 flower species.
2. **Train/Test Split:** 80% training set (120 samples) and 20% testing set (30 samples) using `train_test_split`.
3. **Model:** `DecisionTreeClassifier` (`max_depth=3`) trained using Scikit-Learn.
4. **Evaluation Metrics:**
   - **Accuracy Score:** 100.00% on test data
   - **Confusion Matrix & Classification Report:** Verified zero misclassifications on the test split and exported visualization (`confusion_matrix.png`).

## How to Run
```bash
pip install scikit-learn pandas matplotlib seaborn
python classifier.py