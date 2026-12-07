# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required Python libraries.
2. Load the Salary dataset (Salary.csv).
3. Display the dataset information and check for missing values.
4. Select the input feature (Level) and target variable (Salary).
5. Split the dataset into training and testing sets.
6. Initialize the Decision Tree Regressor model.
7. Train the model using the training dataset.
8. Predict employee salaries using the testing dataset.
9. Evaluate the model using Mean Squared Error (MSE) and R2 Score.
10. Visualize the actual and predicted salary values.
11. Display the prediction results.

## Program:

### Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
### Developed by: PRIYESH S
### RegisterNumber:  212224040256
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn import metrics
import warnings
import os
warnings.filterwarnings("ignore")

# 1) Load dataset or generate sample data if missing
csv_path = "Salary.csv"
if not os.path.exists(csv_path):
    print(f"'{csv_path}' not found. Generating a mock salary dataset for demo purposes...")
    # Generate a simple synthetic dataset representing Position, Level, and Salary
    mock_data = pd.DataFrame({
        "Position": ["Business Analyst", "Junior Consultant", "Senior Consultant", "Manager", "Country Manager", "Region Manager", "Partner", "Senior Partner", "C-level", "CEO"],
        "Level": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "Salary": [45000, 50000, 60000, 80000, 110000, 150000, 200000, 300000, 500000, 1000000]
    })
    mock_data.to_csv(csv_path, index=False)

try:
    data = pd.read_csv(csv_path)
except FileNotFoundError:
    raise FileNotFoundError(f"File not found at: {csv_path}. Update the path.")

print("Dataset Loaded Successfully!\n")

# 2) Data exploration
print("Shape:", data.shape)
display(data.head())
print("\nInfo:")
display(data.info())
print("\nMissing Values:\n", data.isnull().sum())

# 3) Encode categorical column 'Position'
if "Position" in data.columns:
    le = LabelEncoder()
    data["Position"] = le.fit_transform(data["Position"])
    print("\nLabel Encoding Mapping (Position):")
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(mapping)

# 4) Select features and target
X = data[["Position", "Level"]]
y = data["Salary"]

print("\nFeature Sample:")
display(X.head())
print("\nTarget Sample:")
display(y.head())

# 5) Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)
print(f"\nTrain Size: {X_train.shape}, Test Size: {X_test.shape}")

# 6) Initialize and train Decision Tree Regressor
dt = DecisionTreeRegressor(random_state=10)
dt.fit(X_train, Y_train)
print("\nModel Training Completed!")

# 7) Predict on test data
y_pred = dt.predict(X_test)
print("\nPredicted Salaries:", y_pred)

# 8) Evaluate model using R² Score
r2 = metrics.r2_score(Y_test, y_pred)
print(f"\nR² Score: {r2:.4f}")

# 9) Visualize Decision Tree
plt.figure(figsize=(12,8))
plot_tree(dt, feature_names=["Position", "Level"], filled=True)
plt.title("Decision Tree Regressor for Salary Prediction")
plt.show()

# 10) Feature Importances
importances = pd.Series(dt.feature_importances_, index=["Position", "Level"])
print("\nFeature Importances:")
display(importances)
```

## Output:

<img width="870" height="596" alt="image" src="https://github.com/user-attachments/assets/d4212380-7a80-4910-8cbc-b825b9f13b62" />
<img width="1761" height="656" alt="image" src="https://github.com/user-attachments/assets/589b4ba0-579b-415d-b969-70fe7599cdff" />
<img width="1021" height="772" alt="image" src="https://github.com/user-attachments/assets/9ce5d59a-92d9-4a8e-a47a-ff510b3ffa12" />


## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.
