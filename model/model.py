import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load the dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['diagnosis'] = data.target # 0: Malignant, 1: Benign

# 2. Preprocessing
# a. Handling missing values (Wisconsin dataset typically has none, but good practice)
df = df.dropna()

# b. Feature Selection
# Selecting 6 key features for educational simplicity and model efficiency
selected_features = [
    'mean radius', 'mean texture', 'mean perimeter', 
    'mean area', 'mean smoothness', 'mean concavity'
]
X = df[selected_features]
y = df['diagnosis']

# c. Encoding Target Variable (Already 0/1, but shown for instructional compliance)
le = LabelEncoder()
y = le.fit_transform(y) 

# d. Feature Scaling (Mandatory for SVM)
scaler = StandardScaler()

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit scaler on training data only to avoid data leakage
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Implement SVM Algorithm
model = SVC(kernel='linear', C=1.0, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Evaluate the Model
y_pred = model.predict(X_test_scaled)

print("--- Classification Metrics ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

# 6. Save Model and Scaler
# We save them as a dictionary to ensure the scaler is always paired with the model
model_artifacts = {
    'model': model,
    'scaler': scaler,
    'features': selected_features
}
joblib.dump(model_artifacts, 'breast_cancer_model.pkl')
print("\nModel saved to 'breast_cancer_model.pkl'")