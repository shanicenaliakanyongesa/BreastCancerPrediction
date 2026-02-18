import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Load the data
data = pd.read_csv('brca.csv')

# Display basic info
print('Dataset Shape:', data.shape)
print('\nFirst few rows:')
print(data.head())
print('\nMissing values:')
print(data.isnull().sum().sum())
print('\nTarget distribution:')
print(data['y'].value_counts())

# Prepare features and target
# Drop the unnamed index column if present
if 'Unnamed: 0' in data.columns:
    data = data.drop('Unnamed: 0', axis=1)

# Separate features and target
X = data.drop('y', axis=1)
y = data['y']

# Encode target variable: B=0, M=1
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print('\nLabel encoding: B=', le.transform(['B'])[0], ', M=', le.transform(['M'])[0])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f'\nTraining set size: {X_train.shape[0]}')
print(f'Testing set size: {X_test.shape[0]}')

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train and evaluate multiple models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42)
}

results = {}
for name, model in models.items():
    print(f'\n{"="*50}')
    print(f'Training {name}...')
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    
    print(f'\n{name} Results:')
    print(f'Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)')
    print(f'\nConfusion Matrix:')
    print(confusion_matrix(y_test, y_pred))
    print(f'\nClassification Report:')
    print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# Find the best model
best_model_name = max(results, key=results.get)
best_accuracy = results[best_model_name]
print(f'\n{"="*50}')
print(f'BEST MODEL: {best_model_name}')
print(f'Best Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)')

# Train the best model on full training data for final predictions
if best_model_name == 'Logistic Regression':
    final_model = LogisticRegression(max_iter=1000, random_state=42)
elif best_model_name == 'Random Forest':
    final_model = RandomForestClassifier(n_estimators=100, random_state=42)
else:
    final_model = SVC(kernel='rbf', random_state=42)

final_model.fit(X_train_scaled, y_train)

# Example predictions
print(f'\n{"="*50}')
print('Example Predictions:')
sample_indices = [0, 100, 358, 500]
for idx in sample_indices:
    if idx < len(X):
        sample = X.iloc[idx:idx+1]
        sample_scaled = scaler.transform(sample)
        prediction = final_model.predict(sample_scaled)
        prediction_label = le.inverse_transform(prediction)[0]
        actual_label = y.iloc[idx]
        print(f'Sample {idx}: Predicted = {prediction_label}, Actual = {actual_label}')
