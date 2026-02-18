import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Load the data
data = pd.read_csv("brca.csv")

# Display basic info
print("="*60)
print("BREAST CANCER WISCONSIN DIAGNOSTIC DATASET")
print("="*60)
print(f"\nDataset Shape: {data.shape}")
print(f"Number of Features: {data.shape[1] - 1}")
print(f"Number of Samples: {data.shape[0]}")
print("\nFirst few rows:")
print(data.head())
print("\nMissing values:", data.isnull().sum().sum())
print("\nTarget distribution:")
print(data['y'].value_counts())

# Colors for plots
colors = ['#2ecc71', '#e74c3c']

# Visualization 1: Target Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Count plot
ax1 = axes[0]
sns.countplot(x='y', data=data, ax=ax1, palette=colors)
ax1.set_title('Distribution of Cancer Types', fontsize=14, fontweight='bold')
ax1.set_xlabel('Cancer Type', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.set_xticklabels(['Benign (B)', 'Malignant (M)'])

for i, p in enumerate(ax1.patches):
    ax1.annotate(f'{int(p.get_height())}', 
                 (p.get_x() + p.get_width() / 2., p.get_height()),
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

# Pie chart
ax2 = axes[1]
sizes = data['y'].value_counts().values
labels = ['Benign', 'Malignant']
explode = (0.05, 0.05)
ax2.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
        shadow=True, startangle=90, textprops={'fontsize': 12})
ax2.set_title('Percentage Distribution of Cancer Types', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('visualization1_target_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ Visualization 1 saved: visualization1_target_distribution.png")

# Visualization 2: Feature Distribution by Cancer Type
feature_cols = [col for col in data.columns if col.startswith('x.')]

fig, axes = plt.subplots(2, 5, figsize=(20, 10))
axes = axes.flatten()

top_features = ['x.radius_mean', 'x.area_mean', 'x.perimeter_mean', 'x.concavity_mean',
                'x.concave_pts_mean', 'x.radius_worst', 'x.area_worst', 'x.perimeter_worst',
                'x.concavity_worst', 'x.texture_mean']

for idx, feature in enumerate(top_features):
    ax = axes[idx]
    sns.histplot(data=data, x=feature, hue='y', kde=True, ax=ax, palette=colors)
    ax.set_title(feature.replace('x.', '').replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_xlabel('')

plt.suptitle('Feature Distributions by Cancer Type', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('visualization2_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Visualization 2 saved: visualization2_feature_distributions.png")

# Visualization 3: Correlation Heatmap
fig, ax = plt.subplots(figsize=(16, 14))

corr_matrix = data[feature_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1)
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('visualization3_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Visualization 3 saved: visualization3_correlation_heatmap.png")

# Visualization 4: Box Plots for Key Features
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
axes = axes.flatten()

key_features = ['x.radius_mean', 'x.area_mean', 'x.perimeter_mean', 'x.smoothness_mean',
                'x.compactness_mean', 'x.concavity_mean', 'x.concave_pts_mean', 'x.symmetry_mean']

for idx, feature in enumerate(key_features):
    ax = axes[idx]
    sns.boxplot(x='y', y=feature, data=data, ax=ax, palette=colors)
    ax.set_title(feature.replace('x.', '').replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_xlabel('Cancer Type')

plt.suptitle('Box Plots of Key Features by Cancer Type', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('visualization4_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Visualization 4 saved: visualization4_boxplots.png")

# Data Preprocessing
if 'Unnamed: 0' in data.columns:
    data = data.drop('Unnamed: 0', axis=1)

X = data.drop('y', axis=1)
y = data['y']

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("\nLabel encoding: B=", le.transform(['B'])[0], ", M=", le.transform(['M'])[0])

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True)
}

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = {'accuracy': accuracy, 'model': model, 'predictions': y_pred}
    print(f"{name} Accuracy: {accuracy*100:.2f}%")

# Visualization 5: Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
model_names = list(results.keys())
accuracies = [results[name]['accuracy'] for name in model_names]
bars = ax1.bar(model_names, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'])
ax1.set_ylim(0.9, 1.0)
ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_xlabel('Model', fontsize=12)
ax1.set_ylabel('Accuracy', fontsize=12)

for bar, acc in zip(bars, accuracies):
    ax1.annotate(f'{acc*100:.2f}%', 
                 (bar.get_x() + bar.get_width() / 2., bar.get_height()),
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_predictions = results[best_model_name]['predictions']
cm = confusion_matrix(y_test, best_predictions)

ax2 = axes[1]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
ax2.set_title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
ax2.set_xlabel('Predicted', fontsize=12)
ax2.set_ylabel('Actual', fontsize=12)

plt.tight_layout()
plt.savefig('visualization5_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Visualization 5 saved: visualization5_model_comparison.png")

# Visualization 6: Feature Importance
rf_model = results['Random Forest']['model']
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

fig, ax = plt.subplots(figsize=(12, 10))
top_20 = feature_importance.head(20)
sns.barplot(x='importance', y='feature', data=top_20, ax=ax, palette='viridis')
ax.set_title('Top 20 Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)

plt.tight_layout()
plt.savefig('visualization6_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Visualization 6 saved: visualization6_feature_importance.png")

# Visualization 7: ROC Curves
fig, ax = plt.subplots(figsize=(10, 8))

colors_roc = ['#3498db', '#2ecc71', '#e74c3c']

for (name, result), color in zip(results.items(), colors_roc):
    model = result['model']
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves for All Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualization7_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Visualization 7 saved: visualization7_roc_curves.png")

# Visualization 8: Pairplot
top_4_features = ['x.radius_mean', 'x.area_mean', 'x.concavity_mean', 'x.texture_mean']
plot_data = data[top_4_features + ['y']].copy()
plot_data['y'] = plot_data['y'].map({'B': 'Benign', 'M': 'Malignant'})

g = sns.pairplot(plot_data, hue='y', palette={'Benign': '#2ecc71', 'Malignant': '#e74c3c'}, 
                 diag_kind='kde', plot_kws={'alpha': 0.6})
g.fig.suptitle('Pairplot of Top 4 Features by Cancer Type', y=1.02, fontsize=14, fontweight='bold')

plt.savefig('visualization8_pairplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Visualization 8 saved: visualization8_pairplot.png")

# Print summary
print("\n" + "="*60)
print("VISUALIZATION SUMMARY")
print("="*60)
visualizations = [
    ("visualization1_target_distribution.png", "Target Distribution (Bar & Pie charts)"),
    ("visualization2_feature_distributions.png", "Feature Distributions by Cancer Type"),
    ("visualization3_correlation_heatmap.png", "Feature Correlation Heatmap"),
    ("visualization4_boxplots.png", "Box Plots of Key Features"),
    ("visualization5_model_comparison.png", "Model Comparison & Confusion Matrix"),
    ("visualization6_feature_importance.png", "Feature Importance (Random Forest)"),
    ("visualization7_roc_curves.png", "ROC Curves for All Models"),
    ("visualization8_pairplot.png", "Pairplot of Top Features")
]

for filename, description in visualizations:
    print(f"✓ {filename}: {description}")

print("\n" + "="*60)
print(f"BEST MODEL: {best_model_name}")
print(f"Accuracy: {results[best_model_name]['accuracy']*100:.2f}%")
print("="*60)
print("\nPROJECT COMPLETED SUCCESSFULLY!")
