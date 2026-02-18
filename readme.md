# Breast Cancer Wisconsin Diagnostic Dataset - Predictive Model

![Image](https://miro.medium.com/v2/resize%3Afit%3A1400/1%2AeAVxnsIBV8O2J0q3DijaiA.jpeg)

![Image](https://www.researchgate.net/profile/Anthony-Conley/publication/282862344/figure/fig1/AS%3A284909643677696%401444939160098/Histologic-illustration-of-benign-and-malignant-SFT-A-Benign-SFT-The-tumor-shows-a_Q320.jpg)

![Image](https://www.researchgate.net/profile/51827324/figure/fig6/AS%3A340620917919768%401458221763704/a-Bright-field-images-of-histology-specimens-from-breast-tissue-biopsies-of-a-normal.png)

![Image](https://www.researchgate.net/profile/266570776/figure/fig5/AS%3A272606565761088%401442005878556/Core-needle-biopsy-of-left-breast-tumor-Microscopic-findings-of-the-specimen-showed.png)

![Image](https://www.researchgate.net/profile/260129092/figure/fig16/AS%3A214330588045359%401428111802556/Representative-conventional-images-of-breast-biopsies-and-structure-derived-optical.png)

## Breast Cancer Wisconsin Diagnostic Dataset

The Breast Cancer Wisconsin Diagnostic Dataset is a widely used machine learning dataset derived from digitized images of fine needle aspirate (FNA) biopsies of breast masses. It enables classification of tumors as malignant or benign based on computed cell nucleus features. The dataset is commonly available via Kaggle and the UCI Machine Learning Repository.

### Key Facts

* **Records:** 569 instances
* **Features:** 30 numeric features + 1 target (diagnosis)
* **Classes:** Malignant (M), Benign (B)
* **Source:** University of Wisconsin–Madison
* **Original donor:** Dr. William H. Wolberg

### Data Composition and Structure

Each record represents measurements from a breast mass FNA image. The 30 features quantify properties of cell nuclei—such as radius, texture, perimeter, smoothness, compactness, and symmetry—summarized as mean, standard error, and worst (largest) values. The diagnosis label encodes tumor malignancy, forming a binary classification problem central to breast cancer diagnostics.

### Target Distribution

| Cancer Type | Count | Percentage |
|-------------|-------|------------|
| Benign (B)  | 357   | 62.7%      |
| Malignant (M)| 212   | 37.3%      |

## Predictive Model

This project implements a machine learning pipeline to predict breast cancer type (Benign or Malignant) using multiple classification algorithms.

### Features Used

The model uses 30 numeric features including:
- **Mean features:** radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, compactness_mean, concavity_mean, concave_pts_mean, symmetry_mean, fractal_dim_mean
- **Standard error features:** radius_se, texture_se, perimeter_se, area_se, smoothness_se, compactness_se, concavity_se, concave_pts_se, symmetry_se, fractal_dim_se
- **Worst features:** radius_worst, texture_worst, perimeter_worst, area_worst, smoothness_worst, compactness_worst, concavity_worst, concave_pts_worst, symmetry_worst, fractal_dim_worst

### Data Preprocessing

1. **Data Loading:** Loaded the breast cancer dataset with 569 samples and 30 features
2. **Missing Values:** No missing values found in the dataset
3. **Label Encoding:** Benign (B) = 0, Malignant (M) = 1
4. **Train/Test Split:** 80% training (455 samples), 20% testing (114 samples)
5. **Feature Scaling:** StandardScaler applied to normalize features

### Model Performance

| Model | Accuracy | AUC Score |
|-------|----------|-----------|
| Logistic Regression | 96.49% | 0.997 |
| **Random Forest** | **97.37%** | **0.997** |
| SVM | 97.37% | 0.997 |

### Best Model: Random Forest Classifier

- **Accuracy:** 97.37%
- **Precision (Benign):** 96%
- **Precision (Malignant):** 100%
- **Recall (Benign):** 100%
- **Recall (Malignant):** 93%
- **F1-Score (Benign):** 98%
- **F1-Score (Malignant):** 96%

### Confusion Matrix (Random Forest)

|  | Predicted Benign | Predicted Malignant |
|--|------------------|---------------------|
| **Actual Benign** | 72 | 0 |
| **Actual Malignant** | 3 | 39 |

## Visualizations

The following visualizations have been generated to provide insights into the data and model performance:

### 1. Target Distribution
![Target Distribution](visualization1_target_distribution.png)
Shows the distribution of Benign vs Malignant cases in the dataset.

### 2. Feature Distributions by Cancer Type
![Feature Distributions](visualization2_feature_distributions.png)
Histograms showing the distribution of key features for both cancer types.

### 3. Correlation Heatmap
![Correlation Heatmap](visualization3_correlation_heatmap.png)
Heatmap showing correlations between all features.

### 4. Box Plots of Key Features
![Box Plots](visualization4_boxplots.png)
Box plots comparing key features between Benign and Malignant tumors.

### 5. Model Comparison
![Model Comparison](visualization5_model_comparison.png)
Bar chart comparing model accuracies and confusion matrix for the best model.

### 6. Feature Importance
![Feature Importance](visualization6_feature_importance.png)
Top 20 most important features according to Random Forest classifier.

### 7. ROC Curves
![ROC Curves](visualization7_roc_curves.png)
ROC curves for all three models showing their classification performance.

### 8. Pairplot
![Pairplot](visualization8_pairplot.png)
Pairwise relationships between top 4 features colored by cancer type.

## Top Predictive Features

Based on Random Forest feature importance, the top 5 most predictive features are:
1. x.radius_worst
2. x.perimeter_worst
3. x.area_worst
4. x.concave_pts_worst
5. x.radius_mean

## Example Predictions

| Sample | Predicted | Actual | Status |
|--------|-----------|--------|--------|
| 0 | Benign | Benign | ✓ |
| 50 | Benign | Benign | ✓ |
| 100 | Benign | Benign | ✓ |
| 200 | Benign | Benign | ✓ |
| 358 | Malignant | Malignant | ✓ |
| 400 | Malignant | Malignant | ✓ |
| 500 | Malignant | Malignant | ✓ |
| 550 | Malignant | Malignant | ✓ |

## Applications and Importance

The dataset serves as a benchmark in medical machine learning research for evaluating algorithms like logistic regression, support vector machines, and neural networks. Its balance between interpretability and predictive complexity makes it a staple in academic courses and model validation exercises for binary classification.

### Use Cases

1. **Medical Diagnosis Support:** Assist healthcare professionals in diagnosing breast cancer
2. **Machine Learning Education:** Teaching classification algorithms
3. **Model Validation:** Benchmarking new ML algorithms
4. **Feature Analysis:** Understanding which cell characteristics indicate malignancy

## Limitations and Ethical Considerations

While informative for algorithmic comparison, the dataset lacks demographic, imaging, and longitudinal clinical data, limiting its representativeness for real-world diagnostic diversity. Researchers are encouraged to use it for educational or methodological purposes, not for clinical decision-making.

### Important Disclaimer

⚠️ **This model is for educational and research purposes only. It should NOT be used for actual medical diagnosis without proper clinical validation and regulatory approval.**

## Files in This Project

- `brca.csv` - The breast cancer dataset
- `brcp.ipynb` - Jupyter notebook with the complete analysis
- `train_model.py` - Python script for model training
- `generate_visualizations.py` - Script to generate all visualizations
- `readme.md` - This file
- `visualization*.png` - Generated visualization files

## Technologies Used

- Python 3
- Pandas & NumPy - Data manipulation
- Scikit-learn - Machine learning
- Matplotlib & Seaborn - Data visualization

## Getting Started

To run the model:

```
bash
# Train the model
python train_model.py

# Generate visualizations
python generate_visualizations.py
```

Or open `brcp.ipynb` in Jupyter for an interactive experience.

---

