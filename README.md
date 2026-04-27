This README is designed to be the "face" of your project. It explains the technical approach, the results, and provides clear instructions for anyone else to use your work.

---

# Iris Species Classifier 🌸
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)](https://scikit-learn.org/)

A machine learning project that classifies Iris flowers into three species (**Setosa, Versicolor, and Virginica**) using physical measurements and engineered features.

## 📋 Table of Contents
* [Dataset](#dataset)
* [Project Workflow](#project-workflow)
* [Feature Engineering](#feature-engineering)
* [Model Performance](#model-performance)
* [Usage (Inference)](#usage-inference)
* [Files Included](#files-included)

---

## 📊 Dataset
The project uses the classic **Iris Dataset** containing 150 samples with 4 primary features:
1.  **Sepal Length** (cm)
2.  **Sepal Width** (cm)
3.  **Petal Length** (cm)
4.  **Petal Width** (cm)

## 🚀 Project Workflow
1.  **Exploratory Data Analysis (EDA):** Visualized feature distributions and identified that *Iris-Setosa* is linearly separable, while *Versicolor* and *Virginica* have slight overlap.
2.  **Feature Engineering:** Created 4 new features (Area and Ratios) to increase the model's predictive signal.
3.  **Model Training:** Compared Logistic Regression, k-NN, Decision Tree, and Random Forest.
4.  **Evaluation:** Analyzed models using Accuracy scores and Confusion Matrices.

## 🛠 Feature Engineering
To improve classification between overlapping species, we calculated:
* **Petal/Sepal Area:** `Length * Width`
* **Petal/Sepal Ratio:** `Length / Width`

These features highlight the geometric "shape" of the flower rather than just raw size.

## 📈 Model Performance
| Algorithm | Accuracy |
| :--- | :--- |
| **k-Nearest Neighbors (Best)** | **100%** |
| Random Forest | 96.6% |
| Logistic Regression | 96.6% |
| Decision Tree | 93.3% |
*(Note: Accuracies may vary slightly based on the random seed split).*

---

## 💻 Usage (Inference)
To predict a species using the trained model, follow the steps below.

### 1. Requirements
```bash
pip install pandas numpy scikit-learn joblib
```

### 2. Prediction Script
```python
import joblib
import pandas as pd

# Load artifacts
model = joblib.load('iris_knn_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')

# Define new input (Raw measurements)
data = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], 
                    columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])

# Step 1: Feature Engineering (Must match training logic)
data['petal_area'] = data['petal_length'] * data['petal_width']
data['sepal_area'] = data['sepal_length'] * data['sepal_width']
data['petal_ratio'] = data['petal_length'] / data['petal_width']
data['sepal_ratio'] = data['sepal_length'] / data['sepal_width']

# Step 2: Scaling
scaled_data = scaler.transform(data)

# Step 3: Prediction
prediction = model.predict(scaled_data)
species = le.inverse_transform(prediction)

print(f"The predicted species is: {species[0]}")
```

---

## 📂 Files Included
* `Iris_Classification.ipynb`: The complete notebook with EDA, visualizations, and training.
* `iris_knn_model.pkl`: The trained k-NN classifier.
* `scaler.pkl`: The StandardScaler object for data normalization.
* `label_encoder.pkl`: The encoder used to map integers back to species names.

---
**Author:** [Your Name]  
**Dataset Source:** [Kaggle - Iris Dataset](https://www.kaggle.com/datasets/bhanupratapbiswas/iris-classification-dataset)
