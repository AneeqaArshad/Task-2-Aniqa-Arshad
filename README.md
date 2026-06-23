# Iris Flower Classification using K-Nearest Neighbors (KNN)

## Overview

This project applies the K-Nearest Neighbors (KNN) classification algorithm to the Iris dataset. The objective is to classify iris flowers into three species based on their sepal and petal measurements.

The project follows a complete machine learning workflow including data exploration, preprocessing, feature scaling, model training, hyperparameter tuning, evaluation, and visualization.

---

## Project Objectives

- Understand the Iris dataset
- Perform Exploratory Data Analysis (EDA)
- Apply data preprocessing techniques
- Train a K-Nearest Neighbors (KNN) model
- Optimize model performance through hyperparameter tuning
- Evaluate classification performance using multiple metrics
- Visualize results using confusion matrices and performance plots

---

## Dataset Information

The Iris dataset contains 150 samples from three flower species:

- Setosa
- Versicolor
- Virginica

Features:

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

Target:

- Flower Species

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Jupyter Notebook

---

## Machine Learning Workflow

1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Data Visualization
4. Feature Selection
5. Train-Test Split
6. Feature Scaling
7. KNN Model Training
8. Hyperparameter Tuning
9. Model Evaluation
10. Result Visualization

---

## Results

| Metric | Value |
|----------|----------|
| Best K Value | 1 |
| Accuracy | 96.67% |
| F1 Score | 96.66% |

---

## Output Files

Generated automatically:

- outputs/classification_report.txt
- outputs/confusion_matrix.png

---

## Project Structure

```text
TASK-2/
│
├── iris_classification.ipynb
├── iris_classification.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── outputs/
│   ├── classification_report.txt
│   └── confusion_matrix.png
│
└── screenshots/
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python iris_classification.py
```

---

## Future Improvements

- Compare KNN with Logistic Regression
- Compare KNN with Random Forest
- Perform Cross Validation
- Deploy using Streamlit
- Create a Web Interface

---

## Author

Aniqa Arshad

Artificial Intelligence Intern

DecodeLabs