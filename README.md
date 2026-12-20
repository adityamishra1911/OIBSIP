# OIBSIP — Task 1: Iris Flower Classification

## Project overview
This project builds and evaluates machine-learning classifiers for the three Iris flower species: setosa, versicolor and virginica. It follows an end-to-end workflow: data inspection, exploratory analysis, statistical comparison, PCA, model selection, hyperparameter tuning, final evaluation, model interpretation and interactive prediction.

## Dataset
The notebook uses the built-in Iris dataset provided by Scikit-learn:
- 150 observations
- 4 numerical features: sepal length, sepal width, petal length and petal width (cm)
- 3 target classes: setosa, versicolor and virginica

Dataset documentation: https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html

## Methods
- EDA: class distribution, descriptive statistics, histograms, boxplots and pairplot
- Data quality: missing-value, duplicate and IQR outlier checks
- Statistical analysis: Pearson correlation, one-way ANOVA, Kruskal–Wallis and eta-squared effect size
- Dimensionality reduction: PCA
- Models: Logistic Regression, K-Nearest Neighbours, Random Forest, Support Vector Machine and Decision Tree
- Model selection: nested 5-fold cross-validation using macro-F1
- Hyperparameter tuning: GridSearchCV within training folds
- Final evaluation: one stratified holdout test evaluation after model selection
- Interpretation: permutation importance and misclassification review
- Prediction: reusable function and optional Colab slider interface

## Verified results from the executed notebook
- Logistic Regression and SVM tied for the highest nested-CV macro-F1: **0.9580 ± 0.0376**
- Logistic Regression was selected as the simpler, interpretable option; it did not score higher than SVM in nested CV.
- Selected Logistic Regression parameters: `C=1`, solver `lbfgs`
- Holdout accuracy: **93.33%**
- Holdout macro precision: **93.33%**
- Holdout macro recall: **93.33%**
- Holdout macro F1: **93.33%**
- Holdout macro one-vs-rest ROC-AUC: **0.9967**
- Misclassified holdout observations: **2**
- PCA variance explained by first two components: **95.81%**

## Run the notebook
1. Upload `OIBSIP_Task1_Iris_Classification_FINAL.ipynb` to Google Colab.
2. Run all cells from top to bottom in a fresh runtime.
3. Review the generated tables and visualizations.
4. Save the executed notebook with outputs.

## Methodological notes
- The holdout test set is kept separate during cross-validation and hyperparameter selection.
- Preprocessing is performed inside Scikit-learn pipelines to avoid leakage across folds.
- One exact duplicate row was detected and retained because identical measurement rows can represent legitimate observations.
- IQR outlier flags are treated as investigation prompts, not automatic deletion instructions.
- Logistic Regression and SVM tied in nested-CV macro-F1; Logistic Regression was chosen for simplicity, not superior measured performance.
- The dataset is small and educational, so results should not be generalized without validation on new data.

## Suggested repository structure
```text
OIBSIP/
└── DataScience-Task1-IrisFlowerClassification/
    ├── OIBSIP_Task1_Iris_Classification_FINAL.ipynb
    ├── README.md
    └── screenshots/
```

## References
- Scikit-learn Iris dataset: https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html
- Cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
- Scikit-learn pipelines: https://scikit-learn.org/stable/modules/compose.html
