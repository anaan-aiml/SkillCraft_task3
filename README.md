# Bank Marketing Decision Tree Classifier

## Project Overview

This project builds a complete machine learning workflow using the Bank Marketing dataset from the UCI Machine Learning Repository. The goal is to predict whether a customer will subscribe to a term deposit based on demographic, financial, and marketing campaign features.

The project is designed as a beginner-friendly, GitHub-ready portfolio project. It includes data cleaning, exploratory data analysis, professional visualizations, model training, hyperparameter tuning, cross-validation, feature importance analysis, saved model artifacts, and prediction examples.

## Dataset Information

The dataset comes from direct marketing campaigns of a Portuguese banking institution. The campaigns were based on phone calls, and the classification objective is to predict whether a customer subscribed to a term deposit.

- Source: UCI Machine Learning Repository, Bank Marketing Dataset
- File used: `data/bank.csv`
- Rows: 4,521
- Features: 16 input variables
- Target variable: `y`
- Target meaning:
  - `yes`: customer subscribed to a term deposit
  - `no`: customer did not subscribe

Important note: the dataset also includes `duration`, the last contact duration in seconds. This feature is very predictive but may not be available before a real marketing call is completed. It is kept in this project for dataset learning and benchmark modeling.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Structure

```text
Bank-Marketing-Decision-Tree/
|
├── data/
│   ├── bank.csv
│   └── bank_cleaned.csv
|
├── charts/
│   ├── age_distribution.png
│   ├── age_subscription_boxplot.png
│   ├── balance_distribution.png
│   ├── balance_subscription_boxplot.png
│   ├── contact_subscription.png
│   ├── correlation_heatmap.png
│   ├── decision_tree.png
│   ├── education_subscription.png
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── job_subscription.png
│   ├── job_subscription_rate.png
│   ├── marital_subscription.png
│   ├── numeric_pairplot.png
│   ├── poutcome_subscription.png
│   └── target_distribution.png
|
├── models/
│   ├── criterion_comparison.csv
│   ├── decision_tree_model.pkl
│   ├── feature_importance.csv
│   ├── model_metrics.pkl
│   └── prediction_examples.csv
|
├── bank_marketing_analysis.py
├── requirements.txt
└── README.md
```

## Data Cleaning Process

The script performs the following cleaning steps:

- Loads the semicolon-delimited CSV file correctly.
- Checks dataset shape, first rows, last rows, and column data types.
- Standardizes column names and categorical text values.
- Checks missing values before and after cleaning.
- Replaces blank values with missing values.
- Imputes numeric columns using the median.
- Imputes categorical columns using the mode.
- Removes duplicate rows if present.
- Checks `unknown` values in categorical columns.
- Validates that the target column contains only `yes` and `no`.
- Converts the target variable into binary format for modeling.
- One-hot encodes categorical variables through a Scikit-learn pipeline.

## Exploratory Data Analysis

The EDA investigates how customer and campaign attributes relate to subscription.

### Age and Subscription

The age distribution and age boxplot show how subscription behavior varies across customer age groups. Older and younger customers may respond differently to term deposit offers, while middle-aged customers form much of the campaign population.

### Job and Subscription

Job type is analyzed using count plots and subscription-rate bar charts. This helps identify customer occupations with stronger or weaker interest in term deposits.

### Marital Status and Subscription

The marital-status chart compares subscription counts across married, single, and divorced customers. This gives a simple demographic view of customer response.

### Education and Subscription

Education is compared against the subscription target to understand whether customers with primary, secondary, tertiary, or unknown education levels respond differently.

### Balance and Subscription

Balance is explored using histograms and boxplots. This helps determine whether customers with higher average yearly balances are more likely to subscribe.

### Contact Type and Subscription

The contact chart compares cellular, telephone, and unknown contact methods. Contact channel can influence campaign effectiveness.

### Previous Campaign Outcome and Subscription

The previous campaign outcome is especially useful because customers with previous successful outcomes may be more likely to subscribe again.

## Visualizations Created

The project saves professional PNG charts in the `charts/` folder, including:

- Count plots
- Bar charts
- Histograms
- Boxplots
- Correlation heatmap
- Numeric pairplot
- Confusion matrix
- Feature importance chart
- Decision tree visualization

## Model Building Steps

The model workflow uses a Scikit-learn pipeline:

1. Split the dataset into training and testing sets using stratified sampling.
2. One-hot encode categorical variables.
3. Pass numeric variables through unchanged.
4. Train Decision Tree classifiers.
5. Compare `gini` and `entropy` criteria with cross-validation.
6. Tune hyperparameters using `GridSearchCV`.
7. Select the best model using F1-score.
8. Save the final trained model with Joblib.

The tuned hyperparameters include:

- `criterion`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`

## Model Evaluation Metrics

The model is evaluated using:

- Accuracy score
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report
- Cross-validation F1-score

Accuracy measures total correct predictions. Precision measures how many predicted subscribers were truly subscribers. Recall measures how many actual subscribers the model found. F1-score balances precision and recall, which is useful because the target classes are imbalanced.

## Feature Importance Insights

The script exports feature importance values to `models/feature_importance.csv` and saves a top-feature chart as `charts/feature_importance.png`.

Commonly influential features in this dataset include:

- `duration`: length of the last contact
- `poutcome_success`: previous campaign success
- `balance`: customer account balance
- `age`: customer age
- `campaign`: number of campaign contacts
- `pdays`: days since previous contact
- `contact`: communication type

Feature importance helps explain which variables most influenced the Decision Tree's subscription predictions.

## Key Insights

- The dataset is highly imbalanced, with many more `no` responses than `yes` responses.
- Previous successful campaign outcomes are often associated with higher subscription likelihood.
- Contact duration is highly predictive, but it should be interpreted carefully because it may not be known before a call.
- Customer balance, age, job type, education, and campaign history provide useful segmentation signals.
- Limiting tree depth and tuning leaf sizes helps reduce overfitting.

## Conclusion

The Decision Tree Classifier provides an interpretable machine learning model for predicting term deposit subscription. The project demonstrates a full data science workflow: cleaning, EDA, visualization, model training, model tuning, evaluation, interpretation, and model export.

This makes the project suitable for a machine learning portfolio, GitHub upload, and resume discussion because it combines business context, clean code, explainable modeling, and reproducible outputs.

## Future Improvements

- Train on the full `bank-full.csv` dataset for stronger generalization.
- Compare Decision Tree performance with Random Forest, Gradient Boosting, XGBoost, and Logistic Regression.
- Evaluate models with ROC-AUC and Precision-Recall AUC.
- Use class imbalance techniques such as SMOTE or threshold tuning.
- Build a small Streamlit app for interactive predictions.
- Train a second model without `duration` for a more realistic pre-call prediction scenario.

## How to Run the Project

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the analysis:

```bash
python bank_marketing_analysis.py
```

4. Review generated outputs:

- Charts: `charts/`
- Saved model: `models/decision_tree_model.pkl`
- Feature importance: `models/feature_importance.csv`
- Prediction examples: `models/prediction_examples.csv`

## Prediction Examples

The script saves example predictions from the test set to:

```text
models/prediction_examples.csv
```

Each row includes customer features, the actual subscription result, the predicted subscription result, and the predicted probability of subscription.

## Citation

Moro, S., Laureano, R., and Cortez, P. (2011). Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology. Proceedings of the European Simulation and Modelling Conference.
