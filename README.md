# Calories Burnt Prediction

A machine learning project that predicts the number of calories burned during exercise from personal and workout data. It covers data cleaning, exploratory analysis, model comparison, and an interactive Gradio web app.

## Dataset

[Calories Burnt Prediction](https://www.kaggle.com/datasets/ruchikakumbhar/calories-burnt-prediction) from Kaggle, downloaded automatically with `kagglehub`. It has **15,000 records** and 9 columns.

| Column | Description |
|---|---|
| `User_ID` | Identifier (not used for training) |
| `Gender` | Male / Female |
| `Age` | Years |
| `Height` | cm |
| `Weight` | kg |
| `Duration` | Exercise duration in minutes |
| `Heart_Rate` | Beats per minute |
| `Body_Temp` | °C |
| `Calories` | **Target**: calories burned |

## Workflow

1. **Data cleaning:** checked for missing values and duplicates (none found) and standardized gender labels.
2. **Outlier review:** used IQR and boxplots, then plausibility checks. No impossible values were found, so all records were kept.
3. **EDA:** univariate, bivariate, and correlation analysis.
4. **Preprocessing:** encoded `Gender` and split the data 80/20 (`random_state=42`). Scaling is fitted on training data only, for Linear Regression.
5. **Modeling:** Linear Regression, Decision Tree, Random Forest (with `GridSearchCV`), and Gradient Boosting.
6. **Deployment demo:** a Gradio interface for new predictions.

## Key Insights

The features most strongly correlated with `Calories`:

| Feature | Correlation |
|---|---|
| `Duration` | 0.955 |
| `Heart_Rate` | 0.898 |
| `Body_Temp` | 0.825 |

![Correlation heatmap](images/correlation_heatmap.png)

## Results (test set)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| **Random Forest (tuned)** | **0.9982** | **1.72** | **2.68** |
| Gradient Boosting | 0.9968 | 2.61 | 3.61 |
| Decision Tree | 0.9929 | 3.44 | 5.34 |
| Linear Regression | 0.9673 | 8.44 | 11.49 |

The best parameters found by `GridSearchCV` (`n_estimators=100`, `max_depth=None`, `min_samples_split=2`) match the initial Random Forest, so tuning did not change its scores.

![Actual vs. predicted calories](images/actual_vs_predicted.png)

### Overfitting Check

| Model | Train R² | Test R² | Train MAE | Test MAE |
|---|---|---|---|---|
| Decision Tree | 1.0000 | 0.9929 | 0.00 | 3.44 |
| Random Forest | 0.9997 | 0.9982 | 0.67 | 1.72 |

The unrestricted Decision Tree fits the training data perfectly. Random Forest has a smaller train/test gap in R² and a lower test error.

### Feature Importance (Random Forest)

![Random Forest feature importance](images/feature_importance.png)

## Limitations

- The training data covers ages 20–79 and workouts of 1–30 minutes. Predictions outside these ranges are unreliable, even though the app accepts wider inputs.
- The results come from a single train/test split on one dataset.
- This is an educational project, not a medical or fitness measurement tool.

## Tech Stack

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Gradio
