# Data Analysis and Model Building Toolkit

Reusable Python helpers for exploratory data analysis, statistical summaries, machine-learning workflows, and model evaluation.

The toolkit is designed around pandas `Series`/`DataFrame` objects and wraps common steps used when building and comparing models. It includes both supervised and unsupervised learning utilities, as well as graphical and numerical summary functions.

## What is included

### Data summaries and visualisation

- `NumericSummaryUtils`: frequencies, means, medians, IQR, variance, standard deviation, correlation, and descriptive summaries.
- `GraphicalSummaryUtils`: histograms, density overlays, boxplots, QQ plots, scatterplots, contingency tables, proportions, and line graphs.

### Data preparation

- `DataUtils`: categorical conversion and reproducible train/test splitting, with optional stratification.
- `KNearestNeighbourUtils` and `KMeansUtils`: standardisation helpers for numeric feature matrices.
- `DecisionTreeUtils`: one-hot encoding for training and test data while keeping matching columns.

### Models

- `LinearRegressionUtils`: statsmodels formula-based ordinary-least-squares models, predictions, residuals, and residual standard error.
- `LogisticRegressionUtils`: binary logistic regression using a statsmodels binomial GLM.
- `KNearestNeighbourUtils`: KNN classification, predicted probabilities, varying `k`, and cross-validation.
- `DecisionTreeUtils`: entropy-based classification trees, predictions, and cross-validation.
- `KMeansUtils`: K-means clustering, within-cluster sum of squares, cluster centres, and visualisations.
- `AssociationRulesUtils`: transaction encoding, frequent itemsets, and association-rule metrics.

### Classification evaluation

- `ClassiferEvalUtils`: confusion matrices, true/false positive and negative rates, precision, accuracy, and ROC/AUC plots.

> Note: the existing public class name is spelled `ClassiferEvalUtils` (with one `s` in “Classifier”). Keep that spelling when importing it.

## Installation

Install the dependencies in your Python environment:

```bash
pip install numpy pandas matplotlib scipy statsmodels scikit-learn seaborn mlxtend
```

Python 3.9 or newer is recommended.

## Usage

The module is currently used directly from the repository:

```python
import pandas as pd

from ml_toolkit.utils import DataUtils, KNearestNeighbourUtils

train_x, test_x, train_y, test_y = DataUtils.get_train_test_split(
    X, y, test_size=0.2, is_stratify=True
)

train_x, test_x = KNearestNeighbourUtils.scale_data(train_x, test_x)
model = KNearestNeighbourUtils.train_KNN_model(train_x, train_y, n_neighbour=5)
predictions = KNearestNeighbourUtils.get_prediction_using_knn_model(model, test_x)
```

For formula-based statsmodels models, pass a formula and a DataFrame:

```python
from ml_toolkit.utils import LinearRegressionUtils, LogisticRegressionUtils

linear_model = LinearRegressionUtils.get_fitted_model(
    data, "response ~ predictor_a + predictor_b"
)
logistic_model = LogisticRegressionUtils.get_logistic_regression_model(
    data, "target ~ predictor_a + predictor_b"
)
```

## Important conventions

- Most helpers expect pandas objects. Check each method's docstring for the exact input shape.
- Feature matrices should not include the response/label column when scaling or fitting classifiers.
- Scale numeric features before KNN or K-means. Convert categorical values to a suitable numeric representation first.
- For decision trees, convert categorical variables to strings before one-hot encoding when appropriate, and encode test data using the training columns.
- Several plotting functions call `matplotlib.pyplot.show()` and therefore display figures immediately.
- Cross-validation and model helpers use `random_state=1101` by default for reproducibility.
- Some methods mutate their input DataFrame in place, notably `DataUtils.convert_variables_to_categorical` and `LogisticRegressionUtils.convert_response_to_numeric`.

## Project layout

```text
ml_toolkit/
└── utils.py
README.md
```

This is a lightweight utility module rather than a packaged distribution. A `pyproject.toml` can be added later if installation as a standalone package is needed.
