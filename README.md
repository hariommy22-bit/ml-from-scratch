# ml-from-scratch

![CI](https://github.com/hariommy22-bit/ml-from-scratch/actions/workflows/ci.yml/badge.svg)

Classic machine learning algorithms in pure Python. Zero dependencies. Every
line is short enough to read and learn from.

## Algorithms

| Algorithm | File | Notes |
| --- | --- | --- |
| Linear regression | `ml/linear_regression.py` | Normal equations solved by Gaussian elimination; optional L2 penalty |
| Logistic regression | `ml/logistic_regression.py` | Gradient descent, feature standardisation, L2 penalty |
| K-nearest neighbours | `ml/knn.py` | Classifier and regressor, Euclidean distance |
| K-means | `ml/kmeans.py` | k-means++ seeding, several restarts, keeps the lowest inertia |
| Decision tree | `ml/tree.py` | Gini impurity, numeric splits, `max_depth` control |
| Metrics and helpers | `ml/metrics.py` | Accuracy, confusion matrix, precision/recall/F1, MSE, R2, train/test split, standard scaler |

## Quickstart

Requires Python 3.10 or newer. Nothing to install.

```bash
python examples/demo.py
python -m unittest discover -s tests -v
```

The demo trains three classifiers on synthetic blobs, fits a regression line,
and clusters three groups of points.

## Use it

```python
from ml import KNNClassifier
from ml.metrics import accuracy_score, train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, seed=0)
model = KNNClassifier(k=3).fit(X_train, y_train)
print(accuracy_score(y_test, model.predict(X_test)))
```

## Project layout

```
ml/
  linear_regression.py
  logistic_regression.py
  knn.py
  kmeans.py
  tree.py
  metrics.py
examples/demo.py
tests/test_ml.py
```

## License

MIT
