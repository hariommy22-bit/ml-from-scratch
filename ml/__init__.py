"""Classic machine learning algorithms in pure Python, zero dependencies."""

from .kmeans import KMeans
from .knn import KNNClassifier, KNNRegressor
from .linear_regression import LinearRegression
from .logistic_regression import LogisticRegression
from .tree import DecisionTreeClassifier

__all__ = [
    "DecisionTreeClassifier",
    "KMeans",
    "KNNClassifier",
    "KNNRegressor",
    "LinearRegression",
    "LogisticRegression",
]
__version__ = "1.0.0"
