# Phishing-URL-classification-PySpark-MLlib-vs-scikit-learn

10x2 nested cross-validation, runtime comparison and scalability tests on the
GramBeddings dataset (800,000 URLs), comparing PySpark MLlib and scikit-learn.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaciopey/Phishing-URL-classification-PySpark-MLlib-vs-scikit-learn/blob/main/phishing_pyspark_vs_sklearn_colab_.ipynb)

## Files
- `phishing_pyspark_vs_sklearn_colab_.ipynb`: Colab notebook, runs everything top to bottom
- `final_experiments.py`: prepare, nested CV, scalability, summary
- `extra_tests.py`: threshold selection, random vs host split, n-gram sizes, paired tests
- `results/`: result CSVs, JSON and figures

## Data
The dataset is not included (too large). Get the train and test files from the
GramBeddings repository, upload them to Colab, and run the notebook. The files
are comma separated with no header: label first (1 = phishing, 2 = legitimate),
then the URL.
