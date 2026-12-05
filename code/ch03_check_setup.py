# Chapter 3: check that your environment is ready
# Book: "Machine Learning" by Laman Rahimova

# %% versions
import sys
import pycaret, sklearn, pandas

print("Python:      ", sys.version.split()[0])
print("PyCaret:     ", pycaret.__version__)
print("scikit-learn:", sklearn.__version__)
print("pandas:      ", pandas.__version__)

# %% modules
from pycaret.regression import setup        # the import that needs 'six'
from pycaret.classification import setup
from pycaret.clustering import setup
from pycaret.anomaly import setup
from pycaret.time_series import setup
print("All PyCaret modules used in this book were imported.")
