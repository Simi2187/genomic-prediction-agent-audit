
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Load data (for scaling parameters)
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Load data
samples = pd.read_csv("samples.csv")
phenotypes = pd.read_csv("phenotypes.csv")
genotypes = np.load("genotypes.npy")

# Merge dataframes
data = pd.merge(samples, phenotypes, on="sample_id")

# Separate features and target
X = genotypes
y = data["height"].values

# Standardize height
y = (y - np.mean(y)) / np.std(y)

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)
    model = Ridge(alpha=10.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
