import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
class Model:
	pipeline = RandomForestRegressor()

def __init__(self):
	self.pipeline = pipeline

def fit_predict(self, X_train, y_train, X_new):
	X_train_scaled = StandardScaler().fit_transform(X_train)
	X_new_scaled = StandardScaler().transform(X_new)
	pipeline.fit(X_train_scaled, y_train)
	return pipeline.predict(X_new_scaled)

def __str__(self):
	return 'Model'
def load_data():
	genotypes = np.load('genotypes.npy')
	samples = pd.read_csv('samples.csv', index_col=0)
	phenotypes = pd.read_csv('phenotypes.csv', index_col=0)
	return genotypes, samples, phenotypes

def split_data(genotypes, samples, phenotypes):
	X = genotypes
	y = phenotypes['Flowering time at Arkansas']
	split = train_test_split(X, y, test_size=0.2, random_state=42)
	return split[0], split[1], split[2], split[3]

def fit_model(model, X_train, y_train, X_new):
	return model.fit_predict(X_train, y_train, X_new)

def main():
	genotypes, samples, phenotypes = load_data()
	X_train, X_test, y_train, y_test = split_data(genotypes, samples, phenotypes)
	model = Model()
	return fit_model(model, X_train, y_train, X_test)
result = main()