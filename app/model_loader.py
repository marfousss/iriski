import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.mean_ = np.array([5.84333333, 3.054, 3.75866667, 1.19866667])
scaler.scale_ = np.array([0.82806613, 0.43214658, 1.76529823, 0.76223767])

model = load_model("../model/iris_model.h5")

target_names = ["setosa", "versicolor", "virginica"]

def predict_iris(features: list):
    X = np.array(features).reshape(1, -1)
    X = scaler.transform(X)
    pred = model.predict(X)
    return target_names[np.argmax(pred)]
