import numpy as np
from tensorflow.keras.models import load_model
import joblib

model = load_model("iris_model.h5")
scaler = joblib.load("scaler.pkl")

class IrisModel:
    classes = ["setosa", "versicolor", "virginica"]

    @staticmethod
    def predict(values: list):
        arr = np.array(values).reshape(1, -1)
        arr = scaler.transform(arr)
        preds = model.predict(arr)[0]
        cls = np.argmax(preds)
        return IrisModel.classes[cls]
