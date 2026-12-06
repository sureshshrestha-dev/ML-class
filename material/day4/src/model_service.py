import joblib
import pandas as pd

from pathlib import Path


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "titanic_xgb_v1.pkl"
)


class TitanicModel:

    def __init__(self):

        self.model = None

    def load_model(self):

        self.model = joblib.load(MODEL_PATH)

    def predict(self, passenger_data: dict):

        if self.model is None:
            raise RuntimeError("Model is not loaded")

        passenger_df = pd.DataFrame([passenger_data])

        prediction = self.model.predict(passenger_df)[0]

        probability = self.model.predict_proba(passenger_df)[0][1]

        return {
            "survived": int(prediction),
            "survival_probability": round(float(probability), 4),
            "message": (
                "Passenger likely survived"
                if prediction == 1
                else "Passenger likely did not survive"
            )
        }


titanic_model = TitanicModel()