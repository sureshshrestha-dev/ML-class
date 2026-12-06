from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "titanic_xgb_v1.pkl"

model = joblib.load(MODEL_PATH)


def predict_passenger(data: dict):

    passenger = pd.DataFrame([data])

    prediction = model.predict(passenger)[0]

    probability = model.predict_proba(passenger)[0][1]

    return {
        "survived": int(prediction),
        "survival_probability": round(float(probability), 4)
    }


if __name__ == "__main__":

    passenger = {
        "Pclass": 1,
        "Sex": "female",
        "Age": 25,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 80,
        "Embarked": "S"
    }

    result = predict_passenger(passenger)

    print(result)