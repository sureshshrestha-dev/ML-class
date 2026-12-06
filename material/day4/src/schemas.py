from pydantic import BaseModel, Field
from typing import Literal


class PassengerInput(BaseModel):
    Pclass: Literal[1, 2, 3]
    Sex: Literal["male", "female"]
    Age: float | None = Field(default=None, ge=0, le=100)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Embarked: Literal["S", "C", "Q"] | None = None


class PredictionResponse(BaseModel):
    survived: int
    survival_probability: float
    message: str