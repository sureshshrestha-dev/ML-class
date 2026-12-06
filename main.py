from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

from material.day4.src.schemas import PassengerInput, PredictionResponse
from material.day4.src.model_service import titanic_model

from fastapi.responses import RedirectResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading Titanic model...")
    titanic_model.load_model()
    print("Model loaded successfully!")
    yield
    print("Application shutting down...")


app = FastAPI(
    title="Titanic Survival Prediction API",
    description="ML prediction API powered by XGBoost",
    version="1.0.0",
    lifespan=lifespan
)



@app.get("/")
async def home():
    return RedirectResponse(url="/docs")

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": titanic_model.model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(data: PassengerInput):
    try:
        result = titanic_model.predict(
            data.model_dump()
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )