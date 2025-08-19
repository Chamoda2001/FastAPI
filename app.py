from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from typing import Dict, Literal
from datetime import datetime

# Initialize FastAPI app
app = FastAPI(
    title="Iris Classification API",
    description="API for classifying iris flowers with confidence scores",
    version="1.0.0"
)

# Load your model
try:
    model = joblib.load("model.pkl")
except Exception as e:
    raise RuntimeError(f"Model loading failed: {str(e)}")

# Input model with validation
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=4, le=8, example=5.1,
                              description="Sepal length in cm (4-8cm)")
    sepal_width: float = Field(..., gt=2, le=5, example=3.5,
                             description="Sepal width in cm (2-5cm)")
    petal_length: float = Field(..., gt=1, le=7, example=1.4,
                              description="Petal length in cm (1-7cm)")
    petal_width: float = Field(..., gt=0.1, le=2.5, example=0.2,
                             description="Petal width in cm (0.1-2.5cm)")

    class Config:
        json_schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }

# Prediction output model
class PredictionOutput(BaseModel):
    species: Literal["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    confidence: float
    probabilities: Dict[str, float]
    timestamp: str

@app.get("/", tags=["Health Check"])
def health_check():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: IrisFeatures):
    try:
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]])
        
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        return {
            "species": prediction,
            "confidence": float(max(probabilities)),
            "probabilities": {
                "Iris-setosa": float(probabilities[0]),
                "Iris-versicolor": float(probabilities[1]),
                "Iris-virginica": float(probabilities[2])
            },
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)