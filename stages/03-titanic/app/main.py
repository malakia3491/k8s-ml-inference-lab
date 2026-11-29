from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI()

model_data = None

@app.on_event("startup")
def load_model():
    global model_data
    model_path = "model.pkl"
    if os.path.exists(model_path):
        model_data = joblib.load(model_path)
        print("Модель успешно загружена при старте!")
    else:
        print("ОШИБКА: model.pkl не найден!")
        
class PassengerData(BaseModel):
    Pclass: int
    Sex: str
    Age: float
    SibSp: int
    Parch: int
    Fare: float

@app.get("/health")
def health_check():
    if model_data is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    return {"status": "ok", "model_version": "v3.0"}

@app.post("/predict")
def predict(passenger: PassengerData):
    if model_data is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    input_df = pd.DataFrame([passenger.model_dump()])
    
    input_df = pd.get_dummies(input_df, columns=['Sex'])
    
    expected_cols = model_data['columns']
    for col in expected_cols:
        if col not in input_df.columns:
            input_df[col] = 0
            
    input_df = input_df[expected_cols]
    
    model = model_data['model']
    prob = model.predict_proba(input_df)[0][1]
    survived = bool(prob > 0.5)
    
    return {
        "model_version": "v3.0",
        "variant": "titanic",
        "survival_probability": round(float(prob), 4),
        "survived": survived
    }