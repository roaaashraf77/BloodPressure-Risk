from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np

with open('hypertension_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PatientData(BaseModel):
    Age: int
    Salt_Intake: float
    Stress_Score: int
    Sleep_Duration: float
    BMI: float
    Medication: int
    Family_History: int
    Exercise_Level: int
    Smoking_Status: int

@app.post("/predict")
def predict(data: PatientData):
    input_data = np.array([[
        data.Age, data.Salt_Intake, data.Stress_Score, 
        data.Sleep_Duration, data.BMI, data.Medication, 
        data.Family_History, data.Exercise_Level, data.Smoking_Status
    ]])
    
    input_scaled = scaler.transform(input_data)
    
    prob = model.predict_proba(input_scaled)[0][1]
    
    prediction = "Hypertension" if prob >= 0.4 else "Healthy"
    
    return {
        "risk_percentage": f"{prob * 100:.2f}%",
        "result": prediction
    }