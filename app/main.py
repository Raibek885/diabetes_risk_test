import torch
import torch.nn as nn
import joblib
import uvicorn
import pandas as pd
from fastapi import FastAPI
from valid import PatientData, PredictionOut
import sys
import os
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

class DiabetesMLP(nn.Module):
    def __init__(self):
        super(DiabetesMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(19, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            nn.Linear(32, 3),
        )
    
    def forward(self,x):
        return self.network(x)
    
app = FastAPI(title='Diabetes Risk prediction')

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

preprocessor_path = '../models/preprocessor.joblib'
label_encoder_path = '../models/label_encoder.joblib'
weights_path = '../models/diabetes_model_weights.pth'
html_path = os.path.join(ROOT_DIR, 'diabetes-risk-app.html')

try:
    preprocessor = joblib.load(preprocessor_path)
    label_encoder = joblib.load(label_encoder_path)

    model = DiabetesMLP()
    model.load_state_dict(torch.load(weights_path, weights_only=True))
    model.eval()

except FileNotFoundError as e:
    print(f"CRITICAL ERROR: Missing file required for inference. {e}")
    sys.exit(1)
except Exception as e:
    print(f"CRITICAL ERROR: Failed to load components. Details: {e}")
    sys.exit(1)

@app.get("/", response_class=HTMLResponse)
async def read_index():
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>Файл HTML не найден! Проверьте путь.</h1>"

@app.post('/predict',response_model=PredictionOut)
async def predict_diabetes_risk(data: PatientData):
    input_df = pd.DataFrame([data.model_dump()])

    X_encoded = preprocessor.transform(input_df)

    X_tensor = torch.tensor(X_encoded, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(X_tensor)
        predicted_class_idx = outputs.argmax(dim=1).item()
    
    predicted_label = label_encoder.inverse_transform([predicted_class_idx])[0]

    return {
        "diabetes_risk_category": predicted_label
    }

if __name__ == "__main__":
    uvicorn.run('main:app', host='0.0.0.0', port=8000)