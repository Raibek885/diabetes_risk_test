from pydantic import BaseModel
from typing import Literal

class PatientData(BaseModel):
    age: int
    gender: Literal["Male", "Female"]
    bmi: float
    blood_pressure: int
    fasting_glucose_level: int
    insulin_level: float
    HbA1c_level: float
    cholesterol_level: int
    triglycerides_level: int
    physical_activity_level: Literal["Low", "Moderate", "High"]
    daily_calorie_intake: int
    sugar_intake_grams_per_day: float
    sleep_hours: float
    stress_level: int
    family_history_diabetes: Literal["Yes", "No"]

class PredictionOut(BaseModel):
    diabetes_risk_category: Literal['Prediabetes', 'Low Risk', 'High Risk']