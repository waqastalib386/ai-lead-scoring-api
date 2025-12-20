
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

class LeadInput(BaseModel):
    age: int
    income: int
    lead_source: str
    time_spent: int
    pages_visited: int

@app.post("/predict")
def predict(data: LeadInput):
    try:
        lead_source = encoder.transform([data.lead_source])[0]
    except:
        raise HTTPException(status_code=400, detail="Invalid lead_source")

    features = np.array([[ 
        data.age,
        data.income,
        lead_source,
        data.time_spent,
        data.pages_visited
    ]])

    proba = model.predict_proba(features)[0][1]
    score = int(proba * 100)

    if score >= 70:
        label = "Hot Lead"
    elif score >= 40:
        label = "Warm Lead"
    else:
        label = "Cold Lead"

    return {
        "lead_type": label,
        "score": score
    }
@app.get("/")
def root():
    return {"status": "AI Lead Scoring API is running"}
