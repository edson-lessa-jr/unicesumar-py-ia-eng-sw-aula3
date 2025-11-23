from fastapi import FastAPI
from pydantic import BaseModel
import math

app = FastAPI(title="API de Modelo Fake para Demonstração")

class PredictRequest(BaseModel):
    amount: float

class PredictResponse(BaseModel):
    fraud_score: float
    decision: str

def fake_model(amount: float) -> float:
    """Modelo fake só para exemplo, simulando um score de fraude."""
    # Normaliza o valor e aplica uma função logística simples
    x = max(0.0, min(amount / 1000.0, 5.0))
    score = 1 / (1 + math.exp(- (x - 2.0)))
    return float(score)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    score = fake_model(req.amount)
    decision = "revisar_manual" if score > 0.7 else "aprovar"
    return PredictResponse(fraud_score=score, decision=decision)

# Para rodar localmente:
# uvicorn 02_api_fastapi_modelo_fake:app --reload --port 8000
