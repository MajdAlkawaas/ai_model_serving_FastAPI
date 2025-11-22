from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_predict_missing_model():
    payload = {
        "age": 0,
        "sex": 0,
        "bmi": 0,
        "bp": 0,
        "s1": 0,
        "s2": 0,
        "s3": 0,
        "s4": 0,
        "s5": 0,
        "s6": 0,
    }
    r = client.post("/predict/unknown_model", json=payload)
    assert r.status_code == 404
