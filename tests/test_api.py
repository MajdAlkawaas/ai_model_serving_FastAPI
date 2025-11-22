from fastapi.testclient import TestClient
import pytest

from app.main import app
import app.utils.model as model_module
from fastapi import HTTPException


class DummyModel:
	def __init__(self, value: float = 123.456):
		self._value = value

	def predict(self, X):
		return [self._value]


class BrokenModel:
	def predict(self, X):
		raise RuntimeError("model failure")


client = TestClient(app)


def valid_payload():
	return {
		"age": 0.05,
		"sex": 0.05,
		"bmi": 0.06,
		"bp": 0.02,
		"s1": -0.04,
		"s2": -0.04,
		"s3": -0.02,
		"s4": -0.01,
		"s5": 0.01,
		"s6": 0.02,
	}


def test_predict_success(monkeypatch):
	# ensure the endpoint's dependency uses our stub model via dependency_overrides
	app.dependency_overrides[model_module.load_model] = lambda model_name: DummyModel(42.42)

	try:
		r = client.post("/predict/random_forest", json=valid_payload())
		assert r.status_code == 200
		body = r.json()
		assert "predicted_progression_score" in body
		assert isinstance(body["predicted_progression_score"], (int, float))
		assert "model_type" in body and isinstance(body["model_type"], str)
	finally:
		app.dependency_overrides.clear()


def test_predict_model_failure(monkeypatch):
	# model.predict raises -> expect 500; use dependency override so FastAPI uses our BrokenModel
	app.dependency_overrides[model_module.load_model] = lambda model_name: BrokenModel()
	try:
		r = client.post("/predict/random_forest", json=valid_payload())
		assert r.status_code == 500
	finally:
		app.dependency_overrides.clear()


def test_predict_invalid_payload():
	# missing a required field -> pydantic validation should return 422
	payload = {
		"age": 0.05,
		"sex": 0.05,
		# bmi missing
		"bp": 0.02,
		"s1": -0.04,
		"s2": -0.04,
		"s3": -0.02,
		"s4": -0.01,
		"s5": 0.01,
		"s6": 0.02,
	}
	r = client.post("/predict/random_forest", json=payload)
	assert r.status_code == 422

