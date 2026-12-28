import sys
import os
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

# --- CONFIGURACIÓN DE RUTAS ---
# Subimos un nivel para encontrar la raíz del proyecto
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

from api.main import app
from src.cleaning import clean_data

# --- FIXTURE MÁGICA (La Solución al 503) ---
# Esta función actúa como "llave de contacto"
@pytest.fixture(scope="module")
def client():
    # El bloque 'with' fuerza a que se ejecute el lifespan (carga el modelo)
    with TestClient(app) as c:
        yield c
    # Al salir del bloque, se apaga correctamente

# --- TEST 1: Caso Sano ---
def test_predict_low_risk(client): # <--- Pasamos 'client' como argumento
    healthy_patient = {
        "sex": "M",
        "age": 20,
        "education": 2.0,
        "currentSmoker": "No",
        "cigsPerDay": 0.0,
        "BPMeds": 0.0,
        "prevalentStroke": 0,
        "prevalentHyp": 0,
        "diabetes": 0,
        "totChol": 100.0,
        "sysBP": 120.0,
        "diaBP": 60.0,
        "BMI": 19.0,
        "heartRate": 85.0,
        "glucose": 75.0
    }
    
    response = client.post("/predict", json=healthy_patient)
    assert response.status_code == 200
    assert response.json()["prediction"] == 0

# --- TEST 2: Caso Riesgo Alto ---
def test_predict_high_risk(client):
    sick_patient = {
        "sex": "M",
        "age": 68,
        "education": 1.0,
        "currentSmoker": "Yes",
        "cigsPerDay": 40.0,
        "BPMeds": 1.0,
        "prevalentStroke": 0,
        "prevalentHyp": 1,
        "diabetes": 1,
        "totChol": 290.0,
        "sysBP": 185.0,
        "diaBP": 105.0,
        "BMI": 35.0,
        "heartRate": 95.0,
        "glucose": 200.0
    }

    response = client.post("/predict", json=sick_patient)
    assert response.status_code == 200
    assert response.json()["prediction"] == 1

# --- TEST 3: Error 422 ---
def test_invalid_input(client):
    bad_data = {"sex": "Robot"} 
    response = client.post("/predict", json=bad_data)
    assert response.status_code == 422


# --- TEST 4: The clinical values must change the risk ---
BASE_PATIENT = {
    "sex": "M", "age": 50, "education": 2.0, "currentSmoker": "Yes", "cigsPerDay": 20.0,
    "BPMeds": 0.0, "prevalentStroke": 0, "prevalentHyp": 0, "diabetes": 0, "totChol": 250.0,
    "sysBP": 130.0, "diaBP": 80.0, "BMI": 28.0, "heartRate": 75.0, "glucose": 85.0
}


def risk(client, **changes):
    response = client.post("/predict", json={**BASE_PATIENT, **changes})
    assert response.status_code == 200
    return float(response.json()["risk_probability"].rstrip("%"))


@pytest.mark.parametrize("feature, low, high", [
    ("age", 35, 69),
    ("sysBP", 110.0, 190.0),
    ("glucose", 70.0, 250.0),
    ("cigsPerDay", 5.0, 40.0),
])
def test_risk_increases_with_risk_factor(client, feature, low, high):
    assert risk(client, **{feature: high}) > risk(client, **{feature: low}) + 1


# --- TEST 5: The API must give the same result as the saved model on real rows ---
def test_api_matches_model_on_dataset_rows(client):
    raw = pd.read_csv(os.path.join(root_dir, "data", "01_raw", "coronary_disease.csv")).dropna().head(25)
    artifact = joblib.load(os.path.join(root_dir, "models", "best_model.joblib"))
    clean = clean_data(raw)
    expected = artifact["model"].predict_proba(clean[artifact["features"]])[:, 1]
    for (_, row), probability in zip(raw.iterrows(), expected):
        patient = {k: getattr(v, "item", lambda v=v: v)() for k, v in row.drop("TenYearCHD").items()}
        body = client.post("/predict", json=patient).json()
        assert body["risk_probability"] == f"{probability * 100:.2f}%"
        assert body["prediction"] == int(probability >= artifact["threshold"])
