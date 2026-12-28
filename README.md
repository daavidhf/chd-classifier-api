# CHD classifier API: 10-year coronary heart disease risk

A REST API that takes a patient's clinical and lifestyle data and returns their risk of developing coronary heart disease (CHD) in the next 10 years. Behind it there is a logistic regression trained on a cohort of 4,000+ patients. It runs with FastAPI and Docker.

It started as the final project of **Scientific Programming** (Master's in Health Data Science, URV), built by a team of 7. This repository is my fork of the team's and keeps the full commit history and authorship.

## My part (David Hidalgo Fàbregas)

I led the design and deployment of the API: endpoints, request and response schema, error handling, and how the model is loaded in FastAPI. I also coordinated the technical review of the data cleaning, feature engineering and model validation done by the team.

The task breakdown was mine too, and I designed the pipeline, the repository layout and the branching workflow, so that several people could work on different stages without blocking each other.

More about me on [my GitHub profile](https://github.com/daavidhf).

## Run it

```bash
docker build -t chd-classifier-api .
docker run -p 8000:8000 chd-classifier-api
```

or, with Python 3.11:

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The API listens on `http://localhost:8000`, and FastAPI generates interactive documentation at `/docs`.

## Ask for a prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sex": "M", "age": 50, "education": 2.0,
    "currentSmoker": "Yes", "cigsPerDay": 20.0, "BPMeds": 0.0,
    "prevalentStroke": 0, "prevalentHyp": 0, "diabetes": 0,
    "totChol": 250.0, "sysBP": 130.0, "diaBP": 80.0,
    "BMI": 28.0, "heartRate": 75.0, "glucose": 85.0
  }'
```

```json
{
  "prediction": 1,
  "risk_probability": "18.20%",
  "diagnosis": "High Risk of Coronary Heart Disease"
}
```

`education` and `diaBP` are part of the input but the model does not use them. It uses sex, age, smoking status and intensity, blood pressure medication, prior stroke, hypertension, diabetes, total cholesterol, systolic blood pressure, BMI, heart rate and glucose.

## How good is the model?

| | Patients | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| Logistic Regression, cross-validation | 3,374 | 0.723 | 0.668 | 0.263 |
| Random Forest, cross-validation | 3,374 | 0.708 | 0.684 | 0.247 |
| **Logistic Regression, test set** | 844 | **0.737** | **0.701** | **0.271** |

We compared logistic regression and Random Forest with 5-fold stratified cross-validation on the training set (stratified 80/20 split) and kept the one with the higher ROC-AUC. On 844 patients set aside for testing, it detects **70% of the CHD cases**.

Only 15% of patients develop CHD, so a patient is flagged as high risk when the predicted risk is above that average. The price is false alarms: about 7 in 10 flagged patients do not develop CHD, so the model could only support a first screening. Missing values were imputed before splitting the data, and there is no external validation. Please do not use it for clinical decisions.

To train the model again (which updates `models/metrics.json`) and run the tests:

```bash
python -m src.model_validation
python -m pytest api
```

## Changes from the team version

`docs/report.pdf` describes the original project. This fork corrects two problems:

- The original model was trained on 677 profiles that grouped patients by risk factors and outcome. Now it is trained and tested on individual patients.
- The original model expected values scaled from 0 to 1, but the API sent them in their original units, so age, blood pressure or glucose hardly changed the prediction. The scaler is now saved with the model, and the tests check it.

## Repository structure

| Folder | Contents |
|---|---|
| `api/` | FastAPI service (`main.py`) and its tests |
| `models/` | Model used by the API (`best_model.joblib`) and its metrics (`metrics.json`) |
| `src/` | Functions shared by the notebooks and the API |
| `notebooks/` | Data exploration, feature selection by correlation, and the team's first models |
| `data/` | Data at each stage: raw, cleaned, processed and aggregated |
| `docs/` | Project report and a video of the API |

Tools: Python, pandas, scikit-learn, FastAPI, Docker, and Render for the deployment.
