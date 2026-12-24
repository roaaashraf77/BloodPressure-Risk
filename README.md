# BloodPressure-Risk

A FastAPI service that estimates hypertension risk from nine health and lifestyle inputs. It scales the inputs with a saved scikit-learn scaler and runs a RandomForest classifier, returning a risk percentage and a label.

This is a portfolio project. It returns a statistical estimate from a trained model, not medical advice.

## What it does

`POST /predict` takes nine fields and returns:

- `risk_percentage`: the model's probability for the hypertension class, as a percentage string
- `result`: `"Hypertension"` or `"Healthy"`

The decision uses a 0.4 probability threshold: a probability of 0.4 or higher is labelled `Hypertension`.

## Input fields

| Field | Type | Meaning |
| --- | --- | --- |
| `Age` | int | Age in years |
| `Salt_Intake` | float | Salt intake, in the unit the training data used |
| `Stress_Score` | int | Stress score, integer-coded |
| `Sleep_Duration` | float | Sleep duration, in the unit the training data used |
| `BMI` | float | Body mass index, supplied by the caller (this service does not compute it) |
| `Medication` | int | Medication use, integer-coded |
| `Family_History` | int | Family history of hypertension, integer-coded |
| `Exercise_Level` | int | Exercise level, integer-coded |
| `Smoking_Status` | int | Smoking status, integer-coded |

Field names are case-sensitive and are used exactly as written above.

The units of `Salt_Intake` and `Sleep_Duration`, and the coding of `Medication`, `Family_History`, `Exercise_Level` and `Smoking_Status`, come from the data the model was trained on. That data is not part of this repository, so those details are not documented here. Send the same values the training data used.

## Scaling and model

The nine values are sent to `scaler.transform` in the order above, which matches the feature order the scaler was fitted on:

```
Age, Salt_Intake, Stress_Score, Sleep_Duration, BMI, Medication, Family_History, Exercise_Level, Smoking_Status
```

- `hypertension_model.pkl`: a scikit-learn `RandomForestClassifier`, loaded with `pickle`. The probability comes from `predict_proba(...)[0][1]`.
- `scaler.pkl`: a scikit-learn `StandardScaler` fitted on the same nine features.

Both files are opened by relative path, so start the app from the repository root.

## CORS

The app allows every origin, method and header (`allow_origins=["*"]`, `allow_methods=["*"]`, `allow_headers=["*"]`). That makes it callable from any page without extra setup, which suits a local demo. Restrict the origins before putting it anywhere real.

## API

### `POST /predict`

Request body:

```json
{
  "Age": 45,
  "Salt_Intake": 8.5,
  "Stress_Score": 6,
  "Sleep_Duration": 6.5,
  "BMI": 27.4,
  "Medication": 0,
  "Family_History": 1,
  "Exercise_Level": 2,
  "Smoking_Status": 0
}
```

Response for that body, produced by this code with the bundled model files:

```json
{
  "risk_percentage": "13.00%",
  "result": "Healthy"
}
```

`risk_percentage` is a string with a `%` sign, not a number. Parse it as text, or strip the `%` and convert.

### The threshold

`main.py` compares the probability against `0.4`, below the usual `0.5`, so the service labels more cases as hypertension. Editing that number moves the balance between flagging too many and missing cases.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

`main.py` has no `if __name__ == "__main__"` block, so start it with `uvicorn` rather than `python main.py`. Then open http://127.0.0.1:8000/docs for the interactive docs.

The bundled pickles loaded without errors with scikit-learn 1.7 when this was published.

## Training

`Hypertension-Training.ipynb` loads `small data set for hypertension.csv`, inspects the data, label-encodes object columns, and plots numeric columns. It caps outliers in `BMI`, `Sleep_Duration`, and `Salt_Intake` using IQR bounds, splits the data into training and test sets, fits a `StandardScaler` on the training rows only and transforms both sets with it, and trains a `RandomForestClassifier` on the scaled training rows. The scaler is fitted after the split, so it never sees the test rows. The notebook reports a confusion matrix, train and test accuracy, a classification report with recall and F1, 5-fold cross-validation scores, and feature importance. It also applies a 0.4 probability threshold, demonstrates a single-patient prediction, and saves the model and scaler as pickle files.

The dataset CSV is not included in this repository; the notebook expects `/content/small data set for hypertension.csv`.

**The saved outputs and the pickled files come from an earlier version.** The notebook's stored outputs, and the `hypertension_model.pkl` and `scaler.pkl` currently in this repository, were produced before that fix, when the scaler was fitted on the full dataset including the test rows. Those reported scores are therefore optimistic. Re-run the notebook to regenerate the outputs and both pickle files with the corrected order.
