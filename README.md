# Heart Disease Analysis

End-to-end ML project for predicting heart disease using the **UCI Cleveland Heart Disease** dataset.
Covers real-world data ingestion, DuckDB storage, exploratory analysis, multi-model training
with cross-validation, and a Flask web app for deployment.

![Heart Disease Project Demo](data/project_run/HeartDisease.gif)

## Dataset

The [UCI Heart Disease dataset](https://archive.ics.uci.edu/ml/datasets/Heart+Disease) contains
303 patient records from the Cleveland Clinic with 13 clinical features and a binary target
(presence/absence of heart disease).

## Project Structure

```
heart-disease-analysis/
├── config.py                # path configuration
├── run_pipeline.py          # run full pipeline in one go
├── requirements.txt
├── data/
│   ├── raw/                 # raw CSV downloaded from UCI
│   ├── processed/           # train/test splits
│   ├── heart.duckdb         # DuckDB database
│   └── project_run/         # training logs
├── src/
│   ├── ingest.py            # data download + DuckDB load
│   ├── preprocess.py        # cleaning + feature encoding
│   ├── train.py             # model training + evaluation
│   └── predict.py           # prediction utility
├── notebooks/
│   └── 01_eda.ipynb         # exploratory data analysis
├── models/
│   └── heart_model.pkl      # saved best model
└── app/
    ├── app.py               # Flask web app
    └── templates/
        └── index.html
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the Pipeline

Run everything at once:

```bash
python run_pipeline.py
```

Or step by step:

```bash
python -m src.ingest        # download data and load into DuckDB
python -m src.preprocess    # preprocess and split data
python -m src.train         # train models and save the best one
```

## Model Performance

The pipeline trains four models and selects the best by AUC-ROC:

- **Logistic Regression** (L2 regularization)
- **Random Forest** (depth-limited to prevent overfitting)
- **Gradient Boosting** (learning rate + depth constraints)
- **K-Nearest Neighbors** (distance-weighted)

Each model is evaluated with:

- 5-fold cross-validation on training set
- Train vs test metrics comparison (overfitting detection)
- AUC-ROC, accuracy, F1-score, and full classification report

Training logs are saved to `data/project_run/model_training_log.json`.

### Model Comparison

The following image shows the detailed metrics (accuracy, precision, recall, F1, AUC-ROC) for the multi-model comparison:

![Model Training Results](data/project_run/HeartDisease-Training-Results.png)

## Explore

```bash
jupyter notebook notebooks/01_eda.ipynb
```

## Web App

```bash
python app/app.py
```

Open http://localhost:5000 in your browser.

### API

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 55, "sex": "1", "cp": "3", "trestbps": 140,
    "chol": 260, "fbs": "1", "restecg": "0", "thalach": 130,
    "exang": "1", "oldpeak": 2.5, "slope": "1",
    "ca": "1.0", "thal": "7.0"
  }'
```
