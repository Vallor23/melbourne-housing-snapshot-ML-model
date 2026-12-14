# Melbourne Housing Price Model

This project trains a decision tree regressor to predict Melbourne property prices from selected property features in `data/melb_data.csv`.

## Project files

- `data/melb_data.csv` - Melbourne housing data, including the target `Price` and property attributes.
- `src/train.py` - reads and cleans the data, trains the model, prints predictions for the first five cleaned rows, and saves the model.
- `src/predict.py` - loads the saved model and predicts a price for one hard-coded sample property.
- `notebooks/exploratory.ipynb` - notebook exploring the dataset and selected model features.
- `models/melbourne_model.joblib` - saved model artifact produced by training.
- `requirements.txt` - currently empty; it does not install the packages used by the scripts.

## Setup

From the repository root, install the packages imported by the scripts:

```powershell
python -m pip install pandas scikit-learn joblib
```

## Train and predict

The training data path and prediction model path are relative to the current working directory. Run both scripts from `src`:

```powershell
Set-Location .\src
python train.py
python predict.py
```

Run `train.py` first. It drops every row with a missing value, trains a `DecisionTreeRegressor` with `random_state=1`, and writes `models/melbourne_model.joblib` in the repository root. It prints predictions for the first five cleaned records; it does not report evaluation metrics.

`predict.py` loads that artifact and predicts one sample with `Rooms=5`, `Bathroom=2`, `Landsize=398`, `Lattitude=-37.81`, and `Longtitude=144.96`. To try another property, edit the values in `src/predict.py` while keeping the feature names and order consistent with training.

The model's target is `Price`. Its five input features are `Rooms`, `Bathroom`, `Landsize`, `Lattitude`, and `Longtitude`.
