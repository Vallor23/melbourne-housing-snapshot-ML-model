from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import joblib

#Load the data
melbourne_file_path = Path("../data/melb_data.csv")
melbourne_data = pd.read_csv(melbourne_file_path)

#Drop rows with missing values
melbourne_data = melbourne_data.dropna(axis=0)

#Define target (y) and features (X)
y = melbourne_data.Price
melbourne_features = ['Rooms', 'Bathroom', 'Landsize','Lattitude', 'Longtitude']
X = melbourne_data[melbourne_features]

# Define model. Specify a number for random_state to ensure same results each run
melbourne_model = DecisionTreeRegressor(random_state=1)

#Fit the model
melbourne_model.fit(X, y)

print("Making predictions for the following 5 houses:")
print(X.head())
print("The predictions are")
print(melbourne_model.predict(X.head()))

# Save the model to a file
model_file = Path(__file__).resolve().parents[1] / "models/melbourne_model.joblib"
model_file.parent.mkdir(parents=True, exist_ok=True) # Create the directory if it doesn't exist
joblib.dump(melbourne_model, model_file)