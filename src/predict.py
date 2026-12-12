from pathlib import Path

import pandas as pd
import joblib

model_file = Path("../models/melbourne_model.joblib")
features = ['Rooms', 'Bathroom', 'Landsize','Lattitude', 'Longtitude']
new_houses = pd.DataFrame(
    [[5,2, 398, -37.81, 144.96]],
    columns=features
)

# Load the model from the file
model = joblib.load(model_file)
prices = model.predict(new_houses)

for price in prices:
    print(f"Predicted price: ${price:,.0f}")