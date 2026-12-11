import joblib
import pandas as pd

model = joblib.load("naive_bayes_pipeline.joblib")

sample = pd.DataFrame([{
    "age": 35,
    "bmi": 28.5,
    "children": 2,
    "gender": "female",
    "smoker": "no",
    "region": "southwest"
}])

prediction = model.predict(sample)

print("Predicted Charges Category:", prediction[0])