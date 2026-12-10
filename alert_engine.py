import pandas as pd
import joblib

# Load the model and data
model = joblib.load("failure_model.pkl")
df = pd.read_csv("sensor_data.csv")

# The features our model needs
features = ["temperature", "vibration", "pressure", "current", "rpm"]

# We will test the alert system by intentionally feeding it a "sick" reading
# Let's take a row right before a failure happens (e.g., row 1490)
test_reading = df.iloc[1490:1491][features]

# Get the probability
prob = model.predict_proba(test_reading)[0][1]
threshold = 0.70

print(f"Testing reading at index 1490...")
print(f"Calculated Failure Probability: {prob:.1%}\n")

if prob > threshold:
    print("*" * 20)
    print("ALERT: EQUIPMENT FAILURE PREDICTED")
    print("Sending email to maintenance team...")
    print("*" * 20)
else:
    print("Equipment operating normally.No alert needed.")