import pandas as pd
import joblib
import requests

WEBHOOK_URL = "https://webhook.site/4d5ba45a-624b-4179-bd70-eeef53414ae5"

model = joblib.load("failure_model.pkl")
df = pd.read_csv("sensor_data.csv")
features = ["temperature", "vibration", "pressure", "current", "rpm"]

# Test a failing reading
test_reading = df.iloc[1490:1491][features]
prob = model.predict_proba(test_reading)[0][1]

if prob > 0.70:
    print("Sending alert to webhook...")
    payload = {
        "machine_id": "Machine_01",
        "failure_probability": round(prob, 2),
        "message": "WARNING: Failure predicted within 24 hours!",
        "sensor_readings": test_reading.to_dict(orient="records")[0]
    }
    
    # Send the data to the website
    response = requests.post(WEBHOOK_URL, json=payload)
    
    if response.status_code == 200:
        print("Alert sent successfully! Check your Webhook.site tab.")
    else:
        print("Failed to send alert.")