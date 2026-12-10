Predictive Maintenance Dashboard

Project Overview
This project is an end-to-end predictive maintenance solution designed to reduce unplanned equipment downtime. It simulates real-time industrial sensor data, uses a machine learning model to predict failures within a 24-hour window, and triggers alerts when the risk exceeds a safe threshold.

How it Works

Data Generation: The file 01_generate_data.ipynb simulates 5,000 rows of sensor data (temperature, vibration, pressure, current, rpm). It includes simulated equipment degradation leading up to a failure.

Machine Learning: The file 02_train_model.ipynb trains a Random Forest Classifier. Because failures are rare, class_weight="balanced" is used to prevent the model from ignoring the minority class.

Dashboard: The file app.py uses Streamlit to display live sensor readings and calculate the failure probability of the latest reading.

Alerting: The file webhook_alert.py monitors the probability and triggers a webhook alert if the risk exceeds 70%.

Deployment: A Dockerfile is used to containerize the dashboard and model, ensuring it runs identically on any machine.

Prerequisites
Python 3.10+
Docker Desktop

Runbook for Local Setup
Open your terminal and navigate to the project folder.
Install the required dependencies by running: pip install -r requirements.txt
Run the Jupyter notebooks to generate the data and train the model.
Start the dashboard locally by running: streamlit run app.py

Testing the Alert System
To simulate a machine failure and trigger the webhook, update the WEBHOOK_URL inside webhook_alert.py with your unique URL from webhook.site. Then run the script using: python webhook_alert.py

Deploying with Docker
To package and run the application using Docker, use the following commands.
Build the Docker image: docker build -t predictive-dashboard .
Run the container: docker run -p 8501:8501 predictive-dashboard
Once running, access the dashboard in your browser at http://localhost:8501

Design Decisions
Alert Fatigue: In a real-world scenario, a single spike in failure probability should not wake up a technician. A cooldown timer was implemented in the alerting logic to prevent spamming.
Class Imbalance: Failure data is inherently rare. By using a Random Forest with balanced class weights, the model achieves high recall on the failure class, prioritizing catching failures over avoiding false alarms.
Containerization: Docker ensures that the exact versions of scikit-learn and pandas used for training are also used for inference, preventing environment bugs.

