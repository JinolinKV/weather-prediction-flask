import numpy as np
import pandas as pd
import pickle
from flask import Flask, request, render_template
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Load dataset
df = pd.read_csv("C:/Users/jinol/OneDrive/c/Weather_Prediction/weatherHistory.csv")
df.dropna(inplace=True)

# Feature engineering
df['Rain'] = df['Precip Type'].apply(lambda x: 1 if 'rain' in str(x).lower() else 0)

# Select features
X = df[['Humidity', 'Temperature (C)', 'Wind Speed (km/h)', 'Pressure (millibars)']]
y = df['Rain']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Train model with balanced class weights
model = SVC(class_weight='balanced', kernel='rbf', random_state=42)
model.fit(X_scaled, y)

# Save model and scaler
pickle.dump(model, open("svm_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

# Initialize Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        humidity = request.form['humidity']
        temperature = request.form['temperature']
        wind_speed = request.form['wind_speed']
        pressure = request.form['pressure']

        # Validate inputs (check if they are numbers)
        try:
            humidity = float(humidity)
            temperature = float(temperature)
            wind_speed = float(wind_speed)
            pressure = float(pressure)
        except ValueError:
            return render_template('index.html', prediction_text="⚠️ Please enter valid numeric values.")

        # Load model and scaler
        model = pickle.load(open("svm_model.pkl", "rb"))
        scaler = pickle.load(open("scaler.pkl", "rb"))

        # Preprocess input
        input_data = np.array([[humidity, temperature, wind_speed, pressure]])
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)
        result = "🌧️ Rainy" if prediction[0] == 1 else "☀️ Not Rainy"

        return render_template('index.html', prediction_text=f"Prediction: {result}")

    except Exception as e:
        return render_template('index.html', prediction_text=f"❌ Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True) 