from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained ML model
model = joblib.load("air_quality_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        pm25 = float(request.form['pm25'])
        pm10 = float(request.form['pm10'])
        no2  = float(request.form['no2'])
        so2  = float(request.form['so2'])
        co   = float(request.form['co'])
        o3   = float(request.form['o3'])
        nh3  = float(request.form['nh3'])

        input_data = pd.DataFrame([[pm25, pm10, no2, so2, co, o3, nh3]],
                                  columns=['PM2.5','PM10','NO2','SO2','CO','O3','NH3'])

        prediction = model.predict(input_data)[0]

        return render_template('index.html',
                               prediction_text=f"Predicted AQI: {prediction:.2f}")

    except:
        return render_template('index.html',
                               prediction_text="Invalid input. Please enter valid values.")

if __name__ == '__main__':
    app.run(debug=True)
