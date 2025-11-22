from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    v1 = float(request.form['v1'])
    v2 = float(request.form['v2'])
    v3 = float(request.form['v3'])
    v4 = float(request.form['v4'])

    pred = model.predict([[v1, v2, v3, v4]])[0]

    weather_classes = {
        0: "☀️ Sunny",
        1: "🌧️ Rainy",
        2: "⛅ Cloudy",
        3: "🌩️ Storm",
        4: "❄️ Snow",
    }

    result = weather_classes.get(pred, "Unknown")

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
