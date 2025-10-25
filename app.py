from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
from pathlib import Path
from ml_model import model, features_columns, extract  # import updated ML objects

app = Flask(__name__)

# --- Load model robustly (try common paths) ---
model_paths = ["phishing_model.pkl"]
loaded = False
for p in model_paths:
    pth = Path(p)
    if pth.exists():
        model = joblib.load(str(pth))
        loaded = True
        print(f"Loaded model from: {p}")
        break

if not loaded:
    raise FileNotFoundError(
        "Could not find model file. Make sure phishing_model.pkl exists in project root."
    )

@app.route("/")
def index():
    # Optional: serve an index.html if you add templates/index.html later
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    url = data.get("url", "")
    if not url:
        return jsonify({"error": "No URL provided"}), 400

    # --- Use the updated extract_features function from ml_model.py ---
    features_dict = extract(url)
    features_df = pd.DataFrame([features_dict])[features_columns]  # enforce correct feature order

    # --- Prediction ---
    prediction = model.predict(features_df)[0]
    result = "Phishing" if int(prediction) == 1 else "Safe"

    return jsonify({"result": result})

if __name__ == "__main__":
    # debug=True for development; set False for production
    app.run(host="127.0.0.1", port=5000, debug=True)
