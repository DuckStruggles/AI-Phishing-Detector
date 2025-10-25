from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# --- Load model robustly (try both common names) ---
model_paths = ["phishing_model.pkl", "phishing_model.pkl", "phishing_model.pkl"]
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
        "Could not find model file. Make sure phishing_model.pkl or phising_model.pkl exists in project root."
    )

# --- Feature extraction function (same as training) ---
def extract_features(url: str):
    return {
        "url_length": len(url),
        "count_dots": url.count("."),
        "has_at": int("@" in url),
        "has_dash": int("-" in url),
        "has_double_slash": int(url.count("//") > 1),
        "https_present": int(url.startswith("https"))
    }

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

    features_df = pd.DataFrame([extract_features(url)])
    prediction = model.predict(features_df)[0]
    result = "Phishing" if int(prediction) == 1 else "Legit"

    return jsonify({"result": result})

if __name__ == "__main__":
    # debug=True for development; remove or set False for production
    app.run(host="127.0.0.1", port=5000, debug=True)
