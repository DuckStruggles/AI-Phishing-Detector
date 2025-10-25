import pandas as pd
from pathlib import Path
import re
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# ========================
# Load Dataset
# ========================
csv_path = Path("./balanced_urls.csv/balanced_urls.csv")

if not csv_path.exists():
    print(f"ERROR: {csv_path} not found in current folder: {Path.cwd()}")
else:
    df = pd.read_csv(csv_path)
    print("File loaded successfully.")
    print("Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

# Keep only 'url' and 'label'
df = df[['url', 'label']]

# Drop duplicates and missing values
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# Convert label to numeric
df['label'] = df['label'].apply(lambda x: 1 if x == 'malicious' else 0)

print("After cleaning:")
print(df.head())
print("Shape:", df.shape)
print("Value counts:\n", df['label'].value_counts())

# ========================
# Feature Extraction
# ========================
def extract_features(url):
    return {
        'url_length': len(url),
        'count_dots': url.count('.'),
        'has_at': int('@' in url),
        'has_dash': int('-' in url),
        'has_double_slash': int('//' in url[8:]),  # skip https://
        'https_present': int(url.startswith('https')),
        'is_ip_address': int(bool(re.match(r"\d+\.\d+\.\d+\.\d+", url))),
        'count_suspicious_chars': sum(url.count(c) for c in ['!', '$', '%', '&', '*', '?'])
    }

# Apply feature extraction
features = df['url'].apply(extract_features)
X = pd.DataFrame(features.tolist())

# ========================
# Ensure correct feature order
# ========================
feature_order = [
    'url_length', 'count_dots', 'has_at',
    'has_dash', 'has_double_slash', 'https_present',
    'is_ip_address', 'count_suspicious_chars'
]
X = X[feature_order]

# Labels
y = df['label']

# ========================
# Exportable objects for Flask
# ========================
model = None
features_columns = feature_order
extract = extract_features

# ========================
# Training and Evaluation
# ========================
if __name__ == "__main__":
    # Quick look
    print("Feature DataFrame shape:", X.shape)
    print(X.head())

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    print("Logistic Regression Accuracy:", lr_acc)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    print("Random Forest Accuracy:", rf_acc)

    # Pick the better model
    best_model = rf if rf_acc > lr_acc else lr
    model = best_model
    print("Selected Model:", type(best_model).__name__)

    # Save the selected model
    joblib.dump(best_model, "phishing_model.pkl")
    print("✅ Model saved as phishing_model.pkl")

    # Evaluate metrics
    y_pred = best_model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()