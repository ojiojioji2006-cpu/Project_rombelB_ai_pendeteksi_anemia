import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score
import joblib
import os

def load_and_prepare_data():
    # Load dataset
    df = pd.read_csv('data/dataset.csv')

    # Define features (updated to use capillary_refill_time instead of spo2)
    features = [
        'umur', 'jenis_kelamin', 'status_hamil', 'bmi',
        'mudah_lelah', 'pusing', 'sesak_napas', 'jantung_berdebar',
        'heart_rate', 'capillary_refill_time', 'suhu_tubuh', 'nilai_kamera_pucat'
    ]

    X = df[features]
    y = df['label']

    print(f"✅ Dataset loaded with shape: {df.shape}")
    print(f"✅ Features used: {list(X.columns)}")
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def train_model(X_train, y_train):
    # Initialize and train the model
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    return rf

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] # Probabilitas kelas positif

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    print("\n--- Model Evaluation Metrics ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC:       {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return acc, prec, rec, f1, auc

def save_model(model, filepath='models/model.pkl'):
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"\n✅ Model saved successfully at: {filepath}")

def main():
    print("🚀 Starting model training process...")
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model)
    print("\n✅ Training completed!")

if __name__ == "__main__":
    main()