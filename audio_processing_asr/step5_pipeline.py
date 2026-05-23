import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(SCRIPT_DIR, "config.json")

def load_config():
    with open(CONFIG_FILE, 'r') as f:
        return json.load(f)

def get_model(config):
    model_name = config.get("model", "rf").lower()
    
    if model_name == "rf":
        params = config.get("rf_params", {})
        print(f"Initializing Random Forest with params: {params}")
        return RandomForestClassifier(**params)
    elif model_name == "svm":
        params = config.get("svm_params", {})
        print(f"Initializing SVM with params: {params}")
        return SVC(**params)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def main():
    print("Starting ML Pipeline...")
    config = load_config()
    
    csv_path = os.path.join(SCRIPT_DIR, config['data_path'])
    if not os.path.exists(csv_path):
        print(f"Error: Dataset {csv_path} not found.")
        return
        
    print("Loading and preparing data...")
    df = pd.read_csv(csv_path)
    
    target_col = config['target_column']
    drop_cols = config['drop_columns']
    
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    classes = le.classes_
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, 
        test_size=config['test_size'], 
        random_state=config['random_state'],
        stratify=y_encoded
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = get_model(config)
    
    print("\nTraining model...")
    model.fit(X_train_scaled, y_train)
    
    print("\nEvaluating model...")
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    
    print(f"\nFinal Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=classes))
    print("Pipeline execution finished successfully.")

if __name__ == "__main__":
    main()
