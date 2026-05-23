import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(SCRIPT_DIR, "features.csv")

def plot_2d_classes(X, y_labels, title, filename):
    # Reduce dimensions to 2 using PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_labels, palette="tab10", alpha=0.7)
    plt.title(title)
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, filename))
    plt.close()
    print(f"Saved 2D visualization to {filename}")

def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, filename))
    plt.close()
    print(f"Saved confusion matrix to {filename}")

def main():
    if not os.path.exists(CSV_FILE):
        print(f"Error: {CSV_FILE} not found. Please run Step 2 first.")
        return

    print("Loading data...")
    df = pd.read_csv(CSV_FILE)
    
    # We will classify EMOTIONS. 
    # Drop columns that are not features (actor, gender, intensity, sentence, file_path)
    # The target is 'emotion'
    feature_cols = [c for c in df.columns if c not in ['actor', 'gender', 'emotion', 'intensity', 'sentence', 'file_path']]
    
    X = df[feature_cols].values
    y = df['emotion'].values
    
    # Encode string labels (C, D, J, N, P, S, T) to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    classes = le.classes_
    
    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    # Scale features (very important for SVM and PCA)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X) # For PCA visualization
    
    # 1. 2D Visualization of the whole dataset
    plot_2d_classes(X_all_scaled, y, "PCA 2D Projection of Emotions", "pca_emotions_2d.png")
    
    print("\n" + "="*40)
    print("Training Random Forest Classifier...")
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    print(f"Hyperparameters: {rf_clf.get_params()}")
    rf_clf.fit(X_train_scaled, y_train)
    rf_preds = rf_clf.predict(X_test_scaled)
    
    print(f"Random Forest Accuracy: {accuracy_score(y_test, rf_preds):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, rf_preds, target_names=classes))
    plot_confusion_matrix(y_test, rf_preds, classes, "Random Forest Confusion Matrix", "cm_random_forest.png")

    print("\n" + "="*40)
    print("Training Support Vector Machine (SVM)...")
    svm_clf = SVC(kernel='rbf', C=1.0, random_state=42)
    print(f"Hyperparameters: {svm_clf.get_params()}")
    svm_clf.fit(X_train_scaled, y_train)
    svm_preds = svm_clf.predict(X_test_scaled)
    
    print(f"SVM Accuracy: {accuracy_score(y_test, svm_preds):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, svm_preds, target_names=classes))
    plot_confusion_matrix(y_test, svm_preds, classes, "SVM Confusion Matrix", "cm_svm.png")
    
    print("\nDone! Please check the generated images for your report.")

if __name__ == "__main__":
    main()
