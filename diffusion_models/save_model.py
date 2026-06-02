from pathlib import Path
import skops.io as sio
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load the Iris dataset
print("Loading Iris data...")
X, y = load_iris(return_X_y=True)

# 2. Split into train and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create and train the model (Random Forest)
print("Training RandomForestClassifier model...")
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate the model's accuracy before saving
y_pred = model.predict(X_test)
print(f"Accuracy before saving: {accuracy_score(y_test, y_pred):.4f}")

# 5. Create directory for saving the model
models_dir = Path("diffusion_models/models")
models_dir.mkdir(parents=True, exist_ok=True)

# 6. Securely save the model using .skops format
model_path = models_dir / "iris_random_forest.skops"
sio.dump(model, model_path)
print(f"Model successfully saved to: {model_path}")