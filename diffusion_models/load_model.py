from pathlib import Path
import skops.io as sio
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load the test data (to verify model functionality)
print("Loading test data...")
X, y = load_iris(return_X_y=True)
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Path to the saved model file
model_path = Path("diffusion_models/models/iris_random_forest.skops")

if not model_path.exists():
    raise FileNotFoundError(f"Model file not found at path: {model_path}. Run save_model.py first!")

# 3. Detect types in the model file for security check (a core feature of skops)
print("Analyzing model file security...")
unknown_types = sio.get_untrusted_types(file=model_path)
print(f"Untrusted types in the model file: {unknown_types}")

# 4. Securely load the model
print("Loading the model...")
loaded_model = sio.load(model_path, trusted=unknown_types)

# 5. Evaluate the loaded model on the test data
y_pred = loaded_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel loaded and tested successfully!")
print(f"Loaded model accuracy: {accuracy:.4f}")
print(f"First 5 predictions of the model: {y_pred[:5]}")