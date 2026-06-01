from pathlib import Path

import skops.io as sio
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# 1. Дані
X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 2. Навчаємо звичайну sklearn-модель
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42
)

model.fit(X_train, y_train)


# 3. Перевіряємо якість до збереження
y_pred = model.predict(X_test)
print("Accuracy before saving:", accuracy_score(y_test, y_pred))


# 4. Створюємо папку для збереження моделі
models_dir = Path("models")
models_dir.mkdir(parents=True, exist_ok=True)


# 5. Зберігаємо модель через skops у файл
model_path = models_dir / "iris_random_forest.skops"

sio.dump(model, model_path)

print(f"Model saved to: {model_path}")


# 6. Перевіряємо, чи файл моделі справді створено
if model_path.exists():
    print(f"Model file exists: {model_path}")
else:
    print("Model file was not created.")


# 7. Перевіряємо, чи є недовірені типи у збереженому файлі
unknown_types = sio.get_untrusted_types(file=model_path)

print("Untrusted types:")
print(unknown_types)

# ---------------------------------------------------------------

# 8. Завантажуємо модель назад із файлу
loaded_model = sio.load(
    model_path,
    trusted=unknown_types
)


# 9. Перевіряємо, що модель працює після завантаження
loaded_pred = loaded_model.predict(X_test)

print("Accuracy after loading:", accuracy_score(y_test, loaded_pred))
print("Predictions:", loaded_pred[:5])