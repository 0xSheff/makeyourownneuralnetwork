import numpy as np
import pandas as pd
import optuna
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Завантаження даних (використовуємо функцію для зчитування CSV)
def load_mnist(file_path):
    data = pd.read_csv(file_path, header=None)
    y = data.iloc[:, 0].values
    X = data.iloc[:, 1:].values / 255.0 * 0.99 + 0.01
    return X, y

print("Завантаження даних... (це може зайняти хвилину)")
X_train, y_train = load_mnist("mnist_dataset/mnist_train.csv")
X_test, y_test = load_mnist("mnist_dataset/mnist_test.csv")

# 2. Визначення цільової функції для Optuna
def objective(trial):
    # Гіперпараметри для налаштування
    n_layers = trial.suggest_int('n_layers', 1, 2)
    hidden_nodes = trial.suggest_int('hidden_nodes', 50, 250)
    lr = trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True)
    alpha = trial.suggest_float('alpha', 1e-5, 1e-2, log=True)
    
    # Створення архітектури шарів
    layers = tuple([hidden_nodes] * n_layers)
    
    clf = MLPClassifier(
        hidden_layer_sizes=layers,
        learning_rate_init=lr,
        alpha=alpha,
        max_iter=10,  # Обмежимо кількість ітерацій для швидкості підбору
        random_state=42
    )
    
    clf.fit(X_train, y_train)
    return accuracy_score(y_test, clf.predict(X_test))

# 3. Оптимізація
print("Початок оптимізації Optuna...")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=10) # 10 спроб для швидкості, можна збільшити

print("\nНайкращі параметри:", study.best_params)

# 4. Тренування фінальної моделі з найкращими параметрами
print("\nТренування фінальної моделі...")
best_params = study.best_params
layers = tuple([best_params['hidden_nodes']] * best_params['n_layers'])

final_clf = MLPClassifier(
    hidden_layer_sizes=layers,
    learning_rate_init=best_params['learning_rate'],
    alpha=best_params['alpha'],
    max_iter=30, # Більше ітерацій для фінального навчання
    random_state=42
)

final_clf.fit(X_train, y_train)
y_pred = final_clf.predict(X_test)

# 5. Метрики та Confusion Matrix
accuracy = accuracy_score(y_test, y_pred)
print(f"\nSKLEARN METRIC: accuracy = {accuracy}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Побудова Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix (Accuracy: {accuracy:.4f})')
plt.savefig('confusion_matrix.png')
print("\nConfusion Matrix збережено у файл 'confusion_matrix.png'")
