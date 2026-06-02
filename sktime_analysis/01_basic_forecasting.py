"""
01_basic_forecasting.py
Базові робочі процеси прогнозування з sktime
На основі розділів 1.2.1-1.2.4 з 01_forecasting.ipynb
"""

import warnings
import numpy as np
import pandas as pd
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.naive import NaiveForecaster
from sktime.split import temporal_train_test_split
from sktime.utils.plotting import plot_series
import matplotlib.pyplot as plt

# Придушуємо попередження
warnings.filterwarnings("ignore")

def main():
    print("=== 01_basic_forecasting.py ===")
    print("Базові робочі процеси прогнозування")
    print()
    
    # Крок 1: Завантаження даних
    print("Крок 1: Завантаження даних...")
    y = load_airline()
    print(f"Дані завантажено: {y.shape[0]} спостережень")
    print(f"Період: {y.index[0]} - {y.index[-1]}")
    print(f"Перші 5 значень:\n{y.head()}")
    print()
    
    # Крок 2: Розділення на навчальну та тестову вибірки
    print("Крок 2: Розділення на навчальну та тестову вибірки...")
    y_train, y_test = temporal_train_test_split(y, test_size=36)
    print(f"Навчальна вибірка: {y_train.shape[0]} спостережень")
    print(f"Тестова вибірка: {y_test.shape[0]} спостережень")
    print()
    
    # Крок 3: Створення горизонту прогнозування
    print("Крок 3: Створення горизонту прогнозування...")
    fh = ForecastingHorizon(y_test.index, is_relative=False)
    print(f"Горизонт прогнозування: {fh}")
    print()
    
    # Крок 4: Створення та навчання моделі
    print("Крок 4: Створення та навчання моделі NaiveForecaster...")
    forecaster = NaiveForecaster(strategy="last", sp=12)
    forecaster.fit(y_train)
    print("Модель навчена")
    print()
    
    # Крок 5: Прогнозування
    print("Крок 5: Прогнозування...")
    y_pred = forecaster.predict(fh)
    print(f"Прогноз отримано: {y_pred.shape[0]} значень")
    print(f"Перші 5 прогнозних значень:\n{y_pred.head()}")
    print()
    
    # Крок 6: Візуалізація
    print("Крок 6: Візуалізація результатів...")
    fig, ax = plot_series(y_train, y_test, y_pred, 
                         labels=["Навчальні дані", "Тестові дані", "Прогноз"])
    plt.title("Базовий прогноз з NaiveForecaster")
    plt.savefig("sktime_analysis/results/plots/01_basic_forecast.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Графік збережено як 01_basic_forecast.png")
    print()
    
    # Крок 7: Оцінка якості
    print("Крок 7: Оцінка якості прогнозу...")
    from sktime.performance_metrics.forecasting import mean_absolute_error, mean_absolute_percentage_error
    
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    
    print(f"MAE: {mae:.2f}")
    print(f"MAPE: {mape:.2f}")
    print()
    
    print("=== Завершено успішно ===")

if __name__ == "__main__":
    main()