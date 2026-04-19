"""
02_theta_forecaster_basics.py
Введення у ThetaForecaster - основи роботи
На основі розділів 1.2.4-1.2.5 з 01_forecasting.ipynb
"""

import warnings
import numpy as np
import pandas as pd
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.theta import ThetaForecaster
from sktime.split import temporal_train_test_split
from sktime.utils.plotting import plot_series
from sktime.performance_metrics.forecasting import mean_absolute_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt

# Фільтруємо попередження
warnings.filterwarnings("ignore")

def main():
    print("=== 02_theta_forecaster_basics.py ===")
    print("Введення у ThetaForecaster")
    print()

    # Крок 1: Завантаження та підготовка даних
    print("Крок 1: Завантаження та підготовка даних...")
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=36)
    fh = ForecastingHorizon(y_test.index, is_relative=False)
    print("Дані підготовлено")
    print()

    # Крок 2: ThetaForecaster з дефолтними параметрами
    print("Крок 2: Створення ThetaForecaster з дефолтними параметрами...")
    theta_forecaster = ThetaForecaster(sp=12)
    print("ThetaForecaster створено з параметрами за замовчуванням:")
    print(f"  - initial_level: {theta_forecaster.initial_level}")
    print(f"  - deseasonalize: {theta_forecaster.deseasonalize}")
    print(f"  - sp: {theta_forecaster.sp}")
    print(f"  - deseasonalize_model: '{theta_forecaster.deseasonalize_model}'")
    print()

    # Крок 3: Навчання моделі
    print("Крок 3: Навчання ThetaForecaster...")
    theta_forecaster.fit(y_train)
    print("Модель навчена")
    print("Отримані параметри після навчання:")
    print(f"  - initial_level_: {theta_forecaster.initial_level_:.4f}")
    drift_value = theta_forecaster.drift_
    if drift_value is None:
        print("  - drift_: None")
    else:
        print(f"  - drift_: {drift_value:.6f}")
    print()

    # Крок 4: Прогнозування
    print("Крок 4: Прогнозування...")
    y_pred_theta = theta_forecaster.predict(fh)
    
    # Отримання інтервалів прогнозу (90%)
    y_pred_ints = theta_forecaster.predict_interval(fh, coverage=0.9)
    
    print(f"Прогноз отримано: {y_pred_theta.shape[0]} значень")
    print(f"Перші 5 прогнозних значень:\n{y_pred_theta.head()}")
    print()

    # Крок 5: Порівняння з NaiveForecaster
    print("Крок 5: Порівняння з NaiveForecaster...")
    naive_forecaster = NaiveForecaster(strategy="last", sp=12)
    naive_forecaster.fit(y_train)
    y_pred_naive = naive_forecaster.predict(fh)

    # Метрики якості
    mae_theta = mean_absolute_error(y_test, y_pred_theta)
    mape_theta = mean_absolute_percentage_error(y_test, y_pred_theta)
    mae_naive = mean_absolute_error(y_test, y_pred_naive)
    mape_naive = mean_absolute_percentage_error(y_test, y_pred_naive)

    print("Метрики якості:")
    print("ThetaForecaster:")
    print(f"  - MAE: {mae_theta:.4f}")
    print(f"  - MAPE: {mape_theta:.4f}")
    print("NaiveForecaster:")
    print(f"  - MAE: {mae_naive:.4f}")
    print(f"  - MAPE: {mape_naive:.4f}")
    print()

    # Крок 6: Візуалізація порівняння
    print("Крок 6: Візуалізація порівняння...")
    fig, ax = plot_series(y_train, y_test, y_pred_theta, y_pred_naive,
                         labels=["Train", "Test", "Theta", "Naive"])
    
    # Додаємо інтервали на графік, якщо потрібно (через matplotlib fill_between)
    ax.fill_between(y_pred_ints.index, y_pred_ints.iloc[:, 0], y_pred_ints.iloc[:, 1], color='b', alpha=0.1, label="90% CI")
    
    plt.title("Порівняння ThetaForecaster та NaiveForecaster")
    plt.savefig("sktime_analysis/results/plots/02_theta_vs_naive.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Графік збережено як 02_theta_vs_naive.png")
    print()

    # Крок 7: Детальніший аналіз прогнозів ThetaForecaster
    print("Крок 7: Детальніший аналіз прогнозів ThetaForecaster...")
    print("Останні 12 значень прогнозу:")
    print(y_pred_theta.tail(12))
    print()
    print("Статистика прогнозних значень:")
    print(f"  Мінімум: {y_pred_theta.min():.2f}")
    print(f"  Максимум: {y_pred_theta.max():.2f}")
    print(f"  Середнє: {y_pred_theta.mean():.2f}")
    print(f"  Стандартне відхилення: {y_pred_theta.std():.2f}")
    print()

    print("=== Завершено успішно ===")

if __name__ == "__main__":
    main()