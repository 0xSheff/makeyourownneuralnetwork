"""
03_quantile_forecasting.py
Квантильні прогнози з ThetaForecaster
На основі розділу 1.2.5 з 01_forecasting.ipynb
"""

import warnings
import numpy as np
import pandas as pd
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.theta import ThetaForecaster
from sktime.split import temporal_train_test_split
from sktime.utils.plotting import plot_series
from sktime.performance_metrics.forecasting import mean_absolute_error
import matplotlib.pyplot as plt

# Придушуємо попередження
warnings.filterwarnings("ignore")

def main():
    print("=== 03_quantile_forecasting.py ===")
    print("Квантильні прогнози з ThetaForecaster")
    print()

    # Крок 1: Завантаження та підготовка даних
    print("Крок 1: Завантаження та підготовка даних...")
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=36)
    fh = ForecastingHorizon(y_test.index, is_relative=False)
    print("Дані підготовлено")
    print()

    # Крок 2: Створення ThetaForecaster з сезонністю
    print("Крок 2: Створення ThetaForecaster з сезонністю...")
    theta_forecaster = ThetaForecaster(sp=12)
    theta_forecaster.fit(y_train)
    print("Модель навчена")
    print()

    # Крок 3: Квантильні прогнози для різних рівнів ймовірності
    print("Крок 3: Квантильні прогнози для різних рівнів ймовірності...")

    # Різні квантилі (відповідають рівням ймовірності)
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    quantile_names = ["10%", "25%", "50% (медіана)", "75%", "90%"]

    # Словник для зберігання прогнозів
    quantile_predictions = {}

    print("Обчислюємо квантильні прогнози:")
    for q, name in zip(quantiles, quantile_names):
        print(f"  - {name} квантиль...")
        y_pred_q = theta_forecaster.predict_quantiles(fh, alpha=[q])
        quantile_predictions[q] = y_pred_q
        print(f"    Перші 5 значень: {y_pred_q.head().values.flatten()[:5]}")

    print()

    # Крок 4: Аналіз ширини інтервалів прогнозування
    print("Крок 4: Аналіз ширини інтервалів прогнозування...")

    # Обчислюємо ширину інтервалу для кожного горизонту прогнозування
    interval_widths = {}

    for i in range(len(fh)):
        period = fh[i]
        values_at_period = [quantile_predictions[q].iloc[i, 0] for q in quantiles]
        min_val = min(values_at_period)
        max_val = max(values_at_period)
        width = max_val - min_val
        interval_widths[period] = {
            'min': min_val,
            'max': max_val,
            'width': width,
            'values': values_at_period
        }

    print("Ширина інтервалів для різних періодів прогнозування:")
    for period, data in list(interval_widths.items())[:5]:  # Показуємо перші 5
        print(f"  Період {period}: ширина = {data['width']:.2f} (від {data['min']:.2f} до {data['max']:.2f})")
    print()

    # Крок 5: Вплив квантиля на інтервал прогнозування
    print("Крок 5: Вплив квантиля на інтервал прогнозування...")

    # Порівняння різних інтервалів
    intervals_to_compare = [
        (0.1, 0.9, "80% інтервал (0.1-0.9)"),
        (0.25, 0.75, "50% інтервал (0.25-0.75)"),
        (0.05, 0.95, "90% інтервал (0.05-0.95)")
    ]

    print("Порівняння ширини різних інтервалів:")
    for q_low, q_high, name in intervals_to_compare:
        if q_low in quantile_predictions and q_high in quantile_predictions:
            width = quantile_predictions[q_high].iloc[0, 0] - quantile_predictions[q_low].iloc[0, 0]
            print(f"  {name}: ширина = {width:.2f}")
    print()
    
    # Крок 6: Візуалізація квантильних прогнозів
    print("Крок 6: Візуалізація квантильних прогнозів...")

    # Використовуємо plot_series з sktime для правильної візуалізації
    fig, ax = plot_series(y_train, y_test,
                         labels=["Навчальні дані", "Тестові дані"],
                         title="Квантильні прогнози ThetaForecaster")

    # Додаємо квантильні прогнози (конвертуємо індекси в datetime)
    colors = ['red', 'orange', 'purple', 'brown', 'pink']
    for i, (q, name) in enumerate(zip(quantiles, quantile_names)):
        # Конвертуємо Period індекс в datetime для matplotlib
        dates = quantile_predictions[q].index.to_timestamp()
        values = quantile_predictions[q].values.flatten()
        ax.plot(dates, values,
               label=f'{name} квантиль', color=colors[i], linestyle='--', alpha=0.7)

    ax.legend()
    plt.tight_layout()
    plt.savefig("sktime_analysis/results/plots/03_quantile_forecasts.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Графік збережено як 03_quantile_forecasts.png")
    print()

    # Крок 7: Детальна статистика
    print("Крок 7: Детальна статистика квантильних прогнозів...")

    print("Статистика для останнього прогнозного періоду:")
    last_period = fh[-1]
    print(f"Період: {last_period}")

    for q, name in zip(quantiles, quantile_names):
        value = quantile_predictions[q].loc[last_period].values[0]
        print(f"  {name}: {value:.2f}")

    # Ширина повного інтервалу
    full_width = quantile_predictions[0.9].loc[last_period].values[0] - quantile_predictions[0.1].loc[last_period].values[0]
    print(f"  Повна ширина (0.1-0.9): {full_width:.2f}")
    print()

    print("=== Завершено успішно ===")

if __name__ == "__main__":
    main()