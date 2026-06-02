"""
05_hyperparameter_exploration.py
Дослідження гіперпараметрів ThetaForecaster
"""

import warnings
import numpy as np
import pandas as pd
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.theta import ThetaForecaster
from sktime.split import temporal_train_test_split
from sktime.performance_metrics.forecasting import mean_absolute_error, mean_absolute_percentage_error
from sktime.utils.plotting import plot_series
import matplotlib.pyplot as plt
import itertools

# Придушуємо попередження
warnings.filterwarnings("ignore")

def main():
    print("=== 05_hyperparameter_exploration.py ===")
    print("Дослідження гіперпараметрів ThetaForecaster")
    print()

    # Крок 1: Завантаження та підготовка даних
    print("Крок 1: Завантаження та підготовка даних...")
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y, test_size=36)
    fh = ForecastingHorizon(y_test.index, is_relative=False)
    print("Дані підготовлено")
    print()

    # Крок 2: Визначення комбінацій гіперпараметрів
    print("Крок 2: Визначення комбінацій гіперпараметрів...")

    # Різні значення параметрів для тестування
    param_grid = {
        'sp': [12],  # сезонний період
        'deseasonalize': [True, False],  # чи видаляти сезонність
        'deseasonalize_model': ['additive', 'multiplicative'],  # модель сезонності
        'initial_level': [None, y_train.iloc[0]]  # початковий рівень
    }

    # Генеруємо всі комбінації параметрів
    param_combinations = list(itertools.product(
        param_grid['sp'],
        param_grid['deseasonalize'],
        param_grid['deseasonalize_model'],
        param_grid['initial_level']
    ))

    print(f"Загальна кількість комбінацій: {len(param_combinations)}")
    print()

    # Крок 3: Тестування всіх комбінацій
    print("Крок 3: Тестування всіх комбінацій параметрів...")

    results = []

    for i, (sp, deseasonalize, deseasonalize_model, initial_level) in enumerate(param_combinations):
        print(f"  Тестування комбінації {i+1}/{len(param_combinations)}: "
              f"sp={sp}, deseasonalize={deseasonalize}, model={deseasonalize_model}, initial_level={initial_level is not None}")

        try:
            # Створюємо та навчаємо модель
            kwargs = {
                'sp': sp,
                'deseasonalize': deseasonalize,
                'initial_level': initial_level
            }
            if deseasonalize:
                kwargs['deseasonalize_model'] = deseasonalize_model
            
            theta_forecaster = ThetaForecaster(**kwargs)

            theta_forecaster.fit(y_train)
            y_pred = theta_forecaster.predict(fh)

            # Обчислюємо метрики
            mae = mean_absolute_error(y_test, y_pred)
            mape = mean_absolute_percentage_error(y_test, y_pred)

            # Зберігаємо результати
            results.append({
                'combination_id': i+1,
                'sp': sp,
                'deseasonalize': deseasonalize,
                'deseasonalize_model': deseasonalize_model if deseasonalize else None,
                'initial_level': initial_level,
                'mae': mae,
                'mape': mape,
                'predictions': y_pred
            })

            print(f"    Успішно: MAE = {mae:.2f}, MAPE = {mape*100:.2f}%")

        except Exception as e:
            print(f"    ПОМИЛКА: {str(e)}")
            results.append({
                'combination_id': i+1,
                'sp': sp,
                'deseasonalize': deseasonalize,
                'deseasonalize_model': deseasonalize_model if deseasonalize else None,
                'initial_level': initial_level,
                'mae': np.nan,
                'mape': np.nan,
                'error': str(e)
            })

    print()

    # Крок 4: Аналіз результатів
    print("Крок 4: Аналіз результатів...")

    # Фільтруємо успішні результати
    successful_results = [r for r in results if not np.isnan(r['mae'])]

    if not successful_results:
        print("ПОМИЛКА: Жодна комбінація не спрацювала!")
        return

    # Сортуємо за MAE
    successful_results.sort(key=lambda x: x['mae'])

    print("Топ-5 найкращих комбінацій за MAE:")
    for i, result in enumerate(successful_results[:5]):
        print(f"{i+1}. MAE: {result['mae']:.2f}, MAPE: {result['mape']*100:.2f}%")
        print(f"   sp={result['sp']}, deseasonalize={result['deseasonalize']}, "
              f"model={result['deseasonalize_model']}, initial_level={result['initial_level'] is not None}")
    print()

    # Крок 5: Аналіз впливу окремих параметрів
    print("Крок 5: Аналіз впливу окремих параметрів...")

    # Групуємо за параметрами та обчислюємо середні метрики
    param_analysis = {}

    for param_name in ['sp', 'deseasonalize', 'deseasonalize_model', 'initial_level']:
        param_analysis[param_name] = {}

        for result in successful_results:
            param_value = result[param_name]
            if param_value not in param_analysis[param_name]:
                param_analysis[param_name][param_value] = {'mae': [], 'mape': []}

            param_analysis[param_name][param_value]['mae'].append(result['mae'])
            param_analysis[param_name][param_value]['mape'].append(result['mape'])

        # Обчислюємо середні
        print(f"Аналіз параметра '{param_name}':")
        for param_value, metrics in param_analysis[param_name].items():
            avg_mae = np.mean(metrics['mae'])
            avg_mape = np.mean(metrics['mape'])
            print(f"    Значення '{param_value}': Середній MAE = {avg_mae:.2f}, Середній MAPE = {avg_mape*100:.2f}%")
        print()

    # Крок 6: Візуалізація найкращих моделей
    print("Крок 6: Візуалізація найкращих моделей...")

    # Візуалізуємо топ-3 моделі
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    fig.suptitle('Порівняння найкращих комбінацій ThetaForecaster', fontsize=16)

    for i in range(min(3, len(successful_results))):
        result = successful_results[i]

        ax = axes[i]
        # Навчальні та тестові дані
        ax.plot(y_train.index.to_timestamp(), y_train.values, label='Навчальні дані', color='blue', linewidth=2)
        ax.plot(y_test.index.to_timestamp(), y_test.values, label='Тестові дані', color='green', linewidth=2)

        # Прогнози
        ax.plot(result['predictions'].index.to_timestamp(), result['predictions'].values,
               label='Прогноз', color='red', linewidth=2, linestyle='--')

        ax.set_title(f"MAE: {result['mae']:.2f}, MAPE: {result['mape']*100:.2f}%\n"
                     f"sp={result['sp']}, model={result['deseasonalize_model']}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("sktime_analysis/results/plots/05_hyperparameter_comparison.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Графік порівняння збережено як 05_hyperparameter_comparison.png")
    print()

    # Крок 7: Збереження детальних результатів
    print("Крок 7: Збереження детальних результатів...")

    # Створюємо DataFrame з результатами
    results_df = pd.DataFrame([{
        'combination_id': r['combination_id'],
        'sp': r['sp'],
        'deseasonalize': r['deseasonalize'],
        'deseasonalize_model': r['deseasonalize_model'],
        'initial_level_set': r['initial_level'] is not None,
        'mae': r['mae'],
        'mape': r['mape'],
        'error': r.get('error', None)
    } for r in results])

    results_df.to_csv("sktime_analysis/results/data/hyperparameter_results.csv", index=False)
    print("Результати збережено в hyperparameter_results.csv")
    print()

    # Крок 8: Висновки
    print("Крок 8: Висновки про гіперпараметри...")

    best_result = successful_results[0]
    print("Найкраща комбінація:")
    print(f"  MAE: {best_result['mae']:.2f}")
    print(f"  MAPE: {best_result['mape']*100:.2f}%")
    print(f"  Параметри: sp={best_result['sp']}, deseasonalize={best_result['deseasonalize']}, "
          f"model={best_result['deseasonalize_model']}, initial_level={best_result['initial_level'] is not None}")
    print()
    print("=== Завершено успішно ===")

if __name__ == "__main__":
    main()