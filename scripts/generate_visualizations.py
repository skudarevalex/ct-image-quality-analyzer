#!/usr/bin/env python
"""
Скрипт для генерации визуализаций результатов анализа КТ-изображений.

Пример использования:
    python generate_visualizations.py --data data/results/csv/phantoms/phantom_metrics_results.csv \
                                     --output data/results/figures/phantoms \
                                     --subjective data/results/csv/subjective_scores.csv
"""

import os
import sys
import argparse
import pandas as pd

# Добавляем родительскую директорию в путь для импорта
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.visualization.plots import (
    load_data, plot_metrics_vs_dose, plot_heatmap, plot_radar_chart,
    plot_dose_reduction_potential, plot_subjective_metrics, plot_combined_assessment
)


def main():
    parser = argparse.ArgumentParser(description='Генерация визуализаций результатов анализа КТ-изображений')
    
    parser.add_argument('--data', type=str, required=True,
                        help='Путь к CSV файлу с объективными метриками')
    
    parser.add_argument('--output', type=str, required=True,
                        help='Директория для сохранения визуализаций')
    
    parser.add_argument('--subjective', type=str, default=None,
                        help='Путь к CSV файлу с субъективными оценками')
    
    parser.add_argument('--reference_algorithm', type=str, default='iDose4_L4',
                        help='Алгоритм реконструкции, используемый как референс')
    
    parser.add_argument('--reference_dose', type=int, default=100,
                        help='Доза облучения, используемая как референс (%)')
    
    parser.add_argument('--threshold', type=float, default=5.0,
                        help='Пороговое значение для расчета потенциала снижения дозы (%)')
    
    args = parser.parse_args()
    
    # Проверка существования входного файла
    if not os.path.exists(args.data):
        print(f"Ошибка: файл с данными {args.data} не существует")
        return 1
    
    # Создание выходной директории, если она не существует
    os.makedirs(args.output, exist_ok=True)
    
    # Загрузка данных
    try:
        objective_data = load_data(args.data)
        print(f"Загружены данные из {args.data}: {len(objective_data)} строк")
    except Exception as e:
        print(f"Ошибка при загрузке данных: {str(e)}")
        return 1
    
    # Загрузка субъективных оценок (если указаны)
    subjective_data = None
    if args.subjective and os.path.exists(args.subjective):
        try:
            subjective_data = pd.read_csv(args.subjective)
            print(f"Загружены субъективные оценки из {args.subjective}: {len(subjective_data)} строк")
        except Exception as e:
            print(f"Ошибка при загрузке субъективных оценок: {str(e)}")
    
    # Построение графиков для объективных метрик
    metrics = ['Noise', 'CNR', 'RMSE', 'SSIM', 'MS_SSIM']
    additional_metrics = []
    
    # Добавляем метрики индекса обнаружения, если они есть в данных
    for col in objective_data.columns:
        if col.startswith('d_prime_') and col not in metrics:
            additional_metrics.append(col)
    
    metrics.extend(additional_metrics)
    
    # Фильтрация метрик - оставляем только те, которые есть в данных
    metrics = [m for m in metrics if m in objective_data.columns]
    
    if not metrics:
        print("Ошибка: в данных не найдены метрики качества изображений")
        return 1
    
    print(f"Найдены метрики: {', '.join(metrics)}")
    
    # Построение графиков для каждой метрики
    for metric in metrics:
        try:
            # График зависимости от дозы
            plot_metrics_vs_dose(
                objective_data, 
                metric, 
                output_path=os.path.join(args.output, f"{metric}_vs_dose.png")
            )
            
            # Тепловая карта
            plot_heatmap(
                objective_data, 
                metric, 
                output_path=os.path.join(args.output, f"{metric}_heatmap.png")
            )
            
            print(f"Созданы графики для метрики {metric}")
        except Exception as e:
            print(f"Ошибка при построении графиков для метрики {metric}: {str(e)}")
    
    # Получение уникальных алгоритмов и доз
    algorithms = sorted(objective_data['Algorithm'].unique())
    doses = sorted(objective_data['Dose'].unique())
    
    # Лепестковая диаграмма для различных доз
    for dose in doses:
        try:
            plot_radar_chart(
                objective_data,
                algorithms,
                dose,
                output_path=os.path.join(args.output, f"radar_chart_dose{dose}.png")
            )
            print(f"Создана лепестковая диаграмма для дозы {dose}%")
        except Exception as e:
            print(f"Ошибка при построении лепестковой диаграммы для дозы {dose}%: {str(e)}")
    
    # Потенциал снижения дозы для нескольких метрик
    dose_reduction_metrics = ['SSIM', 'CNR']
    dose_reduction_metrics = [m for m in dose_reduction_metrics if m in metrics]
    
    for metric in dose_reduction_metrics:
        try:
            min_doses, dose_reduction = plot_dose_reduction_potential(
                objective_data,
                args.reference_algorithm,
                args.reference_dose,
                metric,
                args.threshold,
                output_path=os.path.join(args.output, f"dose_reduction_potential_{metric}.png")
            )
            print(f"Создан график потенциала снижения дозы для метрики {metric}")
            
            # Сохранение результатов в CSV
            reduction_data = pd.DataFrame({
                'Algorithm': list(dose_reduction.keys()),
                'Min_Dose': [min_doses.get(alg) for alg in dose_reduction.keys()],
                'Dose_Reduction_Percent': [dose_reduction.get(alg) for alg in dose_reduction.keys()]
            })
            
            reduction_data.to_csv(os.path.join(args.output, f"dose_reduction_{metric}.csv"), index=False)
            print(f"Результаты потенциала снижения дозы сохранены в {os.path.join(args.output, f'dose_reduction_{metric}.csv')}")
        except Exception as e:
            print(f"Ошибка при расчете потенциала снижения дозы для метрики {metric}: {str(e)}")
    
    # Субъективные оценки и комбинированная оценка
    if subjective_data is not None:
        try:
            # Субъективные оценки
            plot_subjective_metrics(
                subjective_data,
                output_path=os.path.join(args.output, "subjective_metrics.png")
            )
            print("Создан график субъективных оценок")
            
            # Комбинированная оценка для нескольких объективных метрик
            for metric in ['SSIM', 'Noise', 'CNR']:
                if metric in metrics:
                    for subj_metric in ['Overall_Image_Quality', 'Sharpness', 'Noise_Level']:
                        if subj_metric in subjective_data.columns:
                            try:
                                plot_combined_assessment(
                                    objective_data,
                                    subjective_data,
                                    metric,
                                    subj_metric,
                                    output_path=os.path.join(args.output, f"combined_{metric}_{subj_metric}.png")
                                )
                                print(f"Создан комбинированный график для {metric} и {subj_metric}")
                            except Exception as e:
                                print(f"Ошибка при построении комбинированного графика для {metric} и {subj_metric}: {str(e)}")
        except Exception as e:
            print(f"Ошибка при визуализации субъективных оценок: {str(e)}")
    
    print(f"Визуализация завершена. Результаты сохранены в {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
