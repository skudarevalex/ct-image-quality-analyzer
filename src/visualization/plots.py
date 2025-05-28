"""
Модуль для визуализации результатов анализа КТ-изображений.
Содержит функции для построения различных графиков и визуализаций.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(file_path):
    """
    Загружает данные метрик из CSV-файла.
    
    Args:
        file_path: Путь к CSV-файлу с результатами
    
    Returns:
        DataFrame с данными
    """
    df = pd.read_csv(file_path)
    
    # Разделение названия директории на компоненты дозы и алгоритма
    # Предполагаемый формат: "Dose{XX}pct_{Algorithm}"
    df[['Dose', 'Algorithm']] = df['Directory'].str.extract(r'Dose(\d+)pct_(.*)')
    df['Dose'] = df['Dose'].astype(int)
    
    return df


def plot_metrics_vs_dose(df, metric_name, output_path=None):
    """
    Строит график зависимости метрики от дозы для различных алгоритмов.
    
    Args:
        df: DataFrame с данными
        metric_name: Название метрики для построения
        output_path: Путь для сохранения графика (None - только отображение)
    """
    plt.figure(figsize=(10, 6))
    
    # Группировка по дозе и алгоритму, расчет среднего и стандартного отклонения
    grouped = df.groupby(['Dose', 'Algorithm'])[metric_name].agg(['mean', 'std']).reset_index()
    
    # Выбор уникальных алгоритмов
    algorithms = sorted(df['Algorithm'].unique())
    
    # Цветовая палитра
    colors = plt.cm.tab10(np.linspace(0, 1, len(algorithms)))
    
    # Построение графика для каждого алгоритма
    for i, alg in enumerate(algorithms):
        alg_data = grouped[grouped['Algorithm'] == alg]
        plt.errorbar(
            alg_data['Dose'], 
            alg_data['mean'], 
            yerr=alg_data['std'],
            label=alg,
            color=colors[i],
            marker='o',
            linestyle='-',
            capsize=5,
            markersize=8
        )
    
    # Оформление графика
    plt.xlabel('Доза облучения (%)', fontsize=12)
    plt.ylabel(f'Значение метрики {metric_name}', fontsize=12)
    plt.title(f'Зависимость {metric_name} от дозы облучения', fontsize=14)
    plt.legend(title='Алгоритм реконструкции', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Сохранение или отображение
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_heatmap(df, metric_name, output_path=None):
    """
    Строит тепловую карту значений метрики для различных комбинаций дозы и алгоритма.
    
    Args:
        df: DataFrame с данными
        metric_name: Название метрики для построения
        output_path: Путь для сохранения графика (None - только отображение)
    """
    # Группировка по дозе и алгоритму, расчет среднего
    pivot_data = df.groupby(['Dose', 'Algorithm'])[metric_name].mean().reset_index()
    
    # Создание сводной таблицы
    pivot_table = pivot_data.pivot(index='Algorithm', columns='Dose', values=metric_name)
    
    # Построение тепловой карты
    plt.figure(figsize=(10, 8))
    
    # Выбор цветовой палитры в зависимости от метрики
    if metric_name in ['SSIM', 'MS_SSIM']:
        cmap = 'viridis'  # Для метрик, где выше - лучше
        vmin = pivot_table.min().min() * 0.95
        vmax = 1.0
    elif metric_name == 'CNR':
        cmap = 'viridis'  # Для метрик, где выше - лучше
        vmin = pivot_table.min().min() * 0.9
        vmax = pivot_table.max().max() * 1.1
    else:  # 'Noise', 'RMSE'
        cmap = 'viridis_r'  # Для метрик, где ниже - лучше
        vmin = 0
        vmax = pivot_table.max().max() * 1.1
    
    # Построение тепловой карты
    sns.heatmap(
        pivot_table, 
        annot=True, 
        fmt='.3f',
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidths=.5,
        cbar_kws={'label': metric_name}
    )
    
    # Оформление графика
    plt.title(f'Тепловая карта {metric_name} для различных доз и алгоритмов', fontsize=14)
    plt.xlabel('Доза облучения (%)', fontsize=12)
    plt.ylabel('Алгоритм реконструкции', fontsize=12)
    plt.tight_layout()
    
    # Сохранение или отображение
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_radar_chart(df, algorithms, dose, output_path=None):
    """
    Строит лепестковую диаграмму для сравнения различных метрик при заданной дозе.
    
    Args:
        df: DataFrame с данными
        algorithms: Список алгоритмов для сравнения
        dose: Значение дозы для анализа
        output_path: Путь для сохранения графика (None - только отображение)
    """
    # Выбор данных для указанной дозы
    dose_data = df[df['Dose'] == dose]
    
    # Метрики для сравнения
    metrics = ['Noise', 'CNR', 'RMSE', 'SSIM', 'MS_SSIM']
    
    # Нормализация метрик для лепестковой диаграммы
    # Для 'Noise' и 'RMSE': ниже - лучше, поэтому инвертируем значения
    normalized_data = {}
    for metric in metrics:
        min_val = dose_data[metric].min()
        max_val = dose_data[metric].max()
        range_val = max_val - min_val
        
        if metric in ['Noise', 'RMSE']:
            # Инвертируем, чтобы более высокие значения были лучше
            normalized_data[metric] = {
                alg: 1 - (dose_data[dose_data['Algorithm'] == alg][metric].mean() - min_val) / range_val
                for alg in algorithms
            }
        else:
            normalized_data[metric] = {
                alg: (dose_data[dose_data['Algorithm'] == alg][metric].mean() - min_val) / range_val
                for alg in algorithms
            }
    
    # Создание лепестковой диаграммы
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Замыкание графика
    
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))
    
    # Цветовая палитра
    colors = plt.cm.tab10(np.linspace(0, 1, len(algorithms)))
    
    # Построение линий для каждого алгоритма
    for i, alg in enumerate(algorithms):
        values = [normalized_data[metric][alg] for metric in metrics]
        values += values[:1]  # Замыкание графика
        
        ax.plot(angles, values, 'o-', linewidth=2, color=colors[i], label=alg)
        ax.fill(angles, values, alpha=0.1, color=colors[i])
    
    # Подписи осей
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    
    # Оформление графика
    ax.set_ylim(0, 1)
    plt.title(f'Сравнение метрик качества изображения при дозе {dose}%', fontsize=14)
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Сохранение или отображение
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_dose_reduction_potential(df, reference_algorithm, reference_dose, metric_name, threshold, output_path=None):
    """
    Строит график потенциала снижения дозы для различных алгоритмов.
    
    Args:
        df: DataFrame с данными
        reference_algorithm: Алгоритм реконструкции, используемый как референс
        reference_dose: Доза облучения, используемая как референс (%)
        metric_name: Название метрики для анализа
        threshold: Пороговое значение метрики (% от референсного значения)
        output_path: Путь для сохранения графика (None - только отображение)
    """
    # Получение референсного значения метрики
    ref_value = df[(df['Algorithm'] == reference_algorithm) & 
                  (df['Dose'] == reference_dose)][metric_name].mean()
    
    # Расчет порогового значения
    if metric_name in ['Noise', 'RMSE']:
        # Для метрик, где ниже - лучше
        threshold_value = ref_value * (1 + threshold/100)
    else:
        # Для метрик, где выше - лучше
        threshold_value = ref_value * (1 - threshold/100)
    
    # Группировка по дозе и алгоритму, расчет среднего
    grouped = df.groupby(['Dose', 'Algorithm'])[metric_name].mean().reset_index()
    
    # Расчет минимальной дозы для каждого алгоритма, при которой метрика лучше порогового значения
    min_doses = {}
    algorithms = sorted(df['Algorithm'].unique())
    
    for alg in algorithms:
        alg_data = grouped[grouped['Algorithm'] == alg].sort_values('Dose')
        
        if metric_name in ['Noise', 'RMSE']:
            # Для метрик, где ниже - лучше
            acceptable = alg_data[alg_data[metric_name] <= threshold_value]
        else:
            # Для метрик, где выше - лучше
            acceptable = alg_data[alg_data[metric_name] >= threshold_value]
        
        if not acceptable.empty:
            min_doses[alg] = acceptable['Dose'].min()
        else:
            min_doses[alg] = None
    
    # Расчет потенциала снижения дозы
    dose_reduction = {}
    for alg in algorithms:
        if min_doses[alg] is not None:
            reduction = 100 * (reference_dose - min_doses[alg]) / reference_dose
            dose_reduction[alg] = reduction
        else:
            dose_reduction[alg] = 0
    
    # Построение графика
    plt.figure(figsize=(12, 6))
    
    # Сортировка алгоритмов по потенциалу снижения дозы
    sorted_algorithms = sorted(algorithms, key=lambda x: dose_reduction.get(x, 0), reverse=True)
    
    # Цветовая палитра
    colors = plt.cm.tab10(np.linspace(0, 1, len(algorithms)))
    color_dict = {alg: colors[i] for i, alg in enumerate(algorithms)}
    
    # Построение столбчатой диаграммы
    bars = plt.bar(
        sorted_algorithms,
        [dose_reduction.get(alg, 0) for alg in sorted_algorithms],
        color=[color_dict[alg] for alg in sorted_algorithms]
    )
    
    # Добавление подписей над столбцами
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2.,
            height + 1,
            f'{height:.1f}%',
            ha='center',
            va='bottom',
            fontsize=10
        )
    
    # Отметка референсного алгоритма
    ref_index = sorted_algorithms.index(reference_algorithm) if reference_algorithm in sorted_algorithms else -1
    if ref_index >= 0:
        bars[ref_index].set_color('gray')
        bars[ref_index].set_hatch('//')
    
    # Оформление графика
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.xlabel('Алгоритм реконструкции', fontsize=12)
    plt.ylabel('Потенциал снижения дозы (%)', fontsize=12)
    plt.title(f'Потенциал снижения дозы относительно {reference_algorithm} при {reference_dose}% дозе\n' +
              f'Пороговое значение {metric_name}: {threshold}% от референса', fontsize=14)
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Сохранение или отображение
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()
    
    return min_doses, dose_reduction


def plot_subjective_metrics(subjective_data, output_path=None):
    """
    Строит диаграмму субъективных оценок.
    
    Args:
        subjective_data: DataFrame с субъективными оценками
        output_path: Путь для сохранения графика (None - только отображение)
    """
    # Группировка по дозе, алгоритму и метрике, расчет среднего
    grouped = subjective_data.melt(
        id_vars=['Dose', 'Algorithm', 'Expert'], 
        var_name='Metric', 
        value_name='Score'
    )
    
    mean_scores = grouped.groupby(['Dose', 'Algorithm', 'Metric'])['Score'].mean().reset_index()
    
    # Построение диаграммы
    plt.figure(figsize=(14, 10))
    
    # Выбор уникальных метрик
    metrics = sorted(mean_scores['Metric'].unique())
    
    # Создание сводной таблицы
    pivot_table = mean_scores.pivot_table(
        index=['Dose', 'Algorithm'], 
        columns='Metric', 
        values='Score'
    ).reset_index()
    
    # Сортировка по дозе и алгоритму
    pivot_table = pivot_table.sort_values(['Dose', 'Algorithm'])
    
    # Создание категории для оси x
    pivot_table['Category'] = pivot_table.apply(
        lambda row: f"{int(row['Dose'])}% - {row['Algorithm']}", 
        axis=1
    )
    
    # Ширина группы столбцов
    width = 0.8 / len(metrics)
    
    # Расположение групп
    x = np.arange(len(pivot_table))
    
    # Цветовая палитра
    colors = plt.cm.tab10(np.linspace(0, 1, len(metrics)))
    
    # Построение групп столбцов
    for i, metric in enumerate(metrics):
        plt.bar(
            x + i * width - width * (len(metrics) - 1) / 2, 
            pivot_table[metric], 
            width, 
            label=metric,
            color=colors[i],
            alpha=0.8
        )
    
    # Оформление графика
    plt.xlabel('Доза - Алгоритм', fontsize=12)
    plt.ylabel('Средняя оценка (1-5)', fontsize=12)
    plt.title('Сравнение субъективных оценок качества изображений', fontsize=14)
    plt.xticks(x, pivot_table['Category'], rotation=45, ha='right')
    plt.yticks(np.arange(0, 6, 0.5))
    plt.axhline(y=3, color='red', linestyle='--', alpha=0.5, label='Минимальный приемлемый уровень')
    plt.legend(title='Метрика оценки', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Сохранение или отображение
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_combined_assessment(objective_df, subjective_df, metric_name, subjective_metric, output_path=None):
    """
    Строит комбинированный график объективных и субъективных оценок.
    
    Args:
        objective_df: DataFrame с объективными метриками
        subjective_df: DataFrame с субъективными оценками
        metric_name: Название объективной метрики
        subjective_metric: Название субъективной метрики
        output_path: Путь для сохранения графика (None - только отображение)
    """
    # Группировка объективных данных
    obj_grouped = objective_df.groupby(['Dose', 'Algorithm'])[metric_name].mean().reset_index()
    
    # Группировка субъективных данных
    subj_grouped = subjective_df.groupby(['Dose', 'Algorithm'])[subjective_metric].mean().reset_index()
    
    # Объединение данных
    merged_df = pd.merge(obj_grouped, subj_grouped, on=['Dose', 'Algorithm'])
    
    # Построение диаграммы рассеяния
    plt.figure(figsize=(10, 8))
    
    # Выбор уникальных алгоритмов и доз
    algorithms = sorted(merged_df['Algorithm'].unique())
    doses = sorted(merged_df['Dose'].unique())
    
    # Цветовая палитра для алгоритмов
    colors = plt.cm.tab10(np.linspace(0, 1, len(algorithms)))
    color_dict = {alg: colors[i] for i, alg in enumerate(algorithms)}
    
    # Маркеры для различных доз
    markers = ['o', 's', 'D', '^', 'v', 'p', '*', 'h', 'X']
    marker_dict = {dose: markers[i % len(markers)] for i, dose in enumerate(doses)}
    
    # Построение точек
    for alg in algorithms:
        for dose in doses:
            data = merged_df[(merged_df['Algorithm'] == alg) & (merged_df['Dose'] == dose)]
            if not data.empty:
                plt.scatter(
                    data[metric_name], 
                    data[subjective_metric],
                    color=color_dict[alg],
                    marker=marker_dict[dose],
                    s=100,
                    label=f"{alg} - {dose}%",
                    alpha=0.8
                )
    
    # Регрессионная линия
    if not merged_df.empty:
        x = merged_df[metric_name]
        y = merged_df[subjective_metric]
        
        # Расчет коэффициента корреляции Пирсона
        correlation = np.corrcoef(x, y)[0, 1]
        
        # Линейная регрессия
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        
        # Построение линии
        x_range = np.linspace(x.min(), x.max(), 100)
        plt.plot(x_range, p(x_range), "r--", alpha=0.5)
        
        # Добавление формулы регрессии и коэффициента корреляции
        plt.text(
            0.05, 0.95, 
            f"y = {z[0]:.4f}x + {z[1]:.4f}\nR = {correlation:.4f}",
            transform=plt.gca().transAxes,
            fontsize=10,
            bbox=dict(facecolor='white', alpha=0.8)
        )
    
    # Оформление графика
    plt.xlabel(f'Объективная метрика ({metric_name})', fontsize=12)
    plt.ylabel(f'Субъективная оценка ({subjective_metric})', fontsize=12)
    plt.title(f'Соотношение между объективной метрикой и субъективной оценкой', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Создание пользовательской легенды для алгоритмов и доз
    from matplotlib.lines import Line2D
    
    # Легенда для алгоритмов
    alg_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=color_dict[alg], markersize=10, label=alg) 
                  for alg in algorithms]
    
    # Легенда для доз
    dose_handles = [Line2D([0], [0], marker=marker_dict[dose], color='black', markersize=8, label=f"{dose}%") 
                   for dose in doses]
    
    # Добавление легенд
    plt.legend(handles=alg_handles, title="Алгоритм", loc='upper left', bbox_to_anchor=(1.05, 1))
    plt.legend(handles=dose_handles, title="Доза", loc='upper left', bbox_to_anchor=(1.05, 0.5))
    
    plt.tight_layout()
    
    # Сохранение или отображение
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()
