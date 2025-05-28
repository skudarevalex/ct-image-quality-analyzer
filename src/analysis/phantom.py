"""
Модуль для анализа фантомных КТ-изображений.
Включает функции для расчета полного набора метрик качества и обработки фантомных исследований.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.data.loaders import read_dicom_series
from src.metrics.traditional import calculate_noise, calculate_cnr, calculate_snr
from src.metrics.structural import calculate_rmse, calculate_ssim_index, calculate_ms_ssim_index
from src.metrics.noise import calculate_nps
from src.metrics.transfer import calculate_mtf_edge, calculate_ttf
from src.metrics.detectability import calculate_detectability_index, simulate_lesion_task_functions


def calculate_all_metrics(reference_image, test_image, signal_roi_coords, background_roi_coords, 
                          metrics_roi_coords=None, edge_roi_coords=None, pixel_size_mm=1.0,
                          task_diameters_mm=[5, 10], task_contrasts_hu=[-15, 50]):
    """
    Рассчитывает полный набор метрик качества изображения.
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестируемое изображение
        signal_roi_coords: Координаты ROI сигнала
        background_roi_coords: Координаты ROI фона
        metrics_roi_coords: Координаты ROI для структурных метрик
        edge_roi_coords: Координаты ROI с краем для расчета MTF/TTF
        pixel_size_mm: Размер пикселя в мм
        task_diameters_mm: Диаметры метастазов в мм для расчета индекса обнаружения
        task_contrasts_hu: Контрасты метастазов в HU для расчета индекса обнаружения
    
    Returns:
        Словарь с рассчитанными метриками
    """
    metrics = {}
    
    # Традиционные метрики
    metrics['noise'] = calculate_noise(test_image, background_roi_coords)
    metrics['cnr'] = calculate_cnr(test_image, signal_roi_coords, background_roi_coords)
    metrics['snr'] = calculate_snr(test_image, signal_roi_coords)
    
    # Структурные метрики
    if metrics_roi_coords:
        metrics['rmse'] = calculate_rmse(reference_image, test_image, metrics_roi_coords)
        metrics['ssim'] = calculate_ssim_index(reference_image, test_image, metrics_roi_coords)
        metrics['ms_ssim'] = calculate_ms_ssim_index(reference_image, test_image, metrics_roi_coords)
    
    # Шумовые характеристики
    try:
        nps_2d, radial_nps, nps_freqs, f_av, peak_freq = calculate_nps(test_image, background_roi_coords, pixel_size_mm)
        metrics['nps_f_av'] = f_av
        metrics['nps_peak_freq'] = peak_freq
    except Exception as e:
        print(f"Ошибка при расчете NPS: {str(e)}")
        metrics['nps_f_av'] = None
        metrics['nps_peak_freq'] = None
        nps_freqs, radial_nps = None, None
    
    # MTF/TTF
    try:
        if edge_roi_coords:
            freq_mtf, mtf_values, mtf50, mtf10 = calculate_mtf_edge(test_image, edge_roi_coords, pixel_size_mm)
            metrics['mtf50'] = mtf50
            metrics['mtf10'] = mtf10
        
        # TTF
        freq_ttf, ttf_values, ttf50, ttf10 = calculate_ttf(test_image, signal_roi_coords, background_roi_coords, pixel_size_mm)
        metrics['ttf50'] = ttf50
        metrics['ttf10'] = ttf10
    except Exception as e:
        print(f"Ошибка при расчете MTF/TTF: {str(e)}")
        metrics['mtf50'] = None
        metrics['mtf10'] = None
        metrics['ttf50'] = None
        metrics['ttf10'] = None
        freq_ttf, ttf_values = None, None
    
    # Индекс обнаружения
    if freq_ttf is not None and ttf_values is not None and nps_freqs is not None and radial_nps is not None:
        try:
            for diameter in task_diameters_mm:
                for contrast in task_contrasts_hu:
                    task_function = simulate_lesion_task_functions(diameter, contrast)
                    d_prime = calculate_detectability_index(
                        (freq_ttf, ttf_values), 
                        (nps_freqs, radial_nps), 
                        task_function, 
                        pixel_size_mm
                    )
                    metrics[f'd_prime_{diameter}mm_{abs(contrast)}HU'] = d_prime
        except Exception as e:
            print(f"Ошибка при расчете индекса обнаружения: {str(e)}")
    
    return metrics


def process_phantom_studies(reference_dir, test_dirs, output_dir, 
                           signal_roi_coords, background_roi_coords, 
                           metrics_roi_coords=None, edge_roi_coords=None,
                           pixel_size_mm=1.0, slice_range=None):
    """
    Обрабатывает фантомные исследования для оценки качества изображений.
    
    Args:
        reference_dir: Директория с референсными DICOM файлами
        test_dirs: Список директорий с тестируемыми DICOM файлами
        output_dir: Директория для сохранения результатов
        signal_roi_coords: Координаты ROI сигнала
        background_roi_coords: Координаты ROI фона
        metrics_roi_coords: Координаты ROI для структурных метрик
        edge_roi_coords: Координаты ROI с краем для расчета MTF/TTF
        pixel_size_mm: Размер пикселя в мм
        slice_range: Диапазон срезов для обработки
    """
    # Создаем выходные директории, если они не существуют
    os.makedirs(os.path.join(output_dir, "csv", "phantoms"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures", "phantoms"), exist_ok=True)
    
    # Читаем референсные изображения
    ref_images, ref_meta = read_dicom_series(reference_dir, slice_range)
    
    # Создаем файл CSV для сохранения результатов
    csv_path = os.path.join(output_dir, "csv", "phantoms", "phantom_metrics_results.csv")
    
    # Определяем все метрики, которые будем записывать в CSV
    metrics_columns = ['Directory', 'Slice', 'Noise', 'CNR', 'SNR', 'RMSE', 'SSIM', 'MS_SSIM', 
                       'NPS_f_av', 'NPS_peak_freq', 'MTF50', 'MTF10', 'TTF50', 'TTF10']
    
    # Добавляем столбцы для индекса обнаружения при различных размерах и контрастах
    task_diameters_mm = [5, 10]
    task_contrasts_hu = [-15, -50, 50, 200]
    
    for diameter in task_diameters_mm:
        for contrast in task_contrasts_hu:
            metrics_columns.append(f'd_prime_{diameter}mm_{abs(contrast)}HU')
    
    # Записываем заголовок CSV
    with open(csv_path, 'w') as f:
        f.write(','.join(metrics_columns) + '\n')
    
    # Обрабатываем каждую тестовую директорию
    for test_dir in test_dirs:
        print(f"Обработка {test_dir}...")
        test_images, test_meta = read_dicom_series(test_dir, slice_range)
        
        # Проверяем, что количество срезов совпадает
        if ref_images.shape[0] != test_images.shape[0]:
            print(f"Предупреждение: количество срезов в {test_dir} не совпадает с референсными изображениями")
            continue
        
        # Обрабатываем каждый срез
        for slice_idx in range(ref_images.shape[0]):
            ref_slice = ref_images[slice_idx]
            test_slice = test_images[slice_idx]
            
            # Расчет метрик
            metrics = calculate_all_metrics(
                ref_slice, test_slice, 
                signal_roi_coords, background_roi_coords,
                metrics_roi_coords, edge_roi_coords,
                pixel_size_mm, task_diameters_mm, task_contrasts_hu
            )
            
            # Запись результатов в CSV
            with open(csv_path, 'a') as f:
                row_values = [os.path.basename(test_dir), str(slice_idx)]
                
                # Добавляем значения для каждой метрики
                for column in metrics_columns[2:]:  # Пропускаем Directory и Slice
                    column_key = column.lower()  # Преобразуем имя столбца в ключ словаря
                    
                    # Обработка специальных случаев для индекса обнаружения
                    if column.startswith('d_prime_'):
                        parts = column.split('_')
                        diameter = parts[1].replace('mm', '')
                        contrast = parts[2].replace('HU', '')
                        column_key = f'd_prime_{diameter}mm_{contrast}HU'
                    
                    value = metrics.get(column_key, '')
                    row_values.append(str(value) if value is not None else '')
                
                f.write(','.join(row_values) + '\n')
            
            # Сохранение визуализации для каждого 10-го среза
            if slice_idx % 10 == 0:
                _save_comparison_figure(
                    ref_slice, test_slice, 
                    os.path.join(output_dir, "figures", "phantoms", f"{os.path.basename(test_dir)}_slice{slice_idx}.png"),
                    signal_roi_coords, background_roi_coords, metrics_roi_coords, metrics
                )
    
    print(f"Обработка фантомных исследований завершена. Результаты сохранены в {output_dir}")


def _save_comparison_figure(ref_slice, test_slice, output_path, signal_roi_coords, background_roi_coords, metrics_roi_coords, metrics):
    """
    Сохраняет сравнительную визуализацию референсного и тестового срезов с указанием ROI и метрик.
    
    Args:
        ref_slice: Референсный срез
        test_slice: Тестовый срез
        output_path: Путь для сохранения рисунка
        signal_roi_coords: Координаты ROI сигнала
        background_roi_coords: Координаты ROI фона
        metrics_roi_coords: Координаты ROI для структурных метрик
        metrics: Словарь с рассчитанными метриками
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Настройка отображения в окне специфичном для органа (печень или легкие)
    if np.median(test_slice) < -300:  # Примерно определяем, что это изображение легких
        vmin, vmax = -1000, 200
    else:  # Предполагаем, что это изображение брюшной полости
        vmin, vmax = -150, 250
    
    axes[0].imshow(ref_slice, cmap='gray', vmin=vmin, vmax=vmax)
    axes[0].set_title('Референсное изображение')
    axes[1].imshow(test_slice, cmap='gray', vmin=vmin, vmax=vmax)
    axes[1].set_title(f'Тестируемое изображение')
    
    # Добавление ROI
    if signal_roi_coords:
        x, y, w, h = signal_roi_coords
        rect_signal = plt.Rectangle((x, y), w, h, edgecolor='r', facecolor='none')
        axes[0].add_patch(rect_signal)
        rect_signal = plt.Rectangle((x, y), w, h, edgecolor='r', facecolor='none')
        axes[1].add_patch(rect_signal)
    
    if background_roi_coords:
        x, y, w, h = background_roi_coords
        rect_bg = plt.Rectangle((x, y), w, h, edgecolor='g', facecolor='none')
        axes[0].add_patch(rect_bg)
        rect_bg = plt.Rectangle((x, y), w, h, edgecolor='g', facecolor='none')
        axes[1].add_patch(rect_bg)
    
    if metrics_roi_coords:
        x, y, w, h = metrics_roi_coords
        rect_metrics = plt.Rectangle((x, y), w, h, edgecolor='b', facecolor='none')
        axes[0].add_patch(rect_metrics)
        rect_metrics = plt.Rectangle((x, y), w, h, edgecolor='b', facecolor='none')
        axes[1].add_patch(rect_metrics)
    
    # Добавление информации о метриках
    info_text = f"Шум: {metrics.get('noise', 'N/A'):.2f}\n" \
               f"CNR: {metrics.get('cnr', 'N/A'):.2f}\n" \
               f"RMSE: {metrics.get('rmse', 'N/A'):.2f}\n" \
               f"SSIM: {metrics.get('ssim', 'N/A'):.4f}\n" \
               f"MS-SSIM: {metrics.get('ms_ssim', 'N/A'):.4f}\n" \
               f"TTF50: {metrics.get('ttf50', 'N/A'):.4f}\n" \
               f"d' (5mm, 15HU): {metrics.get('d_prime_5mm_15HU', 'N/A'):.2f}"
    
    plt.figtext(0.5, 0.01, info_text, ha='center', fontsize=12, bbox={'facecolor': 'white', 'alpha': 0.8, 'pad': 5})
    
    # Сохранение изображения
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
