"""
Модуль для расчета традиционных метрик качества КТ-изображений:
- Шум (стандартное отклонение)
- CNR (отношение контраст/шум)
- SNR (отношение сигнал/шум)
- Низкоконтрастное разрешение
"""

import numpy as np
from src.data.loaders import extract_roi


def calculate_noise(image, roi_coords):
    """
    Рассчитывает шум как стандартное отклонение в указанной области интереса.
    
    Args:
        image: Изображение
        roi_coords: Координаты ROI в формате (x, y, width, height)
    
    Returns:
        Значение шума (стандартное отклонение)
    """
    roi = extract_roi(image, roi_coords)
    return np.std(roi)


def calculate_cnr(image, roi_signal_coords, roi_background_coords):
    """
    Рассчитывает отношение контраст/шум.
    
    Args:
        image: Изображение
        roi_signal_coords: Координаты ROI сигнала в формате (x, y, width, height)
        roi_background_coords: Координаты ROI фона в формате (x, y, width, height)
    
    Returns:
        Значение CNR
    """
    signal_roi = extract_roi(image, roi_signal_coords)
    background_roi = extract_roi(image, roi_background_coords)
    
    signal_mean = np.mean(signal_roi)
    background_mean = np.mean(background_roi)
    background_std = np.std(background_roi)
    
    # Избегаем деления на ноль
    if background_std == 0:
        return 0
    
    cnr = abs(signal_mean - background_mean) / background_std
    return cnr


def calculate_snr(image, roi_signal_coords):
    """
    Рассчитывает отношение сигнал/шум.
    
    Args:
        image: Изображение
        roi_signal_coords: Координаты ROI сигнала в формате (x, y, width, height)
    
    Returns:
        Значение SNR
    """
    signal_roi = extract_roi(image, roi_signal_coords)
    signal_mean = np.mean(signal_roi)
    signal_std = np.std(signal_roi)
    
    # Избегаем деления на ноль
    if signal_std == 0:
        return 0
    
    snr = signal_mean / signal_std
    return snr


def measure_low_contrast_detectability(image, contrast_inserts_coords, background_coords, threshold_cnr=1.0):
    """
    Оценивает низкоконтрастное разрешение путем измерения CNR для вставок разного контраста.
    
    Args:
        image: Изображение
        contrast_inserts_coords: Список координат вставок разного контраста
        background_coords: Координаты ROI фона
        threshold_cnr: Пороговое значение CNR для определения "видимости" вставки
    
    Returns:
        Словарь с CNR для каждой вставки и минимальным видимым контрастом
    """
    results = {}
    cnr_values = []
    
    for i, roi_coords in enumerate(contrast_inserts_coords):
        cnr = calculate_cnr(image, roi_coords, background_coords)
        cnr_values.append(cnr)
        results[f'insert_{i}_cnr'] = cnr
    
    # Определение минимального видимого контраста (первая вставка с CNR > threshold_cnr)
    visible_inserts = [i for i, cnr in enumerate(cnr_values) if cnr > threshold_cnr]
    min_visible_insert = min(visible_inserts) if visible_inserts else None
    results['min_visible_insert'] = min_visible_insert
    
    return results
