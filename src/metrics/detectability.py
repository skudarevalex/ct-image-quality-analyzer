"""
Модуль для расчета индекса обнаружения (detectability index, d') для КТ-изображений.
Используется для оценки выявляемости поражений различного размера и контраста.
"""

import numpy as np
from scipy import signal
from scipy.interpolate import interp1d


def calculate_detectability_index(ttf, nps, task_function, pixel_size_mm=1.0):
    """
    Рассчитывает индекс обнаружения (d') для заданной задачи.
    
    Args:
        ttf: Функция передачи задачи (TTF) - кортеж (частоты, значения)
        nps: Шумовой спектр мощности (NPS) - кортеж (частоты, значения)
        task_function: Функция для определения задачи (например, диск для обнаружения метастаза)
        pixel_size_mm: Размер пикселя в мм
    
    Returns:
        Значение индекса обнаружения (d')
    """
    ttf_freq, ttf_values = ttf
    nps_freq, nps_values = nps
    
    # Определяем общий диапазон частот
    min_freq = max(np.min(ttf_freq), np.min(nps_freq))
    max_freq = min(np.max(ttf_freq), np.max(nps_freq))
    
    # Создаем общую сетку частот
    common_freq = np.linspace(min_freq, max_freq, 1000)
    
    # Интерполируем TTF и NPS на общую сетку
    ttf_interp = interp1d(ttf_freq, ttf_values, bounds_error=False, fill_value=0)(common_freq)
    nps_interp = interp1d(nps_freq, nps_values, bounds_error=False, fill_value=0)(common_freq)
    
    # Избегаем деления на ноль
    nps_interp = np.maximum(nps_interp, 1e-10)
    
    # Расчет задачи
    task_vals = task_function(common_freq)
    
    # Расчет d' по формуле
    numerator = np.trapz(ttf_interp**2 * task_vals**2, common_freq)
    denominator = np.trapz(ttf_interp**2 * task_vals**2 * nps_interp, common_freq)
    
    if denominator > 0:
        d_prime = np.sqrt(numerator / denominator)
    else:
        d_prime = 0
    
    return d_prime


def create_disk_task_function(diameter_mm):
    """
    Создает функцию задачи для обнаружения диска заданного диаметра.
    
    Args:
        diameter_mm: Диаметр диска в мм
    
    Returns:
        Функция задачи
    """
    def task_function(freq):
        radius = diameter_mm / 2
        return 2 * np.pi * radius**2 * np.abs(
            np.where(freq > 0, 
                     signal.jn(1, 2 * np.pi * radius * freq) / (np.pi * radius * freq), 
                     1)
        )
    
    return task_function


def create_gaussian_task_function(fwhm_mm):
    """
    Создает функцию задачи для обнаружения гауссовой особенности заданной ширины.
    
    Args:
        fwhm_mm: Полная ширина на половине максимума в мм
    
    Returns:
        Функция задачи
    """
    def task_function(freq):
        sigma = fwhm_mm / 2.355  # FWHM = 2.355 * sigma
        return np.exp(-(np.pi * sigma * freq)**2)
    
    return task_function


def simulate_lesion_task_functions(diameter_mm, contrast_hu):
    """
    Создает функции задачи для симуляции различных типов метастатических поражений.
    
    Args:
        diameter_mm: Диаметр поражения в мм
        contrast_hu: Контраст поражения в HU (отрицательный для гиподенсных метастазов)
    
    Returns:
        Функция задачи
    """
    # Для гиподенсного метастаза (диск)
    if contrast_hu < 0:
        return create_disk_task_function(diameter_mm)
    # Для GGO (гауссова функция)
    else:
        return create_gaussian_task_function(diameter_mm)
