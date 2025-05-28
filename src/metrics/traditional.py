"""
Модуль для расчета традиционных метрик качества КТ изображений
Включает шум, CNR, SNR и другие базовые характеристики
"""

import numpy as np
import logging
from typing import Tuple, Optional, Dict, Union
from scipy import stats

logger = logging.getLogger(__name__)

def calculate_noise(image: np.ndarray, roi: Tuple[int, int, int, int], 
                   exclude_outliers: bool = True, outlier_threshold: float = 3.0) -> float:
    """
    Вычисляет шум изображения как стандартное отклонение в заданном ROI
    
    Args:
        image: 2D массив изображения
        roi: Кортеж (x, y, width, height) координат ROI
        exclude_outliers: Исключать ли выбросы из расчета
        outlier_threshold: Порог для определения выбросов (в сигмах)
        
    Returns:
        float: Значение шума (стандартное отклонение)
    """
    try:
        # Валидация входных данных
        if image is None or len(image.shape) < 2:
            raise ValueError("Некорректное изображение")
        
        x, y, w, h = roi
        if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            raise ValueError(f"ROI {roi} выходит за границы изображения {image.shape}")
        
        if w <= 0 or h <= 0:
            raise ValueError(f"Некорректные размеры ROI: width={w}, height={h}")
        
        # Извлечение данных ROI
        roi_data = image[y:y+h, x:x+w].flatten()
        
        if len(roi_data) == 0:
            raise ValueError("Пустой ROI")
        
        # Исключение выбросов если требуется
        if exclude_outliers and len(roi_data) > 10:
            mean_val = np.mean(roi_data)
            std_val = np.std(roi_data)
            
            # Создаем маску для исключения выбросов
            outlier_mask = np.abs(roi_data - mean_val) <= (outlier_threshold * std_val)
            roi_data_clean = roi_data[outlier_mask]
            
            if len(roi_data_clean) > len(roi_data) * 0.5:  # Если исключили меньше 50%
                roi_data = roi_data_clean
                logger.debug(f"Исключено {len(roi_data) - len(roi_data_clean)} выбросов из {len(roi_data)} пикселей")
        
        # Расчет стандартного отклонения
        noise = float(np.std(roi_data, ddof=1))  # Используем выборочное стд. отклонение
        
        if noise < 0:
            logger.warning("Отрицательное значение шума, возвращаем абсолютное значение")
            noise = abs(noise)
        
        return noise
        
    except Exception as e:
        logger.error(f"Ошибка при расчете шума: {str(e)}")
        return float('nan')

def calculate_cnr(image: np.ndarray, signal_roi: Tuple[int, int, int, int], 
                 background_roi: Tuple[int, int, int, int], 
                 method: str = 'standard') -> float:
    """
    Вычисляет отношение контраст/шум (CNR)
    
    Args:
        image: 2D массив изображения
        signal_roi: ROI для сигнала (x, y, width, height)
        background_roi: ROI для фона (x, y, width, height)
        method: Метод расчета ('standard', 'abs', 'rms')
        
    Returns:
        float: Значение CNR
    """
    try:
        # Валидация ROI
        for roi_name, roi in [('signal', signal_roi), ('background', background_roi)]:
            x, y, w, h = roi
            if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
                raise ValueError(f"{roi_name} ROI {roi} выходит за границы изображения")
        
        # Извлечение данных из ROI
        signal_x, signal_y, signal_w, signal_h = signal_roi
        background_x, background_y, background_w, background_h = background_roi
        
        signal_data = image[signal_y:signal_y+signal_h, signal_x:signal_x+signal_w]
        background_data = image[background_y:background_y+background_h, 
                              background_x:background_x+background_w]
        
        # Расчет средних значений
        signal_mean = np.mean(signal_data)
        background_mean = np.mean(background_data)
        background_std = np.std(background_data, ddof=1)
        
        # Проверка на нулевое стандартное отклонение
        if background_std == 0:
            logger.warning("Нулевое стандартное отклонение в background ROI")
            return float('inf') if signal_mean != background_mean else 0.0
        
        # Расчет CNR в зависимости от метода
        if method == 'standard':
            cnr = (signal_mean - background_mean) / background_std
        elif method == 'abs':
            cnr = abs(signal_mean - background_mean) / background_std
        elif method == 'rms':
            signal_std = np.std(signal_data, ddof=1)
            combined_std = np.sqrt((background_std**2 + signal_std**2) / 2)
            cnr = abs(signal_mean - background_mean) / combined_std
        else:
            raise ValueError(f"Неизвестный метод расчета CNR: {method}")
        
        return float(cnr)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете CNR: {str(e)}")
        return float('nan')

def calculate_snr(image: np.ndarray, signal_roi: Tuple[int, int, int, int]) -> float:
    """
    Вычисляет отношение сигнал/шум (SNR)
    
    Args:
        image: 2D массив изображения
        signal_roi: ROI для сигнала (x, y, width, height)
        
    Returns:
        float: Значение SNR
    """
    try:
        x, y, w, h = signal_roi
        
        # Валидация ROI
        if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            raise ValueError(f"Signal ROI {signal_roi} выходит за границы изображения")
        
        # Извлечение данных ROI
        signal_data = image[y:y+h, x:x+w]
        
        signal_mean = np.mean(signal_data)
        signal_std = np.std(signal_data, ddof=1)
        
        # Проверка на нулевое стандартное отклонение
        if signal_std == 0:
            return float('inf') if signal_mean != 0 else 0.0
        
        snr = abs(signal_mean) / signal_std
        return float(snr)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете SNR: {str(e)}")
        return float('nan')

def calculate_roi_statistics(image: np.ndarray, roi: Tuple[int, int, int, int]) -> Dict[str, float]:
    """
    Вычисляет детальную статистику для ROI
    
    Args:
        image: 2D массив изображения
        roi: ROI координаты (x, y, width, height)
        
    Returns:
        Dict: Словарь со статистическими параметрами
    """
    try:
        x, y, w, h = roi
        
        # Валидация ROI
        if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            raise ValueError(f"ROI {roi} выходит за границы изображения")
        
        # Извлечение данных ROI
        roi_data = image[y:y+h, x:x+w].flatten()
        
        if len(roi_data) == 0:
            raise ValueError("Пустой ROI")
        
        # Расчет статистических параметров
        statistics = {
            'mean': float(np.mean(roi_data)),
            'std': float(np.std(roi_data, ddof=1)),
            'var': float(np.var(roi_data, ddof=1)),
            'min': float(np.min(roi_data)),
            'max': float(np.max(roi_data)),
            'median': float(np.median(roi_data)),
            'percentile_25': float(np.percentile(roi_data, 25)),
            'percentile_75': float(np.percentile(roi_data, 75)),
            'skewness': float(stats.skew(roi_data)),
            'kurtosis': float(stats.kurtosis(roi_data)),
            'count': len(roi_data),
            'area_mm2': w * h  # Площадь в пикселях, будет конвертирована в мм² позже
        }
        
        # Дополнительные производные параметры
        statistics['range'] = statistics['max'] - statistics['min']
        statistics['iqr'] = statistics['percentile_75'] - statistics['percentile_25']
        statistics['cv'] = (statistics['std'] / abs(statistics['mean']) * 100) if statistics['mean'] != 0 else float('inf')
        
        return statistics
        
    except Exception as e:
        logger.error(f"Ошибка при расчете статистики ROI: {str(e)}")
        return {'error': str(e)}

def calculate_uniformity(image: np.ndarray, roi: Tuple[int, int, int, int], 
                        method: str = 'coefficient_variation') -> float:
    """
    Вычисляет однородность изображения в заданном ROI
    
    Args:
        image: 2D массив изображения
        roi: ROI координаты (x, y, width, height)
        method: Метод расчета ('coefficient_variation', 'integral_uniformity', 'differential_uniformity')
        
    Returns:
        float: Значение однородности
    """
    try:
        x, y, w, h = roi
        roi_data = image[y:y+h, x:x+w]
        
        if method == 'coefficient_variation':
            # Коэффициент вариации (CV = std/mean * 100%)
            mean_val = np.mean(roi_data)
            std_val = np.std(roi_data, ddof=1)
            uniformity = (std_val / abs(mean_val) * 100) if mean_val != 0 else float('inf')
            
        elif method == 'integral_uniformity':
            # Интегральная однородность
            max_val = np.max(roi_data)
            min_val = np.min(roi_data)
            uniformity = ((max_val - min_val) / (max_val + min_val) * 100) if (max_val + min_val) != 0 else 0
            
        elif method == 'differential_uniformity':
            # Дифференциальная однородность (максимальная разность соседних пикселей)
            diff_horizontal = np.abs(np.diff(roi_data, axis=1))
            diff_vertical = np.abs(np.diff(roi_data, axis=0))
            max_diff = max(np.max(diff_horizontal), np.max(diff_vertical))
            mean_val = np.mean(roi_data)
            uniformity = (max_diff / mean_val * 100) if mean_val != 0 else float('inf')
            
        else:
            raise ValueError(f"Неизвестный метод расчета однородности: {method}")
        
        return float(uniformity)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете однородности: {str(e)}")
        return float('nan')

def calculate_contrast(image: np.ndarray, object_roi: Tuple[int, int, int, int], 
                     background_roi: Tuple[int, int, int, int], 
                     method: str = 'weber') -> float:
    """
    Вычисляет контраст между объектом и фоном
    
    Args:
        image: 2D массив изображения
        object_roi: ROI объекта (x, y, width, height)
        background_roi: ROI фона (x, y, width, height)
        method: Метод расчета ('weber', 'michelson', 'rms')
        
    Returns:
        float: Значение контраста
    """
    try:
        # Извлечение данных из ROI
        obj_x, obj_y, obj_w, obj_h = object_roi
        bg_x, bg_y, bg_w, bg_h = background_roi
        
        object_data = image[obj_y:obj_y+obj_h, obj_x:obj_x+obj_w]
        background_data = image[bg_y:bg_y+bg_h, bg_x:bg_x+bg_w]
        
        obj_mean = np.mean(object_data)
        bg_mean = np.mean(background_data)
        
        if method == 'weber':
            # Контраст Вебера: (I_obj - I_bg) / I_bg
            contrast = (obj_mean - bg_mean) / bg_mean if bg_mean != 0 else float('inf')
            
        elif method == 'michelson':
            # Контраст Майкельсона: (I_max - I_min) / (I_max + I_min)
            i_max = max(obj_mean, bg_mean)
            i_min = min(obj_mean, bg_mean)
            contrast = (i_max - i_min) / (i_max + i_min) if (i_max + i_min) != 0 else 0
            
        elif method == 'rms':
            # RMS контраст
            combined_data = np.concatenate([object_data.flatten(), background_data.flatten()])
            mean_combined = np.mean(combined_data)
            contrast = np.sqrt(np.mean((combined_data - mean_combined)**2))
            
        else:
            raise ValueError(f"Неизвестный метод расчета контраста: {method}")
        
        return float(contrast)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете контраста: {str(e)}")
        return float('nan')

def calculate_all_traditional_metrics(image: np.ndarray, 
                                    signal_roi: Tuple[int, int, int, int],
                                    background_roi: Tuple[int, int, int, int],
                                    pixel_size: float = 1.0) -> Dict[str, Union[float, Dict]]:
    """
    Вычисляет все традиционные метрики качества изображения
    
    Args:
        image: 2D массив изображения
        signal_roi: ROI для сигнала
        background_roi: ROI для фона
        pixel_size: Размер пикселя в мм
        
    Returns:
        Dict: Словарь со всеми метриками
    """
    try:
        metrics = {}
        
        # Основные метрики
        metrics['noise'] = calculate_noise(image, background_roi)
        metrics['cnr'] = calculate_cnr(image, signal_roi, background_roi)
        metrics['snr'] = calculate_snr(image, signal_roi)
        
        # Контраст
        metrics['contrast_weber'] = calculate_contrast(image, signal_roi, background_roi, 'weber')
        metrics['contrast_michelson'] = calculate_contrast(image, signal_roi, background_roi, 'michelson')
        
        # Однородность
        metrics['uniformity_cv'] = calculate_uniformity(image, background_roi, 'coefficient_variation')
        metrics['uniformity_integral'] = calculate_uniformity(image, background_roi, 'integral_uniformity')
        
        # Детальная статистика для обеих ROI
        metrics['signal_statistics'] = calculate_roi_statistics(image, signal_roi)
        metrics['background_statistics'] = calculate_roi_statistics(image, background_roi)
        
        # Конвертация площадей в мм²
        if 'signal_statistics' in metrics and 'area_mm2' in metrics['signal_statistics']:
            metrics['signal_statistics']['area_mm2'] *= (pixel_size ** 2)
        if 'background_statistics' in metrics and 'area_mm2' in metrics['background_statistics']:
            metrics['background_statistics']['area_mm2'] *= (pixel_size ** 2)
        
        # Производные метрики
        if not np.isnan(metrics['noise']) and metrics['noise'] > 0:
            metrics['signal_to_noise_dB'] = 20 * np.log10(abs(metrics['signal_statistics']['mean']) / metrics['noise'])
        else:
            metrics['signal_to_noise_dB'] = float('nan')
        
        # Добавляем метаинформацию
        metrics['pixel_size_mm'] = pixel_size
        metrics['signal_roi'] = signal_roi
        metrics['background_roi'] = background_roi
        
        return metrics
        
    except Exception as e:
        logger.error(f"Ошибка при расчете традиционных метрик: {str(e)}")
        return {'error': str(e)}
