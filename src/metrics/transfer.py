"""
Модуль для расчета функций передачи (MTF, TTF) для анализа качества КТ изображений
Включает методы расчета по краю и по проволоке
"""

import numpy as np
import logging
from typing import Tuple, Optional, Dict, Union
from scipy import ndimage, optimize, signal
from skimage import filters, feature
import warnings

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=RuntimeWarning)

def calculate_mtf_edge(image: np.ndarray, edge_roi: Tuple[int, int, int, int],
                      pixel_size: float = 1.0, oversampling_factor: int = 4,
                      edge_threshold: float = 0.1) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Вычисляет MTF по краю в изображении
    
    Args:
        image: 2D массив изображения
        edge_roi: ROI содержащий край (x, y, width, height)
        pixel_size: Размер пикселя в мм
        oversampling_factor: Фактор передискретизации
        edge_threshold: Порог для детекции края
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Массивы частот и MTF значений
    """
    try:
        x, y, w, h = edge_roi
        
        # Валидация ROI
        if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            logger.error(f"ROI {edge_roi} выходит за границы изображения")
            return None, None
        
        # Извлечение ROI
        roi_image = image[y:y+h, x:x+w]
        
        # Поиск края
        edge_data = find_edge_in_roi(roi_image, edge_threshold)
        if edge_data is None:
            logger.error("Не удалось найти край в ROI")
            return None, None
        
        esf_data, edge_angle = edge_data
        
        # Создание LSF (Line Spread Function) как производной ESF
        lsf = np.gradient(esf_data)
        
        # Центрирование LSF
        peak_idx = np.argmax(np.abs(lsf))
        center_offset = len(lsf) // 2 - peak_idx
        if abs(center_offset) < len(lsf) // 4:  # Сдвигаем только если смещение разумное
            lsf = np.roll(lsf, center_offset)
        
        # Передискретизация LSF
        lsf_oversampled = oversample_data(lsf, oversampling_factor)
        
        # Оконная функция для уменьшения артефактов ДПФ
        window = signal.windows.hann(len(lsf_oversampled))
        lsf_windowed = lsf_oversampled * window
        
        # Расчет MTF через ДПФ
        mtf_complex = np.fft.fft(lsf_windowed)
        mtf = np.abs(mtf_complex)
        
        # Нормализация MTF
        if mtf[0] > 0:
            mtf = mtf / mtf[0]
        
        # Создание массива частот
        n_points = len(mtf) // 2  # Только положительные частоты
        frequencies = np.fft.fftfreq(len(mtf), d=pixel_size/oversampling_factor)[:n_points]
        frequencies = frequencies * 10  # Конвертация в lp/cm
        mtf = mtf[:n_points]
        
        return frequencies, mtf
        
    except Exception as e:
        logger.error(f"Ошибка при расчете MTF по краю: {str(e)}")
        return None, None

def calculate_mtf_wire(image: np.ndarray, wire_roi: Tuple[int, int, int, int],
                      pixel_size: float = 1.0, profile_width: int = 20) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Вычисляет MTF по проволоке в изображении
    
    Args:
        image: 2D массив изображения
        wire_roi: ROI содержащий проволоку (x, y, width, height)
        pixel_size: Размер пикселя в мм
        profile_width: Ширина профиля для извлечения сигнала
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Массивы частот и MTF значений
    """
    try:
        x, y, w, h = wire_roi
        
        # Валидация ROI
        if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            logger.error(f"ROI {wire_roi} выходит за границы изображения")
            return None, None
        
        # Извлечение ROI
        roi_image = image[y:y+h, x:x+w]
        
        # Поиск проволоки в ROI
        wire_data = find_wire_in_roi(roi_image)
        if wire_data is None:
            logger.error("Не удалось найти проволоку в ROI")
            return None, None
        
        wire_center, wire_angle = wire_data
        
        # Извлечение профиля перпендикулярно проволоке
        profile = extract_wire_profile(roi_image, wire_center, wire_angle, profile_width)
        if profile is None:
            logger.error("Не удалось извлечь профиль проволоки")
            return None, None
        
        # Поиск края в профиле
        edge_position = find_edge_in_profile(profile)
        if edge_position is None:
            logger.error("Не удалось найти край в профиле проволоки")
            return None, None
        
        # Создание ESF из профиля
        esf = create_esf_from_profile(profile, edge_position)
        
        # Создание LSF как производной ESF
        lsf = -np.gradient(esf)  # Отрицательная производная для проволоки
        
        # Нормализация и центрирование LSF
        lsf = normalize_lsf(lsf)
        
        # Расчет MTF
        frequencies, mtf = calculate_mtf_from_lsf(lsf, pixel_size)
        
        return frequencies, mtf
        
    except Exception as e:
        logger.error(f"Ошибка при расчете MTF по проволоке: {str(e)}")
        return None, None

def find_edge_in_roi(roi_image: np.ndarray, threshold: float = 0.1) -> Optional[Tuple[np.ndarray, float]]:
    """
    Находит край в ROI и создает ESF
    """
    try:
        # Детектор краев Canny
        edges = feature.canny(roi_image, sigma=1.0)
        
        # Поиск доминирующего направления края
        edge_coords = np.where(edges)
        if len(edge_coords[0]) == 0:
            return None
        
        # Аппроксимация края прямой линией
        y_coords, x_coords = edge_coords
        if len(x_coords) < 10:
            return None
        
        # Линейная регрессия для определения угла края
        try:
            coeffs = np.polyfit(x_coords, y_coords, 1)
            edge_angle = np.arctan(coeffs[0]) * 180 / np.pi
        except:
            edge_angle = 0
        
        # Создание ESF перпендикулярно краю
        if abs(edge_angle) < 45:  # Горизонтальный край
            esf = np.mean(roi_image, axis=0)
        else:  # Вертикальный край
            esf = np.mean(roi_image, axis=1)
        
        # Нормализация ESF
        esf = (esf - np.min(esf)) / (np.max(esf) - np.min(esf))
        
        return esf, edge_angle
        
    except Exception as e:
        logger.error(f"Ошибка при поиске края: {str(e)}")
        return None

def find_wire_in_roi(roi_image: np.ndarray, threshold_factor: float = 2.0) -> Optional[Tuple[Tuple[float, float], float]]:
    """
    Находит проволоку в ROI и определяет ее центр и ориентацию
    """
    try:
        # Бинаризация для поиска проволоки (высококонтрастный объект)
        threshold = np.mean(roi_image) + threshold_factor * np.std(roi_image)
        binary_mask = roi_image > threshold
        
        # Поиск связанных компонентов
        labeled, num_features = ndimage.label(binary_mask)
        
        if num_features == 0:
            return None
        
        # Поиск самого длинного объекта (проволока)
        best_component = None
        best_length = 0
        
        for i in range(1, num_features + 1):
            component_mask = labeled == i
            coords = np.where(component_mask)
            
            if len(coords[0]) > 0:
                # Вычисление длины компонента
                y_coords, x_coords = coords
                length = np.sqrt((np.max(x_coords) - np.min(x_coords))**2 + 
                               (np.max(y_coords) - np.min(y_coords))**2)
                
                if length > best_length:
                    best_length = length
                    best_component = component_mask
        
        if best_component is None:
            return None
        
        # Определение центра и ориентации проволоки
        coords = np.where(best_component)
        y_coords, x_coords = coords
        
        # Центр масс
        center_x = np.mean(x_coords)
        center_y = np.mean(y_coords)
        
        # Ориентация через PCA
        points = np.column_stack([x_coords, y_coords])
        centered_points = points - np.mean(points, axis=0)
        
        cov_matrix = np.cov(centered_points.T)
        eigenvals, eigenvecs = np.linalg.eig(cov_matrix)
        
        # Главная ось (направление проволоки)
        main_eigenvec = eigenvecs[:, np.argmax(eigenvals)]
        wire_angle = np.arctan2(main_eigenvec[1], main_eigenvec[0]) * 180 / np.pi
        
        return (center_x, center_y), wire_angle
        
    except Exception as e:
        logger.error(f"Ошибка при поиске проволоки: {str(e)}")
        return None

def extract_wire_profile(roi_image: np.ndarray, wire_center: Tuple[float, float], 
                        wire_angle: float, profile_width: int) -> Optional[np.ndarray]:
    """
    Извлекает профиль сигнала перпендикулярно проволоке
    """
    try:
        center_x, center_y = wire_center
        
        # Угол перпендикулярно проволоке
        perp_angle = wire_angle + 90
        perp_angle_rad = np.radians(perp_angle)
        
        # Извлечение профиля
        profile_values = []
        for i in range(-profile_width//2, profile_width//2):
            x = int(center_x + i * np.cos(perp_angle_rad))
            y = int(center_y + i * np.sin(perp_angle_rad))
            
            if 0 <= x < roi_image.shape[1] and 0 <= y < roi_image.shape[0]:
                profile_values.append(roi_image[y, x])
        
        return np.array(profile_values) if len(profile_values) > 0 else None
        
    except Exception as e:
        logger.error(f"Ошибка при извлечении профиля: {str(e)}")
        return None

def find_edge_in_profile(profile: np.ndarray) -> Optional[int]:
    """
    Находит позицию края в профиле
    """
    try:
        # Поиск максимального градиента
        gradient = np.abs(np.gradient(profile))
        edge_position = np.argmax(gradient)
        
        # Проверка качества края
        if gradient[edge_position] > np.std(gradient):
            return edge_position
        else:
            return None
            
    except Exception as e:
        logger.error(f"Ошибка при поиске края в профиле: {str(e)}")
        return None

def create_esf_from_profile(profile: np.ndarray, edge_position: int) -> np.ndarray:
    """
    Создает ESF из профиля проволоки
    """
    try:
        # Центрирование профиля относительно края
        center_offset = len(profile) // 2 - edge_position
        if abs(center_offset) < len(profile) // 4:
            centered_profile = np.roll(profile, center_offset)
        else:
            centered_profile = profile
        
        # Нормализация
        esf = (centered_profile - np.min(centered_profile)) / (np.max(centered_profile) - np.min(centered_profile))
        
        return esf
        
    except Exception as e:
        logger.error(f"Ошибка при создании ESF: {str(e)}")
        return profile

def normalize_lsf(lsf: np.ndarray) -> np.ndarray:
    """
    Нормализует и центрирует LSF
    """
    try:
        # Центрирование LSF
        peak_idx = np.argmax(np.abs(lsf))
        center_idx = len(lsf) // 2
        
        if abs(peak_idx - center_idx) < len(lsf) // 4:
            lsf_centered = np.roll(lsf, center_idx - peak_idx)
        else:
            lsf_centered = lsf
        
        # Нормализация (площадь под кривой = 1)
        integral = np.trapz(np.abs(lsf_centered))
        if integral > 0:
            lsf_normalized = lsf_centered / integral
        else:
            lsf_normalized = lsf_centered
        
        return lsf_normalized
        
    except Exception as e:
        logger.error(f"Ошибка при нормализации LSF: {str(e)}")
        return lsf

def calculate_mtf_from_lsf(lsf: np.ndarray, pixel_size: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Вычисляет MTF из LSF
    """
    try:
        # Дополнение нулями для улучшения разрешения по частоте
        padded_length = max(512, len(lsf) * 4)
        lsf_padded = np.pad(lsf, (0, padded_length - len(lsf)), mode='constant', constant_values=0)
        
        # Применение оконной функции
        window = signal.windows.hann(len(lsf_padded))
        lsf_windowed = lsf_padded * window
        
        # ДПФ для получения MTF
        mtf_complex = np.fft.fft(lsf_windowed)
        mtf = np.abs(mtf_complex)
        
        # Нормализация
        if mtf[0] > 0:
            mtf = mtf / mtf[0]
        
        # Частоты
        n_points = len(mtf) // 2
        frequencies = np.fft.fftfreq(len(mtf), d=pixel_size)[:n_points]
        frequencies = frequencies * 10  # Конвертация в lp/cm
        mtf = mtf[:n_points]
        
        return frequencies, mtf
        
    except Exception as e:
        logger.error(f"Ошибка при расчете MTF из LSF: {str(e)}")
        return np.array([]), np.array([])

def oversample_data(data: np.ndarray, factor: int) -> np.ndarray:
    """
    Передискретизация данных
    """
    try:
        from scipy.interpolate import interp1d
        
        x_original = np.arange(len(data))
        x_new = np.linspace(0, len(data)-1, len(data) * factor)
        
        interp_func = interp1d(x_original, data, kind='cubic', fill_value='extrapolate')
        oversampled_data = interp_func(x_new)
        
        return oversampled_data
        
    except Exception as e:
        logger.error(f"Ошибка при передискретизации: {str(e)}")
        return data

def calculate_mtf_metrics(frequencies: np.ndarray, mtf: np.ndarray) -> Dict[str, float]:
    """
    Вычисляет основные метрики MTF (MTF50, MTF10, etc.)
    """
    try:
        metrics = {}
        
        # MTF50 - частота, при которой MTF = 0.5
        mtf50_idx = np.where(mtf <= 0.5)[0]
        if len(mtf50_idx) > 0:
            if mtf50_idx[0] > 0:
                # Интерполяция для более точного значения
                idx = mtf50_idx[0]
                x1, x2 = frequencies[idx-1], frequencies[idx]
                y1, y2 = mtf[idx-1], mtf[idx]
                metrics['mtf50'] = x1 + (0.5 - y1) * (x2 - x1) / (y2 - y1)
            else:
                metrics['mtf50'] = frequencies[mtf50_idx[0]]
        else:
            metrics['mtf50'] = float('nan')
        
        # MTF10 - частота, при которой MTF = 0.1
        mtf10_idx = np.where(mtf <= 0.1)[0]
        if len(mtf10_idx) > 0:
            if mtf10_idx[0] > 0:
                idx = mtf10_idx[0]
                x1, x2 = frequencies[idx-1], frequencies[idx]
                y1, y2 = mtf[idx-1], mtf[idx]
                metrics['mtf10'] = x1 + (0.1 - y1) * (x2 - x1) / (y2 - y1)
            else:
                metrics['mtf10'] = frequencies[mtf10_idx[0]]
        else:
            metrics['mtf10'] = float('nan')
        
        # MTF20 - частота, при которой MTF = 0.2
        mtf20_idx = np.where(mtf <= 0.2)[0]
        if len(mtf20_idx) > 0:
            if mtf20_idx[0] > 0:
                idx = mtf20_idx[0]
                x1, x2 = frequencies[idx-1], frequencies[idx]
                y1, y2 = mtf[idx-1], mtf[idx]
                metrics['mtf20'] = x1 + (0.2 - y1) * (x2 - x1) / (y2 - y1)
            else:
                metrics['mtf20'] = frequencies[mtf20_idx[0]]
        else:
            metrics['mtf20'] = float('nan')
        
        # Площадь под кривой MTF
        metrics['mtf_area'] = float(np.trapz(mtf, frequencies))
        
        # Эффективная разрешающая способность (частота, при которой MTF = 1/e ≈ 0.37)
        mtf_1e_idx = np.where(mtf <= 1/np.e)[0]
        if len(mtf_1e_idx) > 0:
            metrics['effective_resolution'] = frequencies[mtf_1e_idx[0]]
        else:
            metrics['effective_resolution'] = float('nan')
        
        return metrics
        
    except Exception as e:
        logger.error(f"Ошибка при расчете метрик MTF: {str(e)}")
        return {}

def calculate_ttf(image: np.ndarray, background_roi: Tuple[int, int, int, int],
                 task_function: str = 'disk', contrast: float = 50.0,
                 pixel_size: float = 1.0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Вычисляет Task Transfer Function (TTF) для специфической задачи
    
    Args:
        image: 2D массив изображения
        background_roi: ROI фона для оценки шума
        task_function: Тип задачи ('disk', 'square', 'bar')
        contrast: Контраст объекта в HU
        pixel_size: Размер пикселя в мм
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Массивы частот и TTF значений
    """
    try:
        # Расчет шума в фоновом ROI
        x, y, w, h = background_roi
        background_data = image[y:y+h, x:x+w]
        noise_std = np.std(background_data, ddof=1)
        
        if noise_std == 0:
            logger.error("Нулевой шум в фоновом ROI")
            return None, None
        
        # Создание задачной функции
        task_freq_response = create_task_function(task_function, contrast, pixel_size)
        
        if task_freq_response is None:
            logger.error(f"Не удалось создать задачную функцию: {task_function}")
            return None, None
        
        frequencies, task_response = task_freq_response
        
        # Расчет TTF как отношение задачной функции к шуму
        ttf = task_response / noise_std
        
        return frequencies, ttf
        
    except Exception as e:
        logger.error(f"Ошибка при расчете TTF: {str(e)}")
        return None, None

def create_task_function(task_type: str, contrast: float, pixel_size: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Создает задачную функцию для TTF
    """
    try:
        # Создание массива частот
        max_freq = 10.0  # lp/cm
        frequencies = np.linspace(0, max_freq, 256)
        
        if task_type == 'disk':
            # Круглый объект (функция Бесселя первого рода)
            from scipy.special import j1
            # Нормализованный радиус в пространственных частотах
            normalized_freq = frequencies * pixel_size / 10  # Нормализация
            task_response = contrast * 2 * j1(np.pi * normalized_freq) / (np.pi * normalized_freq)
            task_response[0] = contrast  # Устранение деления на ноль
            
        elif task_type == 'square':
            # Квадратный объект (синк-функция)
            normalized_freq = frequencies * pixel_size / 10
            task_response = contrast * np.sinc(normalized_freq)
            
        elif task_type == 'bar':
            # Прямоугольная полоса
            normalized_freq = frequencies * pixel_size / 10
            task_response = contrast * np.sinc(normalized_freq) * np.cos(np.pi * normalized_freq)
            
        else:
            logger.error(f"Неизвестный тип задачной функции: {task_type}")
            return None
        
        # Применение абсолютного значения
        task_response = np.abs(task_response)
        
        return frequencies, task_response
        
    except Exception as e:
        logger.error(f"Ошибка при создании задачной функции: {str(e)}")
        return None
