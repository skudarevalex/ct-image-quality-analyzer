"""
Модуль для расчета функций передачи КТ-изображений:
- MTF (функция передачи модуляции)
- TTF (функция передачи задачи)
"""

import numpy as np
from scipy import signal
from scipy.interpolate import interp1d

from src.data.loaders import extract_roi


def calculate_mtf_edge(image, edge_roi_coords, pixel_size_mm=1.0, edge_angle=0):
    """
    Рассчитывает функцию передачи модуляции (MTF) с использованием метода края.
    
    Args:
        image: Изображение
        edge_roi_coords: Координаты ROI с краем в формате (x, y, width, height)
        pixel_size_mm: Размер пикселя в мм
        edge_angle: Угол края в градусах (0 - вертикальный край)
    
    Returns:
        Частоты, значения MTF, MTF 50%, MTF 10%
    """
    roi = extract_roi(image, edge_roi_coords)
    
    # Если угол не указан, попытаемся определить его
    if edge_angle is None:
        # Можно добавить автоматическое определение угла края
        # Для простоты сейчас используем 0 градусов (вертикальный край)
        edge_angle = 0
    
    # Для вертикального края
    if abs(edge_angle) < 1:
        # Усреднение по строкам для уменьшения шума
        edge_profile = np.mean(roi, axis=0)
        
        # Определение расположения края (максимум производной)
        edge_derivative = np.diff(edge_profile)
        edge_location = np.argmax(np.abs(edge_derivative))
        
        # Определение LSF (функции размытия линии) как производной ESF
        lsf = edge_derivative
    else:
        # Для наклонного края нужно использовать более сложный алгоритм
        # Для простоты предположим вертикальный край
        edge_profile = np.mean(roi, axis=0)
        edge_derivative = np.diff(edge_profile)
        edge_location = np.argmax(np.abs(edge_derivative))
        lsf = edge_derivative
    
    # Нормализация LSF
    lsf = lsf / np.sum(lsf)
    
    # Расчет MTF как модуля Фурье-преобразования от LSF
    mtf = np.abs(np.fft.fft(lsf))
    mtf = mtf[:len(mtf)//2]  # Берем только положительные частоты
    mtf = mtf / mtf[0]  # Нормализация так, чтобы MTF(0) = 1
    
    # Расчет частот
    freq = np.fft.fftfreq(len(lsf), pixel_size_mm)[:len(mtf)]
    
    # Интерполяция для нахождения MTF50 и MTF10
    mtf_interp = interp1d(mtf, freq, bounds_error=False, fill_value='extrapolate')
    
    mtf50 = mtf_interp(0.5) if 0.5 <= np.max(mtf) else None
    mtf10 = mtf_interp(0.1) if 0.1 <= np.max(mtf) else None
    
    return freq, mtf, mtf50, mtf10

def calculate_mtf_wire(image, wire_roi, pixel_size_mm=0.5):
    """
    Рассчитывает MTF по проволоке (point/line spread function) в Physics Layer
    
    Args:
        image: Numpy массив с изображением
        wire_roi: Кортеж (x, y, width, height) с координатами ROI вокруг проволоки
        pixel_size_mm: Размер пикселя в мм
        
    Returns:
        Словарь с результатами:
            'mtf': Функция передачи модуляции,
            'spatial_freq': Соответствующие значения пространственной частоты,
            'mtf50': Частота при MTF=50%,
            'mtf10': Частота при MTF=10%
    """
    import numpy as np
    from scipy.interpolate import interp1d
    
    # Извлекаем ROI вокруг проволоки
    x, y, w, h = wire_roi
    roi_data = image[y:y+h, x:x+w]
    
    # Находим центр проволоки (минимум или максимум в зависимости от типа проволоки)
    is_dark_wire = np.mean(roi_data) < np.mean(image)
    
    if is_dark_wire:
        # Темная проволока на светлом фоне
        y_center, x_center = np.unravel_index(np.argmin(roi_data), roi_data.shape)
    else:
        # Светлая проволока на темном фоне
        y_center, x_center = np.unravel_index(np.argmax(roi_data), roi_data.shape)
    
    # Координаты центра проволоки в глобальной системе координат
    x_center_global = x + x_center
    y_center_global = y + y_center
    
    # Извлекаем горизонтальный и вертикальный профили
    size = min(w, h) // 2
    
    # Горизонтальный профиль
    x_start = max(0, x_center_global - size)
    x_end = min(image.shape[1], x_center_global + size + 1)
    horizontal_profile = image[y_center_global, x_start:x_end]
    
    # Вертикальный профиль
    y_start = max(0, y_center_global - size)
    y_end = min(image.shape[0], y_center_global + size + 1)
    vertical_profile = image[y_start:y_end, x_center_global]
    
    # Выбираем профиль с большей амплитудой 
    h_amplitude = np.max(horizontal_profile) - np.min(horizontal_profile)
    v_amplitude = np.max(vertical_profile) - np.min(vertical_profile)
    
    profile = horizontal_profile if h_amplitude > v_amplitude else vertical_profile
    
    # Вычитаем базовую линию (среднее значение крайних точек)
    baseline = (profile[0] + profile[-1]) / 2
    corrected_profile = profile - baseline
    
    # Применяем преобразование Фурье для получения MTF
    fft_result = np.abs(np.fft.fft(corrected_profile))
    
    # Нормализуем результат
    fft_result = fft_result / fft_result[0]
    
    # Рассчитываем частоты
    n = len(profile)
    d = pixel_size_mm  # Размер пикселя в мм
    freq = np.fft.fftfreq(n, d)
    
    # Берем только положительные частоты до nyquist
    nyquist_index = n // 2
    mtf = fft_result[:nyquist_index]
    spatial_freq = freq[:nyquist_index]
    
    # Преобразуем в line pairs / cm
    spatial_freq = spatial_freq * 10  # переводим из 1/мм в пары линий/см
    
    # Находим MTF50 и MTF10
    # Проверяем, что MTF достаточно убывает
    if np.any(mtf < 0.1):
        valid_idx = np.argwhere(mtf < 0.1)[0][0]
    else:
        valid_idx = len(mtf) - 1
    
    mtf_valid = mtf[:valid_idx]
    freq_valid = spatial_freq[:valid_idx]
    
    if len(mtf_valid) >= 3:
        # Интерполяция для точного нахождения MTF50 и MTF10
        interp_func = interp1d(mtf_valid[::-1], freq_valid[::-1], bounds_error=False, fill_value="extrapolate")
        mtf50 = float(interp_func(0.5))
        mtf10 = float(interp_func(0.1))
    else:
        mtf50 = None
        mtf10 = None
    
    return {
        'mtf': mtf,
        'spatial_freq': spatial_freq,
        'mtf50': mtf50,
        'mtf10': mtf10
    }


def calculate_ttf(image, insert_roi_coords, background_roi_coords, pixel_size_mm=1.0):
    """
    Рассчитывает функцию передачи задачи (TTF).
    
    Args:
        image: Изображение
        insert_roi_coords: Координаты ROI с вставкой в формате (x, y, width, height)
        background_roi_coords: Координаты ROI фона в формате (x, y, width, height)
        pixel_size_mm: Размер пикселя в мм
    
    Returns:
        Частоты, значения TTF, TTF 50%, TTF 10%
    """
    # Для расчета TTF используем метод края, но с учетом особенностей вставки
    insert_roi = extract_roi(image, insert_roi_coords)
    background_roi = extract_roi(image, background_roi_coords)
    
    # Вычисление эффективного контраста между вставкой и фоном
    insert_mean = np.mean(insert_roi)
    background_mean = np.mean(background_roi)
    contrast = abs(insert_mean - background_mean)
    
    # Поиск границы вставки
    # Для простоты рассмотрим центральный профиль через вставку
    center_row = insert_roi.shape[0] // 2
    profile = insert_roi[center_row, :]
    
    # Обнаружение краев вставки
    edges = signal.find_peaks(np.abs(np.diff(profile)), height=contrast*0.1)[0]
    
    if len(edges) >= 2:
        # Используем первый и последний найденный край
        left_edge = edges[0]
        right_edge = edges[-1]
        
        # Расчет MTF для каждого края и усреднение
        left_edge_roi = (insert_roi_coords[0] + left_edge - 10, insert_roi_coords[1], 20, insert_roi_coords[3])
        right_edge_roi = (insert_roi_coords[0] + right_edge - 10, insert_roi_coords[1], 20, insert_roi_coords[3])
        
        freq1, mtf1, _, _ = calculate_mtf_edge(image, left_edge_roi, pixel_size_mm)
        freq2, mtf2, _, _ = calculate_mtf_edge(image, right_edge_roi, pixel_size_mm)
        
        # Усреднение MTF
        common_length = min(len(freq1), len(freq2))
        freq = freq1[:common_length]
        ttf = (mtf1[:common_length] + mtf2[:common_length]) / 2
    else:
        # Если края не обнаружены четко, используем всю ROI
        # Усреднение по строкам для уменьшения шума
        avg_profile = np.mean(insert_roi, axis=0)
        
        # Производная для получения LSF
        lsf = np.abs(np.diff(avg_profile))
        lsf = lsf / np.sum(lsf)  # Нормализация
        
        # Расчет TTF как модуля Фурье-преобразования от LSF
        ttf = np.abs(np.fft.fft(lsf))
        ttf = ttf[:len(ttf)//2]  # Только положительные частоты
        ttf = ttf / ttf[0] if ttf[0] > 0 else ttf  # Нормализация
        
        # Расчет частот
        freq = np.fft.fftfreq(len(lsf), pixel_size_mm)[:len(ttf)]
    
    # Интерполяция для нахождения TTF50 и TTF10
    # Обратная интерполяция: частота по значению TTF
    if len(freq) == len(ttf) and len(freq) > 0:
        sorted_indices = np.argsort(ttf)[::-1]  # Сортировка по убыванию TTF
        sorted_ttf = ttf[sorted_indices]
        sorted_freq = freq[sorted_indices]
        
        # Удаление дубликатов TTF для корректной интерполяции
        unique_ttf = []
        unique_freq = []
        for i in range(len(sorted_ttf)):
            if i == 0 or sorted_ttf[i] != sorted_ttf[i-1]:
                unique_ttf.append(sorted_ttf[i])
                unique_freq.append(sorted_freq[i])
        
        if len(unique_ttf) > 1:
            ttf_interp = interp1d(unique_ttf, unique_freq, bounds_error=False, fill_value='extrapolate')
            
            ttf50 = ttf_interp(0.5) if 0.5 <= np.max(unique_ttf) else None
            ttf10 = ttf_interp(0.1) if 0.1 <= np.max(unique_ttf) else None
        else:
            ttf50 = None
            ttf10 = None
    else:
        ttf50 = None
        ttf10 = None
    
    return freq, ttf, ttf50, ttf10
