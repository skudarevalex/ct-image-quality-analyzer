"""
Модуль для расчета шумовых характеристик КТ-изображений:
- NPS (шумовой спектр мощности)
- Средняя пространственная частота шума (f_av)
- Пиковая пространственная частота шума
"""

import numpy as np
from src.data.loaders import extract_roi


def calculate_nps(image, roi_coords, pixel_size_mm=1.0):
    """
    Рассчитывает шумовой спектр мощности (NPS).
    
    Args:
        image: Изображение
        roi_coords: Координаты ROI в формате (x, y, width, height)
        pixel_size_mm: Размер пикселя в мм
    
    Returns:
        2D NPS, радиальный NPS, частоты, средняя пространственная частота (f_av), пиковая частота
    """
    roi = extract_roi(image, roi_coords)
    
    # Вычитание тренда (полиномиальная аппроксимация 2-го порядка)
    y, x = np.mgrid[:roi.shape[0], :roi.shape[1]]
    xy = np.column_stack((x.ravel(), y.ravel()))
    z = roi.ravel()
    
    # Построение полиномиальной модели
    A = np.column_stack([np.ones(len(xy)), xy, xy**2])
    C, _, _, _ = np.linalg.lstsq(A, z, rcond=None)
    
    # Вычитание тренда
    xx, yy = np.meshgrid(np.arange(roi.shape[1]), np.arange(roi.shape[0]))
    trend = C[0] + C[1]*xx + C[2]*yy + C[3]*(xx**2) + C[4]*(xy[:, 0]*xy[:, 1]).reshape(roi.shape) + C[5]*(yy**2)
    detrended_roi = roi - trend
    
    # Расчет 2D NPS
    fft_result = np.abs(np.fft.fft2(detrended_roi))**2
    fft_result = np.fft.fftshift(fft_result)
    
    # Нормализация
    n_pixels = roi.shape[0] * roi.shape[1]
    norm_factor = pixel_size_mm**2 / n_pixels
    nps_2d = fft_result * norm_factor
    
    # Расчет частот
    freq_y = np.fft.fftshift(np.fft.fftfreq(roi.shape[0], pixel_size_mm))
    freq_x = np.fft.fftshift(np.fft.fftfreq(roi.shape[1], pixel_size_mm))
    
    # Расчет радиального NPS
    y_grid, x_grid = np.meshgrid(freq_y, freq_x, indexing='ij')
    r_grid = np.sqrt(x_grid**2 + y_grid**2)
    
    # Создание радиальных бинов
    max_freq = min(np.max(freq_x), np.max(freq_y))
    r_bins = np.linspace(0, max_freq, 100)
    r_vals = (r_bins[:-1] + r_bins[1:]) / 2
    
    radial_nps = np.zeros_like(r_vals)
    
    # Усреднение по радиальным бинам
    for i in range(len(r_vals)):
        mask = (r_grid >= r_bins[i]) & (r_grid < r_bins[i+1])
        if np.any(mask):
            radial_nps[i] = np.mean(nps_2d[mask])
    
    # Расчет средней пространственной частоты
    total_power = np.sum(radial_nps)
    if total_power > 0:
        f_av = np.sum(radial_nps * r_vals) / total_power
    else:
        f_av = 0
    
    # Определение пиковой частоты
    peak_freq = r_vals[np.argmax(radial_nps)]
    
    return nps_2d, radial_nps, r_vals, f_av, peak_freq
