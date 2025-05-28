"""
Модуль для расчета структурных метрик качества КТ-изображений:
- SSIM (индекс структурного сходства)
- MS-SSIM (многомасштабный SSIM)
- RMSE (среднеквадратичная ошибка)
"""

import numpy as np
import torch
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import mean_squared_error as mse
from pytorch_msssim import ms_ssim

from src.data.loaders import extract_roi


def calculate_rmse(reference_image, test_image, roi_coords=None):
    """
    Рассчитывает среднеквадратичную ошибку (RMSE) между референсным и тестируемым изображениями.
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестируемое изображение
        roi_coords: Координаты ROI в формате (x, y, width, height), если None - используется все изображение
    
    Returns:
        Значение RMSE
    """
    if roi_coords:
        ref_roi = extract_roi(reference_image, roi_coords)
        test_roi = extract_roi(test_image, roi_coords)
    else:
        ref_roi = reference_image
        test_roi = test_image
    
    # Проверка, что изображения имеют одинаковый размер
    if ref_roi.shape != test_roi.shape:
        raise ValueError("Референсное и тестируемое изображения должны иметь одинаковый размер")
    
    # Расчет RMSE
    rmse_value = np.sqrt(mse(ref_roi, test_roi))
    return rmse_value


def calculate_ssim_index(reference_image, test_image, roi_coords=None, win_size=7):
    """
    Рассчитывает индекс структурного сходства (SSIM) между референсным и тестируемым изображениями.
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестируемое изображение
        roi_coords: Координаты ROI в формате (x, y, width, height), если None - используется все изображение
        win_size: Размер окна для расчета SSIM
    
    Returns:
        Значение SSIM
    """
    if roi_coords:
        ref_roi = extract_roi(reference_image, roi_coords)
        test_roi = extract_roi(test_image, roi_coords)
    else:
        ref_roi = reference_image
        test_roi = test_image
    
    # Проверка, что изображения имеют одинаковый размер
    if ref_roi.shape != test_roi.shape:
        raise ValueError("Референсное и тестируемое изображения должны иметь одинаковый размер")
    
    # Расчет SSIM
    data_range = np.max([np.max(ref_roi), np.max(test_roi)]) - np.min([np.min(ref_roi), np.min(test_roi)])
    ssim_value = ssim(ref_roi, test_roi, data_range=data_range, win_size=win_size)
    
    return ssim_value


def calculate_ms_ssim_index(reference_image, test_image, roi_coords=None):
    """
    Рассчитывает многомасштабный индекс структурного сходства (MS-SSIM) между референсным и тестируемым изображениями.
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестируемое изображение
        roi_coords: Координаты ROI в формате (x, y, width, height), если None - используется все изображение
    
    Returns:
        Значение MS-SSIM
    """
    if roi_coords:
        ref_roi = extract_roi(reference_image, roi_coords)
        test_roi = extract_roi(test_image, roi_coords)
    else:
        ref_roi = reference_image
        test_roi = test_image
    
    # Проверка, что изображения имеют одинаковый размер
    if ref_roi.shape != test_roi.shape:
        raise ValueError("Референсное и тестируемое изображения должны иметь одинаковый размер")
    
    # Требуется минимальный размер 160x160 для 5 масштабов
    if ref_roi.shape[0] < 160 or ref_roi.shape[1] < 160:
        # Можно использовать меньше масштабов или увеличить изображение
        # Здесь мы выбираем увеличение изображения
        zoom_factor = max(160/ref_roi.shape[0], 160/ref_roi.shape[1])
        ref_roi = ndimage.zoom(ref_roi, zoom_factor, order=3)
        test_roi = ndimage.zoom(test_roi, zoom_factor, order=3)
    
    # PyTorch ms_ssim требует тензоры определенного формата
    # Нормализуем данные до диапазона [0, 1]
    min_val = min(np.min(ref_roi), np.min(test_roi))
    max_val = max(np.max(ref_roi), np.max(test_roi))
    
    if max_val - min_val > 0:
        ref_normalized = (ref_roi - min_val) / (max_val - min_val)
        test_normalized = (test_roi - min_val) / (max_val - min_val)
    else:
        ref_normalized = ref_roi
        test_normalized = test_roi
    
    # Конвертация в тензоры PyTorch
    ref_tensor = torch.from_numpy(ref_normalized).unsqueeze(0).unsqueeze(0).float()
    test_tensor = torch.from_numpy(test_normalized).unsqueeze(0).unsqueeze(0).float()
    
    # Расчет MS-SSIM
    ms_ssim_value = ms_ssim(ref_tensor, test_tensor, data_range=1.0, size_average=True).item()
    
    return ms_ssim_value
