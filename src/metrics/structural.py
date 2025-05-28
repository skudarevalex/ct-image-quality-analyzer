"""
Модуль для расчета структурных метрик качества изображений
Включает SSIM, MS-SSIM, RMSE и другие метрики сходства
"""

import numpy as np
import logging
from typing import Tuple, Dict, Optional, Union
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import mean_squared_error
import warnings

logger = logging.getLogger(__name__)

# Подавляем предупреждения skimage
warnings.filterwarnings("ignore", category=UserWarning, module="skimage")

def calculate_ssim(reference_image: np.ndarray, test_image: np.ndarray, 
                  roi: Optional[Tuple[int, int, int, int]] = None,
                  window_size: int = 11, k1: float = 0.01, k2: float = 0.03,
                  gaussian_weights: bool = True, sigma: float = 1.5) -> float:
    """
    Вычисляет индекс структурного сходства (SSIM)
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестовое изображение
        roi: ROI для анализа (x, y, width, height), если None - используется все изображение
        window_size: Размер окна для SSIM
        k1, k2: Константы для SSIM
        gaussian_weights: Использовать ли гауссовы веса
        sigma: Сигма для гауссового окна
        
    Returns:
        float: Значение SSIM (от -1 до 1, где 1 - идеальное сходство)
    """
    try:
        # Проверка размеров изображений
        if reference_image.shape != test_image.shape:
            logger.error(f"Размеры изображений не совпадают: {reference_image.shape} vs {test_image.shape}")
            return float('nan')
        
        # Извлечение ROI если указано
        if roi is not None:
            x, y, w, h = roi
            
            # Валидация ROI
            if (x < 0 or y < 0 or x + w > reference_image.shape[1] or y + h > reference_image.shape[0]):
                logger.error(f"ROI {roi} выходит за границы изображения {reference_image.shape}")
                return float('nan')
            
            ref_roi = reference_image[y:y+h, x:x+w]
            test_roi = test_image[y:y+h, x:x+w]
        else:
            ref_roi = reference_image
            test_roi = test_image
        
        # Проверка минимального размера для SSIM
        if min(ref_roi.shape) < window_size:
            logger.warning(f"Изображение слишком маленькое для окна размера {window_size}")
            window_size = min(ref_roi.shape) // 2
            if window_size % 2 == 0:  # Окно должно быть нечетным
                window_size -= 1
            if window_size < 3:
                logger.error("Изображение слишком маленькое для расчета SSIM")
                return float('nan')
        
        # Нормализация изображений к диапазону [0, 1] для лучшей стабильности SSIM
        ref_normalized = normalize_for_ssim(ref_roi)
        test_normalized = normalize_for_ssim(test_roi)
        
        # Определение диапазона данных
        data_range = 1.0  # После нормализации диапазон [0, 1]
        
        # Расчет SSIM
        ssim_value = ssim(
            ref_normalized, 
            test_normalized,
            data_range=data_range,
            win_size=window_size,
            K1=k1,
            K2=k2,
            gaussian_weights=gaussian_weights,
            sigma=sigma,
            use_sample_covariance=False
        )
        
        return float(ssim_value)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете SSIM: {str(e)}")
        return float('nan')

def calculate_ms_ssim(reference_image: np.ndarray, test_image: np.ndarray,
                     roi: Optional[Tuple[int, int, int, int]] = None,
                     weights: Optional[list] = None, levels: int = 5) -> float:
    """
    Вычисляет многомасштабный SSIM (MS-SSIM)
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестовое изображение
        roi: ROI для анализа
        weights: Веса для разных уровней
        levels: Количество уровней масштабирования
        
    Returns:
        float: Значение MS-SSIM
    """
    try:
        # Проверим, доступна ли pytorch-msssim
        try:
            import torch
            from pytorch_msssim import ms_ssim
            pytorch_available = True
        except ImportError:
            pytorch_available = False
            logger.warning("pytorch-msssim не установлен, используется упрощенная версия MS-SSIM")
        
        # Проверка размеров изображений
        if reference_image.shape != test_image.shape:
            logger.error(f"Размеры изображений не совпадают: {reference_image.shape} vs {test_image.shape}")
            return float('nan')
        
        # Извлечение ROI если указано
        if roi is not None:
            x, y, w, h = roi
            ref_roi = reference_image[y:y+h, x:x+w]
            test_roi = test_image[y:y+h, x:x+w]
        else:
            ref_roi = reference_image
            test_roi = test_image
        
        if pytorch_available:
            # Используем pytorch-msssim для точного расчета
            return _calculate_ms_ssim_pytorch(ref_roi, test_roi, weights, levels)
        else:
            # Упрощенная версия MS-SSIM
            return _calculate_ms_ssim_simple(ref_roi, test_roi, levels)
            
    except Exception as e:
        logger.error(f"Ошибка при расчете MS-SSIM: {str(e)}")
        return float('nan')

def _calculate_ms_ssim_pytorch(ref_image: np.ndarray, test_image: np.ndarray,
                              weights: Optional[list], levels: int) -> float:
    """Расчет MS-SSIM с использованием pytorch-msssim"""
    try:
        import torch
        from pytorch_msssim import ms_ssim
        
        # Нормализация изображений
        ref_norm = normalize_for_ssim(ref_image)
        test_norm = normalize_for_ssim(test_image)
        
        # Преобразование в тензоры PyTorch (добавляем batch и channel измерения)
        ref_tensor = torch.from_numpy(ref_norm).unsqueeze(0).unsqueeze(0).float()
        test_tensor = torch.from_numpy(test_norm).unsqueeze(0).unsqueeze(0).float()
        
        # Расчет MS-SSIM
        if weights is None:
            # Стандартные веса для 5 уровней
            weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        
        ms_ssim_value = ms_ssim(
            ref_tensor, 
            test_tensor, 
            data_range=1.0,
            size_average=True,
            weights=torch.tensor(weights[:levels])
        )
        
        return float(ms_ssim_value.item())
        
    except Exception as e:
        logger.error(f"Ошибка в pytorch MS-SSIM: {str(e)}")
        return float('nan')

def _calculate_ms_ssim_simple(ref_image: np.ndarray, test_image: np.ndarray, levels: int) -> float:
    """Упрощенная версия MS-SSIM без pytorch"""
    try:
        from scipy.ndimage import gaussian_filter
        
        # Веса по умолчанию для разных уровней
        default_weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        weights = default_weights[:levels]
        
        ms_ssim_components = []
        
        ref_current = normalize_for_ssim(ref_image)
        test_current = normalize_for_ssim(test_image)
        
        for level in range(levels):
            # Расчет SSIM на текущем уровне
            if min(ref_current.shape) >= 11:  # Минимальный размер для SSIM
                ssim_val = calculate_ssim(ref_current, test_current)
                if not np.isnan(ssim_val):
                    ms_ssim_components.append(ssim_val)
                else:
                    ms_ssim_components.append(0.0)
            else:
                ms_ssim_components.append(0.0)
            
            # Даунсэмплинг для следующего уровня (кроме последнего)
            if level < levels - 1:
                # Сглаживание и субдискретизация
                ref_current = gaussian_filter(ref_current, sigma=1.0)[::2, ::2]
                test_current = gaussian_filter(test_current, sigma=1.0)[::2, ::2]
                
                # Проверка минимального размера
                if min(ref_current.shape) < 8:
                    break
        
        # Взвешенное среднее
        if len(ms_ssim_components) > 0:
            weights_used = weights[:len(ms_ssim_components)]
            # Нормализация весов
            weights_sum = sum(weights_used)
            if weights_sum > 0:
                weights_used = [w/weights_sum for w in weights_used]
                ms_ssim_value = sum(w * comp for w, comp in zip(weights_used, ms_ssim_components))
            else:
                ms_ssim_value = np.mean(ms_ssim_components)
        else:
            ms_ssim_value = 0.0
        
        return float(ms_ssim_value)
        
    except Exception as e:
        logger.error(f"Ошибка в упрощенном MS-SSIM: {str(e)}")
        return float('nan')

def calculate_rmse(reference_image: np.ndarray, test_image: np.ndarray,
                  roi: Optional[Tuple[int, int, int, int]] = None) -> float:
    """
    Вычисляет среднеквадратичную ошибку (RMSE)
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестовое изображение
        roi: ROI для анализа
        
    Returns:
        float: Значение RMSE
    """
    try:
        # Проверка размеров изображений
        if reference_image.shape != test_image.shape:
            logger.error(f"Размеры изображений не совпадают: {reference_image.shape} vs {test_image.shape}")
            return float('nan')
        
        # Извлечение ROI если указано
        if roi is not None:
            x, y, w, h = roi
            
            # Валидация ROI
            if (x < 0 or y < 0 or x + w > reference_image.shape[1] or y + h > reference_image.shape[0]):
                logger.error(f"ROI {roi} выходит за границы изображения")
                return float('nan')
            
            ref_roi = reference_image[y:y+h, x:x+w]
            test_roi = test_image[y:y+h, x:x+w]
        else:
            ref_roi = reference_image
            test_roi = test_image
        
        # Расчет MSE и RMSE
        mse = mean_squared_error(ref_roi, test_roi)
        rmse = np.sqrt(mse)
        
        return float(rmse)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете RMSE: {str(e)}")
        return float('nan')

def calculate_mae(reference_image: np.ndarray, test_image: np.ndarray,
                 roi: Optional[Tuple[int, int, int, int]] = None) -> float:
    """
    Вычисляет среднюю абсолютную ошибку (MAE)
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестовое изображение
        roi: ROI для анализа
        
    Returns:
        float: Значение MAE
    """
    try:
        # Проверка размеров изображений
        if reference_image.shape != test_image.shape:
            logger.error(f"Размеры изображений не совпадают")
            return float('nan')
        
        # Извлечение ROI если указано
        if roi is not None:
            x, y, w, h = roi
            ref_roi = reference_image[y:y+h, x:x+w]
            test_roi = test_image[y:y+h, x:x+w]
        else:
            ref_roi = reference_image
            test_roi = test_image
        
        # Расчет MAE
        mae = np.mean(np.abs(ref_roi - test_roi))
        
        return float(mae)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете MAE: {str(e)}")
        return float('nan')

def calculate_psnr(reference_image: np.ndarray, test_image: np.ndarray,
                  roi: Optional[Tuple[int, int, int, int]] = None,
                  data_range: Optional[float] = None) -> float:
    """
    Вычисляет пиковое отношение сигнал/шум (PSNR)
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестовое изображение
        roi: ROI для анализа
        data_range: Диапазон данных (если None, вычисляется автоматически)
        
    Returns:
        float: Значение PSNR в дБ
    """
    try:
        # Расчет MSE
        mse = mean_squared_error(reference_image, test_image) if roi is None else \
              mean_squared_error(reference_image[roi[1]:roi[1]+roi[3], roi[0]:roi[0]+roi[2]],
                               test_image[roi[1]:roi[1]+roi[3], roi[0]:roi[0]+roi[2]])
        
        if mse == 0:
            return float('inf')  # Идентичные изображения
        
        # Определение диапазона данных
        if data_range is None:
            if roi is not None:
                x, y, w, h = roi
                ref_roi = reference_image[y:y+h, x:x+w]
            else:
                ref_roi = reference_image
            data_range = np.max(ref_roi) - np.min(ref_roi)
        
        # Расчет PSNR
        psnr = 10 * np.log10((data_range ** 2) / mse)
        
        return float(psnr)
        
    except Exception as e:
        logger.error(f"Ошибка при расчете PSNR: {str(e)}")
        return float('nan')

def normalize_for_ssim(image: np.ndarray) -> np.ndarray:
    """
    Нормализует изображение для расчета SSIM к диапазону [0, 1]
    
    Args:
        image: Исходное изображение
        
    Returns:
        np.ndarray: Нормализованное изображение
    """
    try:
        # Приведение к float
        image_float = image.astype(np.float64)
        
        # Нормализация к диапазону [0, 1]
        img_min = np.min(image_float)
        img_max = np.max(image_float)
        
        if img_max - img_min == 0:
            # Константное изображение
            return np.zeros_like(image_float)
        
        normalized = (image_float - img_min) / (img_max - img_min)
        
        return normalized
        
    except Exception as e:
        logger.error(f"Ошибка при нормализации изображения: {str(e)}")
        return image.astype(np.float64)

def calculate_all_structural_metrics(reference_image: np.ndarray, test_image: np.ndarray,
                                   roi: Optional[Tuple[int, int, int, int]] = None,
                                   calculate_ms_ssim_flag: bool = True) -> Dict[str, float]:
    """
    Вычисляет все структурные метрики качества изображения
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестовое изображение
        roi: ROI для анализа
        calculate_ms_ssim_flag: Вычислять ли MS-SSIM (может быть медленным)
        
    Returns:
        Dict: Словарь со всеми структурными метриками
    """
    try:
        metrics = {}
        
        # Основные структурные метрики
        metrics['ssim'] = calculate_ssim(reference_image, test_image, roi)
        metrics['rmse'] = calculate_rmse(reference_image, test_image, roi)
        metrics['mae'] = calculate_mae(reference_image, test_image, roi)
        metrics['psnr'] = calculate_psnr(reference_image, test_image, roi)
        
        # MS-SSIM (опционально, так как может быть медленным)
        if calculate_ms_ssim_flag:
            metrics['ms_ssim'] = calculate_ms_ssim(reference_image, test_image, roi)
        else:
            metrics['ms_ssim'] = float('nan')
        
        # Дополнительные вариации SSIM
        try:
            # SSIM с различными размерами окон
            metrics['ssim_window7'] = calculate_ssim(reference_image, test_image, roi, window_size=7)
            metrics['ssim_window15'] = calculate_ssim(reference_image, test_image, roi, window_size=15)
        except:
            metrics['ssim_window7'] = float('nan')
            metrics['ssim_window15'] = float('nan')
        
        # Корреляционные метрики
        if roi is not None:
            x, y, w, h = roi
            ref_roi = reference_image[y:y+h, x:x+w].flatten()
            test_roi = test_image[y:y+h, x:x+w].flatten()
        else:
            ref_roi = reference_image.flatten()
            test_roi = test_image.flatten()
        
        # Коэффициент корреляции Пирсона
        try:
            correlation_matrix = np.corrcoef(ref_roi, test_roi)
            metrics['pearson_correlation'] = float(correlation_matrix[0, 1])
        except:
            metrics['pearson_correlation'] = float('nan')
        
        # Коэффициент детерминации (R²)
        try:
            ss_res = np.sum((ref_roi - test_roi) ** 2)
            ss_tot = np.sum((ref_roi - np.mean(ref_roi)) ** 2)
            metrics['r_squared'] = float(1 - (ss_res / ss_tot)) if ss_tot != 0 else float('nan')
        except:
            metrics['r_squared'] = float('nan')
        
        # Метаинформация
        metrics['roi'] = roi
        metrics['reference_shape'] = reference_image.shape
        metrics['test_shape'] = test_image.shape
        
        return metrics
        
    except Exception as e:
        logger.error(f"Ошибка при расчете структурных метрик: {str(e)}")
        return {'error': str(e)}

def validate_images_for_comparison(reference_image: np.ndarray, test_image: np.ndarray) -> bool:
    """
    Проверяет совместимость изображений для сравнения
    
    Args:
        reference_image: Референсное изображение
        test_image: Тестовое изображение
        
    Returns:
        bool: True если изображения совместимы для сравнения
    """
    try:
        # Проверка типов
        if not isinstance(reference_image, np.ndarray) or not isinstance(test_image, np.ndarray):
            logger.error("Изображения должны быть numpy массивами")
            return False
        
        # Проверка размеров
        if reference_image.shape != test_image.shape:
            logger.error(f"Размеры изображений не совпадают: {reference_image.shape} vs {test_image.shape}")
            return False
        
        # Проверка на пустые изображения
        if reference_image.size == 0 or test_image.size == 0:
            logger.error("Обнаружено пустое изображение")
            return False
        
        # Проверка на NaN и inf значения
        if np.any(np.isnan(reference_image)) or np.any(np.isnan(test_image)):
            logger.error("Изображения содержат NaN значения")
            return False
        
        if np.any(np.isinf(reference_image)) or np.any(np.isinf(test_image)):
            logger.error("Изображения содержат бесконечные значения")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"Ошибка при валидации изображений: {str(e)}")
        return False
