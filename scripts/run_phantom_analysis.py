#!/usr/bin/env python3
"""
Скрипт для анализа фантомных КТ-изображений
Выполняет комплексный анализ качества изображений с расчетом различных метрик
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional

# Добавляем src в путь для импорта модулей
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.loaders import load_dicom_series, get_series_info
from metrics.traditional import calculate_noise, calculate_cnr, calculate_snr
from metrics.structural import calculate_ssim, calculate_ms_ssim, calculate_rmse
from metrics.noise import calculate_nps, analyze_nps_characteristics
from metrics.transfer import calculate_mtf_edge, calculate_mtf_wire, calculate_ttf
from metrics.detectability import calculate_detectability_index
from analysis.phantom import PhantomAnalyzer
from visualization.plots import create_dose_response_plots, create_heatmap_comparison

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('phantom_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """Парсинг аргументов командной строки"""
    parser = argparse.ArgumentParser(
        description='Анализ фантомных КТ-изображений с расчетом метрик качества'
    )
    
    # Обязательные параметры
    parser.add_argument('--reference', type=str, required=True,
                       help='Путь к директории с референсными изображениями')
    parser.add_argument('--test', type=str, required=True,
                       help='Путь к директории с тестовыми изображениями')
    parser.add_argument('--output', type=str, required=True,
                       help='Путь для сохранения результатов')
    
    # ROI параметры
    parser.add_argument('--signal_roi', type=str, required=True,
                       help='ROI сигнала в формате x,y,width,height')
    parser.add_argument('--background_roi', type=str, required=True,
                       help='ROI фона в формате x,y,width,height')
    parser.add_argument('--metrics_roi', type=str, required=True,
                       help='ROI для структурных метрик в формате x,y,width,height')
    parser.add_argument('--edge_roi', type=str, default=None,
                       help='ROI края для расчета MTF в формате x,y,width,height')
    parser.add_argument('--wire_roi', type=str, default=None,
                       help='ROI для проволоки в формате x,y,width,height')
    
    # Параметры MTF
    parser.add_argument('--use_wire_mtf', action='store_true',
                       help='Использовать расчет MTF по проволоке вместо края')
    
    # Технические параметры
    parser.add_argument('--pixel_size', type=float, required=True,
                       help='Размер пикселя в мм')
    parser.add_argument('--slice_range', type=str, default=None,
                       help='Диапазон срезов для обработки в формате start,end')
    
    # Параметры анализа
    parser.add_argument('--lesion_sizes', type=str, default='5,10',
                       help='Размеры очагов для расчета d\' (мм), разделенные запятыми')
    parser.add_argument('--lesion_contrasts', type=str, default='50,100',
                       help='Контрасты очагов для расчета d\' (HU), разделенные запятыми')
    
    # Дополнительные параметры
    parser.add_argument('--verbose', action='store_true',
                       help='Подробный вывод информации')
    parser.add_argument('--create_plots', action='store_true',
                       help='Создавать графики результатов')
    
    return parser.parse_args()


def parse_roi_string(roi_str: str) -> List[int]:
    """Парсинг строки ROI в список координат"""
    try:
        return [int(x) for x in roi_str.split(',')]
    except (ValueError, AttributeError):
        raise ValueError(f"Неверный формат ROI: {roi_str}. Ожидается 'x,y,width,height'")


def parse_slice_range(slice_range_str: Optional[str]) -> Optional[Tuple[int, int]]:
    """Парсинг диапазона срезов"""
    if slice_range_str is None:
        return None
    try:
        start, end = slice_range_str.split(',')
        return (int(start), int(end))
    except (ValueError, AttributeError):
        raise ValueError(f"Неверный формат диапазона срезов: {slice_range_str}")


def calculate_transfer_function(slice_data: np.ndarray, 
                              edge_roi: Optional[List[int]], 
                              wire_roi: Optional[List[int]],
                              use_wire_mtf: bool, 
                              pixel_size: float) -> Dict:
    """
    Расчет функции передачи (MTF/TTF) по краю или проволоке
    
    Args:
        slice_data: Данные среза
        edge_roi: ROI края
        wire_roi: ROI проволоки
        use_wire_mtf: Флаг использования MTF по проволоке
        pixel_size: Размер пикселя в мм
        
    Returns:
        Словарь с результатами расчета MTF/TTF
    """
    results = {}
    
    if use_wire_mtf and wire_roi:
        logger.info(f"Расчет MTF по проволоке с ROI: {wire_roi}")
        try:
            mtf_result = calculate_mtf_wire(slice_data, wire_roi, pixel_size)
            results.update({
                'mtf_method': 'wire',
                'mtf_values': mtf_result['mtf_values'],
                'spatial_frequencies': mtf_result['spatial_frequencies'],
                'mtf50': mtf_result['mtf50'],
                'mtf10': mtf_result['mtf10'],
                'ttf50': mtf_result['mtf50'],  # Для совместимости
                'ttf10': mtf_result['mtf10'],  # Для совместимости
                'wire_position': mtf_result.get('wire_position'),
                'wire_width': mtf_result.get('wire_width')
            })
        except Exception as e:
            logger.error(f"Ошибка при расчете MTF по проволоке: {e}")
            logger.info("Переход к расчету MTF по краю...")
            use_wire_mtf = False
    
    if not use_wire_mtf and edge_roi:
        logger.info(f"Расчет MTF по краю с ROI: {edge_roi}")
        try:
            mtf_values, spatial_freq = calculate_mtf_edge(slice_data, edge_roi)
            
            # Расчет TTF50 и TTF10
            ttf50_idx = np.where(mtf_values >= 0.5)[0]
            ttf10_idx = np.where(mtf_values >= 0.1)[0]
            
            ttf50 = spatial_freq[ttf50_idx[-1]] if len(ttf50_idx) > 0 else 0
            ttf10 = spatial_freq[ttf10_idx[-1]] if len(ttf10_idx) > 0 else 0
            
            results.update({
                'mtf_method': 'edge',
                'mtf_values': mtf_values,
                'spatial_frequencies': spatial_freq,
                'mtf50': ttf50,
                'mtf10': ttf10,
                'ttf50': ttf50,
                'ttf10': ttf10
            })
        except Exception as e:
            logger.error(f"Ошибка при расчете MTF по краю: {e}")
            # Заполняем значения по умолчанию
            results.update({
                'mtf_method': 'failed',
                'mtf_values': None,
                'spatial_frequencies': None,
                'mtf50': 0,
                'mtf10': 0,
                'ttf50': 0,
                'ttf10': 0
            })
    
    return results


def analyze_single_series(series_path: str, 
                         reference_data: Optional[np.ndarray],
                         rois: Dict[str, List[int]], 
                         pixel_size: float,
                         slice_range: Optional[Tuple[int, int]],
                         lesion_sizes: List[float],
                         lesion_contrasts: List[float],
                         use_wire_mtf: bool = False) -> Dict:
    """
    Анализ одной серии изображений
    
    Args:
        series_path: Путь к серии изображений
        reference_data: Референсные данные для структурных метрик
        rois: Словарь с ROI
        pixel_size: Размер пикселя
        slice_range: Диапазон срезов
        lesion_sizes: Размеры очагов для d'
        lesion_contrasts: Контрасты очагов для d'
        use_wire_mtf: Использовать MTF по проволоке
        
    Returns:
        Словарь с результатами анализа
    """
    logger.info(f"Анализ серии: {series_path}")
    
    # Загрузка данных
    try:
        volume_data, metadata = load_dicom_series(series_path)
        series_info = get_series_info(metadata)
    except Exception as e:
        logger.error(f"Ошибка загрузки данных: {e}")
        return {}
    
    # Применение диапазона срезов
    if slice_range:
        start_slice, end_slice = slice_range
        volume_data = volume_data[start_slice:end_slice]
        logger.info(f"Использованы срезы {start_slice}-{end_slice}")
    
    # Выбор среднего среза для анализа
    middle_slice_idx = volume_data.shape[0] // 2
    slice_data = volume_data[middle_slice_idx]
    
    results = {
        'series_path': series_path,
        'series_description': series_info.get('series_description', 'Unknown'),
        'reconstruction_algorithm': series_info.get('reconstruction_algorithm', 'Unknown'),
        'slice_thickness': series_info.get('slice_thickness', 0),
        'kvp': series_info.get('kvp', 0),
        'mas': series_info.get('mas', 0),
        'ctdi_vol': series_info.get('ctdi_vol', 0),
        'dlp': series_info.get('dlp', 0),
        'pixel_size': pixel_size,
        'analyzed_slice': middle_slice_idx,
        'total_slices': volume_data.shape[0]
    }
    
    # Расчет традиционных метрик
    try:
        # Шум
        noise = calculate_noise(slice_data, rois['background'])
        results['noise'] = noise
        
        # CNR и SNR
        cnr = calculate_cnr(slice_data, rois['signal'], rois['background'])
        snr = calculate_snr(slice_data, rois['signal'])
        results['cnr'] = cnr
        results['snr'] = snr
        
        logger.info(f"Традиционные метрики: шум={noise:.2f}, CNR={cnr:.2f}, SNR={snr:.2f}")
        
    except Exception as e:
        logger.error(f"Ошибка расчета традиционных метрик: {e}")
        results['noise'] = 0
        results['cnr'] = 0
        results['snr'] = 0
    
    # Расчет структурных метрик (если есть референсные данные)
    if reference_data is not None:
        try:
            ref_slice = reference_data[middle_slice_idx]
            
            # Извлечение ROI для структурных метрик
            x, y, w, h = rois['metrics']
            test_roi = slice_data[y:y+h, x:x+w]
            ref_roi = ref_slice[y:y+h, x:x+w]
            
            ssim = calculate_ssim(test_roi, ref_roi)
            ms_ssim = calculate_ms_ssim(test_roi, ref_roi)
            rmse = calculate_rmse(test_roi, ref_roi)
            
            results['ssim'] = ssim
            results['ms_ssim'] = ms_ssim
            results['rmse'] = rmse
            
            logger.info(f"Структурные метрики: SSIM={ssim:.3f}, MS-SSIM={ms_ssim:.3f}, RMSE={rmse:.2f}")
            
        except Exception as e:
            logger.error(f"Ошибка расчета структурных метрик: {e}")
            results['ssim'] = 0
            results['ms_ssim'] = 0
            results['rmse'] = 0
    
    # Расчет NPS
    try:
        nps_result = calculate_nps(slice_data, rois['background'], pixel_size)
        nps_characteristics = analyze_nps_characteristics(
            nps_result['nps_2d'], 
            nps_result['freq_x'], 
            nps_result['freq_y']
        )
        
        results['nps_peak'] = nps_characteristics['peak_frequency']
        results['nps_avg_freq'] = nps_characteristics['average_frequency']
        results['nps_area'] = nps_characteristics['total_area']
        
        logger.info(f"NPS метрики: пик={nps_characteristics['peak_frequency']:.3f}, "
                   f"средняя частота={nps_characteristics['average_frequency']:.3f}")
        
    except Exception as e:
        logger.error(f"Ошибка расчета NPS: {e}")
        results['nps_peak'] = 0
        results['nps_avg_freq'] = 0
        results['nps_area'] = 0
    
    # Расчет MTF/TTF
    try:
        mtf_result = calculate_transfer_function(
            slice_data, 
            rois.get('edge'), 
            rois.get('wire'),
            use_wire_mtf, 
            pixel_size
        )
        results.update(mtf_result)
        
        logger.info(f"MTF метрики: TTF50={mtf_result.get('ttf50', 0):.3f}, "
                   f"TTF10={mtf_result.get('ttf10', 0):.3f} (метод: {mtf_result.get('mtf_method', 'unknown')})")
        
    except Exception as e:
        logger.error(f"Ошибка расчета MTF: {e}")
        results.update({
            'mtf_method': 'failed',
            'ttf50': 0,
            'ttf10': 0
        })
    
    # Расчет индекса обнаружения
    try:
        for size in lesion_sizes:
            for contrast in lesion_contrasts:
                d_prime = calculate_detectability_index(
                    noise=results['noise'],
                    ttf50=results.get('ttf50', 0),
                    lesion_size=size,
                    lesion_contrast=contrast,
                    pixel_size=pixel_size
                )
                results[f'd_prime_{size}mm_{contrast}HU'] = d_prime
                
        logger.info(f"Рассчитаны индексы обнаружения для {len(lesion_sizes)} размеров и {len(lesion_contrasts)} контрастов")
        
    except Exception as e:
        logger.error(f"Ошибка расчета индекса обнаружения: {e}")
    
    return results


def main():
    """Основная функция скрипта"""
    args = parse_arguments()
    
    # Настройка уровня логирования
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Парсинг параметров
    try:
        signal_roi = parse_roi_string(args.signal_roi)
        background_roi = parse_roi_string(args.background_roi)
        metrics_roi = parse_roi_string(args.metrics_roi)
        
        edge_roi = parse_roi_string(args.edge_roi) if args.edge_roi else None
        wire_roi = parse_roi_string(args.wire_roi) if args.wire_roi else None
        
        slice_range = parse_slice_range(args.slice_range)
        
        lesion_sizes = [float(x) for x in args.lesion_sizes.split(',')]
        lesion_contrasts = [float(x) for x in args.lesion_contrasts.split(',')]
        
    except ValueError as e:
        logger.error(f"Ошибка парсинга параметров: {e}")
        sys.exit(1)
    
    # Проверка ROI для MTF
    if args.use_wire_mtf and not wire_roi:
        logger.error("Для использования MTF по проволоке необходимо указать --wire_roi")
        sys.exit(1)
    
    if not args.use_wire_mtf and not edge_roi:
        logger.error("Для использования MTF по краю необходимо указать --edge_roi")
        sys.exit(1)
    
    # Создание словаря ROI
    rois = {
        'signal': signal_roi,
        'background': background_roi,
        'metrics': metrics_roi,
        'edge': edge_roi,
        'wire': wire_roi
    }
    
    logger.info(f"Параметры анализа:")
    logger.info(f"  ROI сигнала: {signal_roi}")
    logger.info(f"  ROI фона: {background_roi}")
    logger.info(f"  ROI метрик: {metrics_roi}")
    logger.info(f"  MTF метод: {'проволока' if args.use_wire_mtf else 'край'}")
    logger.info(f"  ROI для MTF: {wire_roi if args.use_wire_mtf else edge_roi}")
    logger.info(f"  Размер пикселя: {args.pixel_size} мм")
    logger.info(f"  Диапазон срезов: {slice_range}")
    
    # Создание выходной директории
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Загрузка референсных данных
    reference_data = None
    if os.path.exists(args.reference):
        try:
            reference_data, _ = load_dicom_series(args.reference)
            if slice_range:
                start_slice, end_slice = slice_range
                reference_data = reference_data[start_slice:end_slice]
            logger.info(f"Загружены референсные данные: {reference_data.shape}")
        except Exception as e:
            logger.warning(f"Не удалось загрузить референсные данные: {e}")
    
    # Поиск тестовых серий
    test_series = []
    for root, dirs, files in os.walk(args.test):
        if any(f.lower().endswith('.dcm') for f in files):
            test_series.append(root)
    
    logger.info(f"Найдено {len(test_series)} тестовых серий")
    
    # Анализ каждой серии
    all_results = []
    for i, series_path in enumerate(test_series, 1):
        logger.info(f"Обработка серии {i}/{len(test_series)}: {os.path.basename(series_path)}")
        
        try:
            series_results = analyze_single_series(
                series_path,
                reference_data,
                rois,
                args.pixel_size,
                slice_range,
                lesion_sizes,
                lesion_contrasts,
                args.use_wire_mtf
            )
            
            if series_results:
                all_results.append(series_results)
                logger.info(f"Серия обработана успешно")
            else:
                logger.warning(f"Серия пропущена из-за ошибок")
                
        except Exception as e:
            logger.error(f"Критическая ошибка при обработке серии {series_path}: {e}")
            continue
    
    # Сохранение результатов
    if all_results:
        df_results = pd.DataFrame(all_results)
        
        # Сохранение в CSV
        csv_path = output_path / 'phantom_metrics_results.csv'
        df_results.to_csv(csv_path, index=False)
        logger.info(f"Результаты сохранены в {csv_path}")
        
        # Создание сводной статистики
        summary_stats = df_results.describe()
        summary_path = output_path / 'summary_statistics.csv'
        summary_stats.to_csv(summary_path)
        logger.info(f"Сводная статистика сохранена в {summary_path}")
        
        # Создание графиков (если запрошено)
        if args.create_plots:
            try:
                figures_path = output_path / 'figures'
                figures_path.mkdir(exist_ok=True)
                
                # Графики зависимости от дозы
                if 'ctdi_vol' in df_results.columns:
                    create_dose_response_plots(df_results, str(figures_path))
                
                # Тепловые карты сравнения
                create_heatmap_comparison(df_results, str(figures_path))
                
                logger.info(f"Графики сохранены в {figures_path}")
                
            except Exception as e:
                logger.error(f"Ошибка создания графиков: {e}")
        
        logger.info(f"Анализ завершен. Обработано {len(all_results)} серий из {len(test_series)}")
        
    else:
        logger.error("Не удалось обработать ни одной серии")
        sys.exit(1)


if __name__ == "__main__":
    main()
