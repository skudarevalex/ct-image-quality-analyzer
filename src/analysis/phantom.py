"""
Модуль для анализа фантомных КТ изображений
Включает комплексный анализ качества изображений с различными алгоритмами реконструкции
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
from datetime import datetime

# Импорт модулей метрик
from ..metrics.traditional import calculate_all_traditional_metrics
from ..metrics.structural import calculate_all_structural_metrics, validate_images_for_comparison
from ..metrics.transfer import calculate_mtf_edge, calculate_mtf_wire, calculate_mtf_metrics
from ..data.loaders import DicomLoader

logger = logging.getLogger(__name__)

class PhantomAnalyzer:
    """
    Анализатор качества фантомных КТ изображений
    """
    
    def __init__(self, config: Dict, pixel_size: float = 0.488):
        self.config = config
        self.pixel_size = pixel_size
        self.loader = DicomLoader()
        self.results = []
        
        # Настройки по умолчанию
        self.default_rois = {
            'signal': (200, 200, 30, 30),
            'background': (250, 200, 30, 30),
            'metrics': (150, 150, 200, 200),
            'edge': (200, 100, 30, 30),
            'wire': (250, 250, 40, 40)
        }
        
    def analyze_phantom_series(self, reference_images: List[Dict], test_images: List[Dict],
                             roi_config: Dict, metrics_list: List[str] = None) -> List[Dict]:
        """
        Анализирует серию фантомных изображений
        
        Args:
            reference_images: Список референсных изображений с метаданными
            test_images: Список тестовых изображений с метаданными
            roi_config: Конфигурация ROI координат
            metrics_list: Список метрик для расчета
            
        Returns:
            List[Dict]: Результаты анализа
        """
        try:
            logger.info("Начало анализа фантомных изображений")
            
            if not reference_images:
                logger.error("Отсутствуют референсные изображения")
                return []
            
            if not test_images:
                logger.error("Отсутствуют тестовые изображения")
                return []
            
            # Определение метрик для расчета
            if metrics_list is None:
                metrics_list = ['noise', 'cnr', 'ssim', 'msssim', 'rmse']
            
            # Получение референсного изображения (обычно первое)
            reference_data = reference_images[0]
            ref_image = reference_data['image']
            ref_metadata = reference_data['metadata']
            
            logger.info(f"Референсное изображение: {reference_data.get('file_path', 'Unknown')}")
            logger.info(f"Размер референсного изображения: {ref_image.shape}")
            
            results = []
            
            # Анализ каждого тестового изображения
            for test_data in test_images:
                try:
                    test_image = test_data['image']
                    test_metadata = test_data['metadata']
                    test_file_path = test_data.get('file_path', 'Unknown')
                    
                    logger.info(f"Анализ изображения: {test_file_path}")
                    
                    # Определение параметров из пути файла и метаданных
                    analysis_params = self._extract_analysis_parameters(test_file_path, test_metadata)
                    
                    # Анализ изображения
                    image_results = self._analyze_single_image(
                        ref_image, test_image, roi_config, metrics_list,
                        ref_metadata, test_metadata, analysis_params
                    )
                    
                    if image_results:
                        results.append(image_results)
                    
                except Exception as e:
                    logger.error(f"Ошибка при анализе изображения {test_data.get('file_path', 'Unknown')}: {str(e)}")
                    continue
            
            logger.info(f"Анализ завершен. Обработано {len(results)} изображений")
            self.results = results
            return results
            
        except Exception as e:
            logger.error(f"Ошибка при анализе серии фантомных изображений: {str(e)}")
            return []
    
    def _extract_analysis_parameters(self, file_path: str, metadata: Dict) -> Dict:
        """
        Извлекает параметры анализа из пути файла и метаданных
        """
        params = {
            'file_path': file_path,
            'algorithm': 'Unknown',
            'dose_percent': 100,
            'series_description': metadata.get('SeriesDescription', 'Unknown'),
            'reconstruction_kernel': metadata.get('ConvolutionKernel', 'Unknown'),
            'kvp': metadata.get('KVP', 0),
            'mas': metadata.get('mAs', 0),
            'slice_thickness': metadata.get('SliceThickness', 0),
        }
        
        # Определение алгоритма реконструкции из пути файла
        file_path_lower = file_path.lower()
        
        if 'fbp' in file_path_lower:
            params['algorithm'] = 'FBP'
        elif 'idose4l4' in file_path_lower or 'idose' in file_path_lower:
            params['algorithm'] = 'iDose4_L4'
        elif 'pistandard' in file_path_lower:
            params['algorithm'] = 'PI_Standard'
        elif 'pismoother' in file_path_lower:
            params['algorithm'] = 'PI_Smoother'
        elif 'pismooth' in file_path_lower:
            params['algorithm'] = 'PI_Smooth'
        elif 'pisharp' in file_path_lower:
            params['algorithm'] = 'PI_Sharp'
        elif 'pisharper' in file_path_lower:
            params['algorithm'] = 'PI_Sharper'
            
        # Определение процента дозы из пути файла
        if 'dose100pct' in file_path_lower:
            params['dose_percent'] = 100
        elif 'dose70pct' in file_path_lower:
            params['dose_percent'] = 70
        elif 'dose50pct' in file_path_lower:
            params['dose_percent'] = 50
        elif 'dose30pct' in file_path_lower:
            params['dose_percent'] = 30
        elif 'dose20pct' in file_path_lower:
            params['dose_percent'] = 20
            
        return params
    
    def _analyze_single_image(self, ref_image: np.ndarray, test_image: np.ndarray,
                            roi_config: Dict, metrics_list: List[str],
                            ref_metadata: Dict, test_metadata: Dict,
                            analysis_params: Dict) -> Optional[Dict]:
        """
        Анализирует одно изображение по сравнению с референсным
        """
        try:
            # Валидация изображений
            if not validate_images_for_comparison(ref_image, test_image):
                logger.error("Изображения не совместимы для сравнения")
                return None
            
            # Получение ROI координат
            signal_roi = roi_config.get('signal', self.default_rois['signal'])
            background_roi = roi_config.get('background', self.default_rois['background'])
            metrics_roi = roi_config.get('metrics', self.default_rois['metrics'])
            
            # Валидация ROI
            if not self._validate_all_rois(test_image, signal_roi, background_roi, metrics_roi):
                logger.error("Некорректные ROI координаты")
                return None
            
            results = {
                # Основная информация
                'file_path': analysis_params['file_path'],
                'algorithm': analysis_params['algorithm'],
                'dose_percent': analysis_params['dose_percent'],
                'pixel_size_mm': self.pixel_size,
                'analysis_timestamp': datetime.now().isoformat(),
                
                # Метаданные
                'series_description': analysis_params['series_description'],
                'reconstruction_kernel': analysis_params['reconstruction_kernel'],
                'kvp': analysis_params['kvp'],
                'mas': analysis_params['mas'],
                'slice_thickness': analysis_params['slice_thickness'],
                
                # ROI информация
                'signal_roi': signal_roi,
                'background_roi': background_roi,
                'metrics_roi': metrics_roi,
            }
            
            # Расчет традиционных метрик
            if any(metric in metrics_list for metric in ['noise', 'cnr', 'snr']):
                traditional_metrics = calculate_all_traditional_metrics(
                    test_image, signal_roi, background_roi, self.pixel_size
                )
                
                if 'error' not in traditional_metrics:
                    results.update({
                        'noise': traditional_metrics.get('noise', float('nan')),
                        'cnr': traditional_metrics.get('cnr', float('nan')),
                        'snr': traditional_metrics.get('snr', float('nan')),
                        'contrast_weber': traditional_metrics.get('contrast_weber', float('nan')),
                        'uniformity_cv': traditional_metrics.get('uniformity_cv', float('nan')),
                        'signal_mean_hu': traditional_metrics.get('signal_statistics', {}).get('mean', float('nan')),
                        'background_mean_hu': traditional_metrics.get('background_statistics', {}).get('mean', float('nan')),
                        'signal_std_hu': traditional_metrics.get('signal_statistics', {}).get('std', float('nan')),
                        'background_std_hu': traditional_metrics.get('background_statistics', {}).get('std', float('nan')),
                    })
            
            # Расчет структурных метрик
            if any(metric in metrics_list for metric in ['ssim', 'msssim', 'rmse']):
                structural_metrics = calculate_all_structural_metrics(
                    ref_image, test_image, metrics_roi, 
                    calculate_ms_ssim_flag=('msssim' in metrics_list)
                )
                
                if 'error' not in structural_metrics:
                    results.update({
                        'ssim': structural_metrics.get('ssim', float('nan')),
                        'ms_ssim': structural_metrics.get('ms_ssim', float('nan')),
                        'rmse': structural_metrics.get('rmse', float('nan')),
                        'mae': structural_metrics.get('mae', float('nan')),
                        'psnr': structural_metrics.get('psnr', float('nan')),
                        'pearson_correlation': structural_metrics.get('pearson_correlation', float('nan')),
                    })
            
            # Расчет MTF (если указаны соответствующие ROI)
            mtf_results = self._calculate_mtf_metrics(test_image, roi_config)
            if mtf_results:
                results.update(mtf_results)
            
            return results
            
        except Exception as e:
            logger.error(f"Ошибка при анализе изображения: {str(e)}")
            return None
    
    def _validate_all_rois(self, image: np.ndarray, *rois) -> bool:
        """
        Валидирует все ROI для изображения
        """
        try:
            for roi in rois:
                if not self.loader.validate_roi(roi, image.shape):
                    return False
            return True
        except Exception as e:
            logger.error(f"Ошибка при валидации ROI: {str(e)}")
            return False
    
    def _calculate_mtf_metrics(self, image: np.ndarray, roi_config: Dict) -> Optional[Dict]:
        """
        Вычисляет метрики MTF если доступны соответствующие ROI
        """
        try:
            mtf_results = {}
            
            # MTF по проволоке (приоритетный метод)
            if 'wire' in roi_config:
                wire_roi = roi_config['wire']
                frequencies, mtf = calculate_mtf_wire(image, wire_roi, self.pixel_size)
                
                if frequencies is not None and mtf is not None:
                    mtf_metrics = calculate_mtf_metrics(frequencies, mtf)
                    mtf_results.update({
                        'mtf50_wire': mtf_metrics.get('mtf50', float('nan')),
                        'mtf10_wire': mtf_metrics.get('mtf10', float('nan')),
                        'mtf20_wire': mtf_metrics.get('mtf20', float('nan')),
                        'mtf_method': 'wire'
                    })
                    
            # MTF по краю (альтернативный метод)
            elif 'edge' in roi_config:
                edge_roi = roi_config['edge']
                frequencies, mtf = calculate_mtf_edge(image, edge_roi, self.pixel_size)
                
                if frequencies is not None and mtf is not None:
                    mtf_metrics = calculate_mtf_metrics(frequencies, mtf)
                    mtf_results.update({
                        'mtf50_edge': mtf_metrics.get('mtf50', float('nan')),
                        'mtf10_edge': mtf_metrics.get('mtf10', float('nan')),
                        'mtf20_edge': mtf_metrics.get('mtf20', float('nan')),
                        'mtf_method': 'edge'
                    })
            
            return mtf_results if mtf_results else None
            
        except Exception as e:
            logger.error(f"Ошибка при расчете MTF метрик: {str(e)}")
            return None
    
    def save_results_to_csv(self, output_path: Union[str, Path], filename: str = None) -> bool:
        """
        Сохраняет результаты анализа в CSV файл
        """
        try:
            if not self.results:
                logger.warning("Нет результатов для сохранения")
                return False
            
            output_path = Path(output_path)
            output_path.mkdir(parents=True, exist_ok=True)
            
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"phantom_metrics_results_{timestamp}.csv"
            
            csv_path = output_path / filename
            
            # Создание DataFrame
            df = pd.DataFrame(self.results)
            
            # Сортировка по алгоритму и дозе для лучшей читаемости
            if 'algorithm' in df.columns and 'dose_percent' in df.columns:
                df = df.sort_values(['algorithm', 'dose_percent'])
            
            # Сохранение в CSV
            df.to_csv(csv_path, index=False, float_format='%.6f')
            
            logger.info(f"Результаты сохранены в: {csv_path}")
            logger.info(f"Сохранено {len(df)} записей")
            
            return True
            
        except Exception as e:
            logger.error(f"Ошибка при сохранении результатов: {str(e)}")
            return False
    
    def get_summary_statistics(self) -> Dict:
        """
        Возвращает сводную статистику по результатам анализа
        """
        try:
            if not self.results:
                return {'error': 'No results available'}
            
            df = pd.DataFrame(self.results)
            
            summary = {
                'total_images': len(df),
                'algorithms': df['algorithm'].unique().tolist() if 'algorithm' in df.columns else [],
                'dose_levels': sorted(df['dose_percent'].unique().tolist()) if 'dose_percent' in df.columns else [],
                'metrics_calculated': [],
                'analysis_timestamp': datetime.now().isoformat()
            }
            
            # Определение рассчитанных метрик
            metric_columns = ['noise', 'cnr', 'ssim', 'ms_ssim', 'rmse', 'psnr', 'mtf50_wire', 'mtf50_edge']
            for metric in metric_columns:
                if metric in df.columns and not df[metric].isna().all():
                    summary['metrics_calculated'].append(metric)
            
            # Статистика по метрикам
            if summary['metrics_calculated']:
                summary['metric_ranges'] = {}
                for metric in summary['metrics_calculated']:
                    if metric in df.columns:
                        values = df[metric].dropna()
                        if len(values) > 0:
                            summary['metric_ranges'][metric] = {
                                'min': float(values.min()),
                                'max': float(values.max()),
                                'mean': float(values.mean()),
                                'std': float(values.std())
                            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Ошибка при создании сводной статистики: {str(e)}")
            return {'error': str(e)}
    
    def compare_algorithms(self, reference_algorithm: str = 'FBP', 
                          reference_dose: int = 100) -> Dict:
        """
        Сравнивает алгоритмы реконструкции с референсным
        """
        try:
            if not self.results:
                return {'error': 'No results available'}
            
            df = pd.DataFrame(self.results)
            
            # Поиск референсного изображения
            ref_condition = (df['algorithm'] == reference_algorithm) & (df['dose_percent'] == reference_dose)
            reference_data = df[ref_condition]
            
            if reference_data.empty:
                logger.warning(f"Референсные данные не найдены: {reference_algorithm} при {reference_dose}%")
                return {'error': f'Reference data not found: {reference_algorithm} at {reference_dose}%'}
            
            ref_metrics = reference_data.iloc[0]
            
            comparison_results = {
                'reference_algorithm': reference_algorithm,
                'reference_dose': reference_dose,
                'comparisons': []
            }
            
            # Сравнение с каждым изображением
            for _, row in df.iterrows():
                if row['algorithm'] == reference_algorithm and row['dose_percent'] == reference_dose:
                    continue  # Пропускаем сам референс
                
                comparison = {
                    'algorithm': row['algorithm'],
                    'dose_percent': row['dose_percent'],
                    'improvements': {}
                }
                
                # Сравнение по каждой метрике
                metric_columns = ['noise', 'cnr', 'ssim', 'ms_ssim', 'rmse']
                for metric in metric_columns:
                    if metric in df.columns and not pd.isna(ref_metrics[metric]) and not pd.isna(row[metric]):
                        ref_value = ref_metrics[metric]
                        test_value = row[metric]
                        
                        if ref_value != 0:
                            if metric in ['noise', 'rmse']:  # Меньше = лучше
                                improvement = (ref_value - test_value) / ref_value * 100
                            else:  # Больше = лучше
                                improvement = (test_value - ref_value) / ref_value * 100
                            
                            comparison['improvements'][metric] = {
                                'reference_value': float(ref_value),
                                'test_value': float(test_value),
                                'improvement_percent': float(improvement)
                            }
                
                comparison_results['comparisons'].append(comparison)
            
            return comparison_results
            
        except Exception as e:
            logger.error(f"Ошибка при сравнении алгоритмов: {str(e)}")
            return {'error': str(e)}
    
    def calculate_dose_reduction_potential(self, reference_algorithm: str = 'FBP',
                                         reference_dose: int = 100,
                                         quality_threshold: float = 0.95) -> Dict:
        """
        Вычисляет потенциал снижения дозы для каждого алгоритма
        """
        try:
            if not self.results:
                return {'error': 'No results available'}
            
            df = pd.DataFrame(self.results)
            
            # Поиск референсных значений
            ref_condition = (df['algorithm'] == reference_algorithm) & (df['dose_percent'] == reference_dose)
            reference_data = df[ref_condition]
            
            if reference_data.empty:
                return {'error': f'Reference data not found: {reference_algorithm} at {reference_dose}%'}
            
            ref_metrics = reference_data.iloc[0]
            
            dose_reduction_results = {
                'reference_algorithm': reference_algorithm,
                'reference_dose': reference_dose,
                'quality_threshold': quality_threshold,
                'algorithm_results': {}
            }
            
            # Анализ каждого алгоритма
            algorithms = df['algorithm'].unique()
            
            for algorithm in algorithms:
                if algorithm == reference_algorithm:
                    continue
                
                algorithm_data = df[df['algorithm'] == algorithm].copy()
                algorithm_data = algorithm_data.sort_values('dose_percent')
                
                min_acceptable_dose = None
                
                # Поиск минимальной дозы, при которой качество не хуже референса
                for _, row in algorithm_data.iterrows():
                    quality_acceptable = True
                    
                    # Проверка по основным метрикам качества
                    quality_metrics = ['ssim', 'cnr']
                    for metric in quality_metrics:
                        if metric in df.columns and not pd.isna(ref_metrics[metric]) and not pd.isna(row[metric]):
                            ref_value = ref_metrics[metric]
                            test_value = row[metric]
                            
                            if metric == 'noise':  # Для шума - меньше лучше
                                if test_value > ref_value / quality_threshold:
                                    quality_acceptable = False
                                    break
                            else:  # Для остальных метрик - больше лучше
                                if test_value < ref_value * quality_threshold:
                                    quality_acceptable = False
                                    break
                    
                    if quality_acceptable:
                        min_acceptable_dose = row['dose_percent']
                        break
                
                # Расчет потенциала снижения дозы
                if min_acceptable_dose is not None:
                    dose_reduction_percent = (reference_dose - min_acceptable_dose) / reference_dose * 100
                else:
                    dose_reduction_percent = 0
                    min_acceptable_dose = reference_dose
                
                dose_reduction_results['algorithm_results'][algorithm] = {
                    'min_acceptable_dose_percent': min_acceptable_dose,
                    'dose_reduction_potential_percent': dose_reduction_percent,
                    'dose_levels_tested': algorithm_data['dose_percent'].tolist()
                }
            
            return dose_reduction_results
            
        except Exception as e:
            logger.error(f"Ошибка при расчете потенциала снижения дозы: {str(e)}")
            return {'error': str(e)}
