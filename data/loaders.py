"""
Модуль для загрузки и обработки DICOM файлов
Включает улучшенную обработку ошибок и валидацию данных
"""

import pydicom
import numpy as np
import logging
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union
import warnings
import os

# Подавляем предупреждения pydicom о неподдерживаемых тегах
warnings.filterwarnings("ignore", category=UserWarning, module="pydicom")

logger = logging.getLogger(__name__)

class DicomLoader:
    """
    Загрузчик DICOM файлов с расширенной функциональностью
    для анализа качества КТ изображений
    """
    
    def __init__(self):
        self.supported_extensions = ['.dcm', '.DCM', '.dicom', '.DICOM', '']
        self.loaded_files_cache = {}
        
    def load_dicom_image(self, file_path: Union[str, Path]) -> Optional[Tuple[np.ndarray, Dict]]:
        """
        Загружает DICOM изображение с полной валидацией
        
        Args:
            file_path: Путь к DICOM файлу
            
        Returns:
            Tuple[np.ndarray, Dict]: изображение и метаданные или None при ошибке
        """
        try:
            file_path = Path(file_path)
            
            # Проверка кэша
            if str(file_path) in self.loaded_files_cache:
                return self.loaded_files_cache[str(file_path)]
            
            # Проверка существования файла
            if not file_path.exists():
                logger.error(f"Файл не найден: {file_path}")
                return None
                
            # Проверка расширения (для файлов без расширения тоже пробуем)
            if file_path.suffix and file_path.suffix not in self.supported_extensions:
                logger.warning(f"Неподдерживаемое расширение: {file_path.suffix}")
            
            # Загрузка DICOM с принудительным чтением
            try:
                dicom_data = pydicom.dcmread(str(file_path), force=True)
            except pydicom.errors.InvalidDicomError:
                # Попробуем загрузить как файл без DICOM метаданных
                logger.warning(f"Возможно, файл поврежден или не является DICOM: {file_path}")
                return None
            
            # Проверка наличия пиксельных данных
            if not hasattr(dicom_data, 'pixel_array'):
                logger.error(f"Отсутствуют пиксельные данные в файле: {file_path}")
                return None
                
            # Получение изображения
            try:
                image = dicom_data.pixel_array.astype(np.float32)
            except Exception as e:
                logger.error(f"Ошибка при извлечении пиксельных данных: {e}")
                return None
            
            # Применение DICOM преобразований (Rescale Slope и Intercept)
            image = self._apply_dicom_transformations(image, dicom_data)
            
            # Извлечение метаданных
            metadata = self._extract_comprehensive_metadata(dicom_data)
            
            # Валидация изображения
            if not self._validate_image(image, file_path):
                return None
            
            # Кэширование результата
            result = (image, metadata)
            self.loaded_files_cache[str(file_path)] = result
            
            return result
            
        except MemoryError:
            logger.error(f"Недостаточно памяти для загрузки: {file_path}")
            return None
        except Exception as e:
            logger.error(f"Неожиданная ошибка при загрузке {file_path}: {str(e)}")
            return None
    
    def _apply_dicom_transformations(self, image: np.ndarray, dicom_data) -> np.ndarray:
        """
        Применяет DICOM преобразования для получения значений в HU
        """
        # Применение Rescale Slope и Intercept
        if hasattr(dicom_data, 'RescaleSlope') and hasattr(dicom_data, 'RescaleIntercept'):
            slope = float(dicom_data.RescaleSlope)
            intercept = float(dicom_data.RescaleIntercept)
            image = image * slope + intercept
            logger.debug(f"Применены DICOM преобразования: slope={slope}, intercept={intercept}")
        
        # Обработка Window Level и Window Width (если необходимо)
        if hasattr(dicom_data, 'WindowCenter') and hasattr(dicom_data, 'WindowWidth'):
            # Обычно не применяем оконные преобразования для анализа качества
            # но записываем в метаданные
            pass
        
        return image
    
    def _extract_comprehensive_metadata(self, dicom_data) -> Dict:
        """
        Извлекает расширенный набор метаданных из DICOM
        """
        metadata = {}
        
        # Основные идентификаторы
        safe_tags = {
            'StudyInstanceUID': ('0020', '000D'),
            'SeriesInstanceUID': ('0020', '000E'),
            'SOPInstanceUID': ('0008', '0018'),
            'StudyID': ('0020', '0010'),
            'SeriesNumber': ('0020', '0011'),
            'InstanceNumber': ('0020', '0013'),
        }
        
        # Параметры сканирования
        scan_parameters = {
            'KVP': ('0018', '0060'),
            'XRayTubeCurrent': ('0018', '1151'),
            'ExposureTime': ('0018', '1150'),
            'SliceThickness': ('0018', '0050'),
            'DataCollectionDiameter': ('0018', '0090'),
            'ReconstructionDiameter': ('0018', '1100'),
            'ConvolutionKernel': ('0018', '1210'),
            'GantryDetectorTilt': ('0018', '1120'),
            'TableHeight': ('0018', '1130'),
            'RotationDirection': ('0018', '1140'),
            'ExposureModulationType': ('0018', '9323'),
        }
        
        # Параметры изображения
        image_parameters = {
            'PixelSpacing': ('0028', '0030'),
            'Rows': ('0028', '0010'),
            'Columns': ('0028', '0011'),
            'BitsAllocated': ('0028', '0100'),
            'BitsStored': ('0028', '0101'),
            'HighBit': ('0028', '0102'),
            'PixelRepresentation': ('0028', '0103'),
            'WindowCenter': ('0028', '1050'),
            'WindowWidth': ('0028', '1051'),
            'RescaleIntercept': ('0028', '1052'),
            'RescaleSlope': ('0028', '1053'),
        }
        
        # Информация о реконструкции
        reconstruction_parameters = {
            'ImageType': ('0008', '0008'),
            'AcquisitionType': ('0018', '9302'),
            'ScanOptions': ('0018', '0022'),
            'ReconstructionMethod': ('0018', '9315'),  # Может не быть в старых файлах
            'IterativeReconstructionMethod': ('0018', '9769'),  # Для итеративных алгоритмов
        }
        
        # Объединяем все параметры
        all_parameters = {**safe_tags, **scan_parameters, **image_parameters, **reconstruction_parameters}
        
        # Безопасное извлечение тегов
        for key, tag_info in all_parameters.items():
            try:
                if len(tag_info) == 2:
                    # Стандартные теги
                    tag_value = dicom_data.get(tag_info, None)
                else:
                    # Теги с дополнительной логикой
                    tag_value = getattr(dicom_data, key, None)
                
                if tag_value is not None:
                    # Специальная обработка для некоторых тегов
                    if key == 'ImageType' and hasattr(tag_value, '__iter__'):
                        metadata[key] = list(tag_value)
                    elif key == 'PixelSpacing' and hasattr(tag_value, '__iter__'):
                        metadata[key] = [float(x) for x in tag_value]
                    elif key in ['KVP', 'XRayTubeCurrent', 'SliceThickness']:
                        metadata[key] = float(tag_value)
                    elif key in ['Rows', 'Columns', 'SeriesNumber', 'InstanceNumber']:
                        metadata[key] = int(tag_value)
                    else:
                        metadata[key] = tag_value
                        
            except Exception as e:
                logger.debug(f"Не удалось извлечь тег {key}: {e}")
        
        # Добавляем производные параметры
        self._calculate_derived_parameters(metadata)
        
        return metadata
    
    def _calculate_derived_parameters(self, metadata: Dict):
        """
        Вычисляет производные параметры из метаданных
        """
        # Размер пикселя (берем первое значение PixelSpacing)
        if 'PixelSpacing' in metadata and metadata['PixelSpacing']:
            metadata['PixelSize'] = metadata['PixelSpacing'][0]
        
        # mAs (если есть ток и время экспозиции)
        if 'XRayTubeCurrent' in metadata and 'ExposureTime' in metadata:
            try:
                mas = metadata['XRayTubeCurrent'] * metadata['ExposureTime'] / 1000.0
                metadata['mAs'] = mas
            except:
                pass
        
        # Определение типа реконструкции на основе ImageType или других тегов
        if 'ImageType' in metadata:
            image_type = metadata['ImageType']
            if isinstance(image_type, list):
                if any('ITERATIVE' in str(t).upper() for t in image_type):
                    metadata['ReconstructionType'] = 'Iterative'
                elif any('AI' in str(t).upper() or 'DL' in str(t).upper() for t in image_type):
                    metadata['ReconstructionType'] = 'AI/DL'
                else:
                    metadata['ReconstructionType'] = 'Standard'
    
    def _validate_image(self, image: np.ndarray, file_path: Path) -> bool:
        """
        Расширенная валидация загруженного изображения
        """
        if image is None or image.size == 0:
            logger.error(f"Пустое изображение: {file_path}")
            return False
            
        if len(image.shape) < 2:
            logger.error(f"Изображение должно быть как минимум 2D: {file_path}")
            return False
        
        # Проверка на разумные размеры
        if image.shape[0] < 64 or image.shape[1] < 64:
            logger.warning(f"Подозрительно маленькое изображение {image.shape}: {file_path}")
        
        if image.shape[0] > 2048 or image.shape[1] > 2048:
            logger.warning(f"Очень большое изображение {image.shape}: {file_path}")
        
        # Проверка диапазона HU значений
        min_val, max_val = np.min(image), np.max(image)
        if min_val < -2000 or max_val > 4000:
            logger.warning(f"Подозрительный диапазон HU [{min_val:.1f}, {max_val:.1f}]: {file_path}")
        
        # Проверка на NaN и бесконечные значения
        if np.any(np.isnan(image)):
            logger.error(f"Изображение содержит NaN значения: {file_path}")
            return False
            
        if np.any(np.isinf(image)):
            logger.error(f"Изображение содержит бесконечные значения: {file_path}")
            return False
        
        return True
    
    def validate_roi(self, roi: Tuple[int, int, int, int], image_shape: Tuple[int, int]) -> bool:
        """
        Валидация координат ROI с подробным логированием
        """
        x, y, w, h = roi
        img_h, img_w = image_shape
        
        if x < 0 or y < 0:
            logger.error(f"Отрицательные координаты ROI: x={x}, y={y}")
            return False
            
        if w <= 0 or h <= 0:
            logger.error(f"Некорректные размеры ROI: width={w}, height={h}")
            return False
            
        if x + w > img_w:
            logger.error(f"ROI выходит за правый край: x+w={x+w} > width={img_w}")
            return False
        
        if y + h > img_h:
            logger.error(f"ROI выходит за нижний край: y+h={y+h} > height={img_h}")
            return False
        
        # Проверка минимального размера ROI для статистически значимых результатов
        roi_area = w * h
        if roi_area < 100:
            logger.warning(f"Очень маленький ROI ({roi_area} пикселей), результаты могут быть неточными")
        
        return True
    
    def load_series_from_directory(self, directory: Union[str, Path], 
                                  sort_by: str = 'InstanceNumber') -> List[Tuple[np.ndarray, Dict]]:
        """
        Загружает серию DICOM файлов из директории с сортировкой
        
        Args:
            directory: Путь к директории с DICOM файлами
            sort_by: Поле для сортировки ('InstanceNumber', 'SliceLocation', 'filename')
            
        Returns:
            List[Tuple[np.ndarray, Dict]]: Список загруженных изображений с метаданными
        """
        directory = Path(directory)
        if not directory.exists():
            logger.error(f"Директория не найдена: {directory}")
            return []
        
        # Поиск DICOM файлов
        dicom_files = []
        for ext in self.supported_extensions:
            if ext:  # Для файлов с расширением
                dicom_files.extend(directory.glob(f"*{ext}"))
            else:  # Для файлов без расширения
                for file in directory.iterdir():
                    if file.is_file() and not file.suffix:
                        dicom_files.append(file)
        
        if not dicom_files:
            logger.error(f"DICOM файлы не найдены в: {directory}")
            return []
        
        logger.info(f"Найдено {len(dicom_files)} потенциальных DICOM файлов")
        
        # Загрузка файлов
        loaded_images = []
        for file_path in dicom_files:
            result = self.load_dicom_image(file_path)
            if result is not None:
                image, metadata = result
                metadata['filename'] = file_path.name
                loaded_images.append((image, metadata))
        
        if not loaded_images:
            logger.error(f"Не удалось загрузить ни одного DICOM файла из: {directory}")
            return []
        
        logger.info(f"Успешно загружено {len(loaded_images)} изображений")
        
        # Сортировка серии
        try:
            if sort_by == 'InstanceNumber':
                loaded_images.sort(key=lambda x: x[1].get('InstanceNumber', 0))
            elif sort_by == 'SliceLocation':
                loaded_images.sort(key=lambda x: x[1].get('SliceLocation', 0))
            elif sort_by == 'filename':
                loaded_images.sort(key=lambda x: x[1]['filename'])
            else:
                logger.warning(f"Неизвестный параметр сортировки: {sort_by}")
        except Exception as e:
            logger.warning(f"Не удалось отсортировать серию: {e}")
        
        return loaded_images
    
    def get_series_info(self, directory: Union[str, Path]) -> Dict:
        """
        Получает информацию о серии DICOM файлов без полной загрузки
        """
        directory = Path(directory)
        dicom_files = list(directory.glob("*.dcm")) + list(directory.glob("*.DCM"))
        
        if not dicom_files:
            return {'error': 'No DICOM files found'}
        
        # Загружаем только первый файл для получения информации о серии
        first_file = dicom_files[0]
        try:
            dicom_data = pydicom.dcmread(str(first_file), stop_before_pixels=True)
            
            series_info = {
                'num_files': len(dicom_files),
                'series_description': getattr(dicom_data, 'SeriesDescription', 'Unknown'),
                'series_number': getattr(dicom_data, 'SeriesNumber', 'Unknown'),
                'modality': getattr(dicom_data, 'Modality', 'Unknown'),
                'study_date': getattr(dicom_data, 'StudyDate', 'Unknown'),
                'pixel_spacing': getattr(dicom_data, 'PixelSpacing', None),
                'slice_thickness': getattr(dicom_data, 'SliceThickness', None),
                'kvp': getattr(dicom_data, 'KVP', None),
                'convolution_kernel': getattr(dicom_data, 'ConvolutionKernel', 'Unknown'),
            }
            
            return series_info
            
        except Exception as e:
            return {'error': f'Error reading DICOM: {str(e)}'}


# Функции для обратной совместимости
def read_dicom_series(directory, slice_range=None):
    """
    Читает серию DICOM файлов из указанной директории.
    
    Args:
        directory: Директория с DICOM файлами
        slice_range: Диапазон срезов для чтения (None = все срезы)
    
    Returns:
        Трехмерный массив изображений и метаданные
    """
    dicom_files = [f for f in os.listdir(directory) if f.endswith('.dcm')]
    dicom_files.sort()
    
    if slice_range:
        dicom_files = dicom_files[slice_range[0]:slice_range[1]]
    
    # Чтение первого файла для получения размеров
    first_slice = pydicom.dcmread(os.path.join(directory, dicom_files[0]))
    image_shape = (len(dicom_files), first_slice.Rows, first_slice.Columns)
    
    # Создание 3D массива для хранения изображений
    image_array = np.zeros(image_shape, dtype=np.float32)
    
    # Чтение всех файлов
    for i, filename in enumerate(dicom_files):
        dataset = pydicom.dcmread(os.path.join(directory, filename))
        image_array[i, :, :] = dataset.pixel_array.astype(np.float32)
        
        # Конвертация в HU, если доступны необходимые теги
        if hasattr(dataset, 'RescaleSlope') and hasattr(dataset, 'RescaleIntercept'):
            image_array[i, :, :] = image_array[i, :, :] * dataset.RescaleSlope + dataset.RescaleIntercept
    
    return image_array, first_slice


def extract_roi(image, roi_coords):
    """
    Извлекает область интереса из изображения.
    
    Args:
        image: Изображение
        roi_coords: Координаты ROI в формате (x, y, width, height)
    
    Returns:
        Вырезанная область интереса
    """
    x, y, w, h = roi_coords
    return image[y:y+h, x:x+w]


def parse_roi_coords(roi_string):
    """
    Преобразует строку координат ROI в кортеж чисел.
    
    Args:
        roi_string: Строка в формате "x,y,width,height"
    
    Returns:
        Кортеж (x, y, width, height)
    """
    if not roi_string:
        return None
    
    coords = [int(x) for x in roi_string.split(',')]
    if len(coords) != 4:
        raise ValueError("ROI должен содержать 4 значения: x, y, width, height")
    
    return tuple(coords)


# Функция для загрузки данных в новом формате
def load_data(file_path):
    """
    Загружает данные метрик из CSV-файла для визуализации
    
    Args:
        file_path: Путь к CSV-файлу с результатами
    
    Returns:
        DataFrame с данными
    """
    import pandas as pd
    
    df = pd.read_csv(file_path)
    
    # Если есть колонки 'algorithm' и 'dose_percent', переименовываем их
    if 'algorithm' in df.columns and 'Algorithm' not in df.columns:
        df['Algorithm'] = df['algorithm']
    if 'dose_percent' in df.columns and 'Dose' not in df.columns:
        df['Dose'] = df['dose_percent']
    
    # Если нет колонок Algorithm и Dose, пытаемся извлечь из file_path
    if 'Algorithm' not in df.columns or 'Dose' not in df.columns:
        if 'file_path' in df.columns:
            # Пытаемся извлечь из пути файла
            df[['Dose_str', 'Algorithm']] = df['file_path'].str.extract(r'Dose(\d+)pct_(.+?)/')
            if 'Dose_str' in df.columns:
                df['Dose'] = pd.to_numeric(df['Dose_str'], errors='coerce')
    
    return df


def get_series_info(directory):
    """
    Получает информацию о серии DICOM файлов
    """
    loader = DicomLoader()
    return loader.get_series_info(directory)
