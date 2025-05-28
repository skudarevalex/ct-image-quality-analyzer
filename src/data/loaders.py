"""
Модуль для загрузки DICOM и других данных.
Содержит функции для чтения серий DICOM изображений и извлечения областей интереса (ROI).
"""

import os
import numpy as np
import pydicom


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
