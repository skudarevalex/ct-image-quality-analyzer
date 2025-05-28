"""
Модуль для работы с данными
"""

try:
    from .loaders import load_dicom_series, get_series_info
    
    __all__ = [
        'load_dicom_series',
        'get_series_info'
    ]
    
except ImportError as e:
    print(f"Warning: Could not import data functions: {e}")
    __all__ = []