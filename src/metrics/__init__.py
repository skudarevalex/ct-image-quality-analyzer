"""
Модуль для расчета различных метрик качества КТ-изображений
"""

try:
    # Традиционные метрики
    from .traditional import calculate_noise, calculate_cnr, calculate_snr
    
    # Структурные метрики
    from .structural import calculate_ssim, calculate_ms_ssim, calculate_rmse
    
    # Шумовые характеристики
    from .noise import calculate_nps, analyze_nps_characteristics
    
    # Функции передачи
    from .transfer import calculate_mtf_edge, calculate_mtf_wire, calculate_ttf
    
    # Индекс обнаружения
    from .detectability import calculate_detectability_index
    
    __all__ = [
        # Традиционные метрики
        'calculate_noise', 'calculate_cnr', 'calculate_snr',
        
        # Структурные метрики
        'calculate_ssim', 'calculate_ms_ssim', 'calculate_rmse',
        
        # Шумовые характеристики
        'calculate_nps', 'analyze_nps_characteristics',
        
        # Функции передачи
        'calculate_mtf_edge', 'calculate_mtf_wire', 'calculate_ttf',
        
        # Индекс обнаружения
        'calculate_detectability_index'
    ]
    
except ImportError as e:
    print(f"Warning: Could not import all metrics functions: {e}")
    __all__ = []