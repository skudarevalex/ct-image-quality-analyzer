"""
CT Image Quality Analysis Framework

Фреймворк для комплексной оценки качества КТ-изображений при использовании 
различных алгоритмов реконструкции и доз облучения.
"""

__version__ = "0.1.0"
__author__ = "Alexey Skudarev"
__email__ = "skudarevalex@gmail.com"

# Импорт основных классов для удобства использования
try:
    from .analysis.phantom import PhantomAnalyzer
    from .analysis.clinical import ClinicalAnalyzer
    
    # Экспорт для внешнего использования
    __all__ = [
        'PhantomAnalyzer',
        'ClinicalAnalyzer'
    ]
except ImportError:
    # В случае проблем с импортом, продолжаем без ошибок
    __all__ = []