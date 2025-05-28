"""
Модуль для анализа КТ-изображений
"""

try:
    from .phantom import PhantomAnalyzer
    from .clinical import ClinicalAnalyzer
    
    __all__ = [
        'PhantomAnalyzer',
        'ClinicalAnalyzer'
    ]
    
except ImportError as e:
    print(f"Warning: Could not import analysis classes: {e}")
    __all__ = []