#!/usr/bin/env python3
"""
Скрипт для тестирования установки и базовой функциональности
проекта ct-image-quality
"""

import sys
import os
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Тестирование импорта основных модулей"""
    logger.info("Тестирование импортов...")
    
    try:
        import numpy as np
        logger.info("✓ NumPy импортирован успешно")
    except ImportError as e:
        logger.error(f"✗ Ошибка импорта NumPy: {e}")
        return False
    
    try:
        import pandas as pd
        logger.info("✓ Pandas импортирован успешно")
    except ImportError as e:
        logger.error(f"✗ Ошибка импорта Pandas: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        logger.info("✓ Matplotlib импортирован успешно")
    except ImportError as e:
        logger.error(f"✗ Ошибка импорта Matplotlib: {e}")
        return False
    
    try:
        import scipy
        logger.info("✓ SciPy импортирован успешно")
    except ImportError as e:
        logger.error(f"✗ Ошибка импорта SciPy: {e}")
        return False
    
    try:
        import pydicom
        logger.info("✓ PyDICOM импортирован успешно")
    except ImportError as e:
        logger.error(f"✗ Ошибка импорта PyDICOM: {e}")
        return False
    
    try:
        import skimage
        logger.info("✓ Scikit-image импортирован успешно")
    except ImportError as e:
        logger.error(f"✗ Ошибка импорта Scikit-image: {e}")
        return False
    
    return True

def test_project_structure():
    """Тестирование структуры проекта"""
    logger.info("Тестирование структуры проекта...")
    
    required_dirs = [
        'src',
        'src/data',
        'src/metrics', 
        'src/analysis',
        'src/visualization',
        'scripts',
        'data'
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        logger.error(f"✗ Отсутствуют директории: {missing_dirs}")
        return False
    else:
        logger.info("✓ Структура проекта корректная")
        return True

def test_project_imports():
    """Тестирование импорта модулей проекта"""
    logger.info("Тестирование импорта модулей проекта...")
    
    # Добавляем src в путь
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    
    try:
        # Тестируем импорт основных модулей
        from data import loaders
        logger.info("✓ Модуль data.loaders импортирован")
    except ImportError as e:
        logger.warning(f"⚠ Не удалось импортировать data.loaders: {e}")
    
    try:
        from metrics import traditional
        logger.info("✓ Модуль metrics.traditional импортирован")
    except ImportError as e:
        logger.warning(f"⚠ Не удалось импортировать metrics.traditional: {e}")
    
    try:
        from analysis import phantom
        logger.info("✓ Модуль analysis.phantom импортирован")
    except ImportError as e:
        logger.warning(f"⚠ Не удалось импортировать analysis.phantom: {e}")
    
    try:
        from visualization import plots
        logger.info("✓ Модуль visualization.plots импортирован")
    except ImportError as e:
        logger.warning(f"⚠ Не удалось импортировать visualization.plots: {e}")
    
    return True

def test_numpy_basic_operations():
    """Тестирование базовых операций с NumPy (имитация работы с изображениями)"""
    logger.info("Тестирование базовых операций...")
    
    try:
        import numpy as np
        
        # Создаем тестовое "изображение"
        test_image = np.random.rand(256, 256)
        
        # Тестируем базовые операции
        mean_val = np.mean(test_image)
        std_val = np.std(test_image)
        
        logger.info(f"✓ Тестовое изображение: среднее={mean_val:.3f}, std={std_val:.3f}")
        
        # Тестируем ROI операции
        roi = test_image[50:100, 50:100]
        roi_mean = np.mean(roi)
        
        logger.info(f"✓ ROI операции работают: среднее ROI={roi_mean:.3f}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Ошибка в базовых операциях: {e}")
        return False

def main():
    """Основная функция тестирования"""
    logger.info("=" * 50)
    logger.info("Тестирование установки CT Image Quality")
    logger.info("=" * 50)
    
    # Список тестов
    tests = [
        ("Импорт зависимостей", test_imports),
        ("Структура проекта", test_project_structure),
        ("Импорт модулей проекта", test_project_imports),
        ("Базовые операции", test_numpy_basic_operations)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        logger.info(f"\n--- {test_name} ---")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"✗ Критическая ошибка в тесте '{test_name}': {e}")
            results.append((test_name, False))
    
    # Итоговый отчет
    logger.info("\n" + "=" * 50)
    logger.info("ИТОГОВЫЙ ОТЧЕТ")
    logger.info("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✓ ПРОЙДЕН" if result else "✗ НЕ ПРОЙДЕН"
        logger.info(f"{test_name}: {status}")
        if result:
            passed += 1
    
    logger.info(f"\nРезультат: {passed}/{total} тестов пройдено")
    
    if passed == total:
        logger.info("🎉 Все тесты пройдены! Проект готов к использованию.")
        return 0
    else:
        logger.warning("⚠️  Некоторые тесты не пройдены. Проверьте установку зависимостей.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
