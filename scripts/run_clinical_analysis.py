#!/usr/bin/env python
"""
Скрипт для запуска анализа клинических исследований.

Пример использования:
    python run_clinical_analysis.py --reference /path/to/reference \
                                   --test /path/to/test \
                                   --output /path/to/output \
                                   --target_organ liver
"""

import os
import sys
import argparse
import glob
import json

# Добавляем родительскую директорию в путь для импорта
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.analysis.clinical import process_clinical_studies


def find_patient_dirs(base_dir):
    """
    Находит директории пациентов в указанной базовой директории.
    
    Args:
        base_dir: Базовая директория для поиска
    
    Returns:
        Словарь {patient_id: путь_к_директории}
    """
    patient_dirs = {}
    
    if os.path.exists(base_dir):
        for item in os.listdir(base_dir):
            item_path = os.path.join(base_dir, item)
            if os.path.isdir(item_path):
                # Проверяем, содержит ли директория DICOM файлы или поддиректории с ними
                has_dicoms = any(file.endswith('.dcm') for file in os.listdir(item_path) if os.path.isfile(os.path.join(item_path, file)))
                
                if has_dicoms:
                    patient_dirs[item] = item_path
                else:
                    # Проверяем поддиректории
                    for subitem in os.listdir(item_path):
                        subitem_path = os.path.join(item_path, subitem)
                        if os.path.isdir(subitem_path) and any(file.endswith('.dcm') for file in os.listdir(subitem_path) if os.path.isfile(os.path.join(subitem_path, file))):
                            patient_dirs[item] = item_path
                            break
    
    return patient_dirs


def find_protocol_dirs(patient_base_dir):
    """
    Находит директории протоколов для указанного пациента.
    
    Args:
        patient_base_dir: Базовая директория пациента
    
    Returns:
        Словарь {protocol_name: путь_к_директории}
    """
    protocol_dirs = {}
    
    if os.path.exists(patient_base_dir):
        # Проверяем, содержит ли директория напрямую DICOM файлы
        if any(file.endswith('.dcm') for file in os.listdir(patient_base_dir) if os.path.isfile(os.path.join(patient_base_dir, file))):
            # Используем имя директории как протокол
            protocol_name = os.path.basename(patient_base_dir)
            protocol_dirs[protocol_name] = patient_base_dir
        else:
            # Проверяем поддиректории
            for item in os.listdir(patient_base_dir):
                item_path = os.path.join(patient_base_dir, item)
                if os.path.isdir(item_path) and any(file.endswith('.dcm') for file in os.listdir(item_path) if os.path.isfile(os.path.join(item_path, file))):
                    protocol_dirs[item] = item_path
    
    return protocol_dirs


def main():
    parser = argparse.ArgumentParser(description='Анализ клинических исследований КТ')
    
    parser.add_argument('--reference', type=str, required=True,
                        help='Путь к директории с референсными DICOM файлами')
    
    parser.add_argument('--test', type=str, required=True,
                        help='Путь к директории с тестовыми DICOM файлами')
    
    parser.add_argument('--output', type=str, required=True,
                        help='Путь для сохранения результатов')
    
    parser.add_argument('--target_organ', type=str, choices=['liver', 'lung'], default='liver',
                        help='Целевой орган (liver или lung)')
    
    parser.add_argument('--slice_range', type=str, default=None,
                        help='Диапазон срезов для обработки в формате start,end')
    
    args = parser.parse_args()
    
    # Проверка существования директорий
    if not os.path.exists(args.reference):
        print(f"Ошибка: референсная директория {args.reference} не существует")
        return 1
    
    if not os.path.exists(args.test):
        print(f"Ошибка: тестовая директория {args.test} не существует")
        return 1
    
    # Создание выходной директории, если она не существует
    os.makedirs(args.output, exist_ok=True)
    
    # Парсинг диапазона срезов
    slice_range = None
    if args.slice_range:
        try:
            start, end = map(int, args.slice_range.split(','))
            slice_range = (start, end)
        except ValueError:
            print("Ошибка: неверный формат диапазона срезов. Используйте формат start,end")
            return 1
    
    # Поиск пациентов
    reference_patients = find_patient_dirs(args.reference)
    
    if not reference_patients:
        print(f"Ошибка: не найдены директории пациентов в {args.reference}")
        return 1
    
    print(f"Найдено {len(reference_patients)} пациентов в референсной директории.")
    
    # Создаем структуру данных для тестовых директорий
    test_dirs = {}
    
    for patient_id in reference_patients:
        patient_test_dir = os.path.join(args.test, patient_id)
        
        if os.path.exists(patient_test_dir):
            protocol_dirs = find_protocol_dirs(patient_test_dir)
            
            if protocol_dirs:
                test_dirs[patient_id] = protocol_dirs
    
    if not test_dirs:
        print(f"Ошибка: не найдены соответствующие тестовые директории в {args.test}")
        return 1
    
    # Сохраняем структуру данных в JSON для отладки
    with open(os.path.join(args.output, 'data_structure.json'), 'w') as f:
        json.dump({
            'reference': reference_patients,
            'test': {k: {k2: v2 for k2, v2 in v.items()} for k, v in test_dirs.items()}
        }, f, indent=4)
    
    print(f"Структура данных сохранена в {os.path.join(args.output, 'data_structure.json')}")
    
    # Запуск обработки
    process_clinical_studies(
        reference_patients,
        test_dirs,
        args.output,
        args.target_organ,
        slice_range
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
