#!/usr/bin/env python3
"""
Скрипт для запуска анализа качества фантомных КТ изображений
Поддерживает различные алгоритмы реконструкции и уровни дозы
"""

import argparse
import logging
import sys
from pathlib import Path
import yaml
import json
from datetime import datetime
from typing import Dict, List, Optional

# Добавляем путь к модулям проекта
sys.path.append(str(Path(__file__).parent.parent))

try:
    from src.analysis.phantom import PhantomAnalyzer
    from src.data.loaders import DicomLoader
    from src.visualization.plots import save_slice_images_with_roi
except ImportError as e:
    print(f"Ошибка импорта модулей: {e}")
    print("Убедитесь, что проект установлен: pip install -e .")
    sys.exit(1)

def setup_logging(log_level: str = "INFO") -> None:
    """Настройка системы логирования"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("phantom_analysis.log")
        ]
    )

def load_config(config_path: Optional[str] = None) -> Dict:
    """Загрузка конфигурационного файла"""
    if config_path and Path(config_path).exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logging.warning(f"Не удалось загрузить конфиг {config_path}: {e}")
    
    # Конфигурация по умолчанию
    return {
        'analysis': {
            'default_pixel_size': 0.488,
            'default_metrics': ['noise', 'cnr', 'ssim', 'msssim', 'rmse']
        },
        'roi': {
            'phantom': {
                'signal': [200, 200, 30, 30],
                'background': [250, 200, 30, 30],
                'metrics': [150, 150, 200, 200],
                'edge': [200, 100, 30, 30],
                'wire': [250, 250, 40, 40]
            }
        }
    }

def parse_roi_string(roi_str: str) -> List[int]:
    """Парсинг строки ROI координат"""
    try:
        return [int(x.strip()) for x in roi_str.split(',')]
    except:
        raise ValueError(f"Некорректный формат ROI: {roi_str}. Ожидается: x,y,width,height")

def validate_directories(reference_dir: str, test_dir: str) -> bool:
    """Валидация входных директорий"""
    ref_path = Path(reference_dir)
    test_path = Path(test_dir)
    
    if not ref_path.exists():
        logging.error(f"Референсная директория не найдена: {reference_dir}")
        return False
    
    if not test_path.exists():
        logging.error(f"Тестовая директория не найдена: {test_dir}")
        return False
    
    # Проверка наличия DICOM файлов
    ref_dicoms = list(ref_path.rglob("*.dcm")) + list(ref_path.rglob("*.DCM"))
    test_dicoms = list(test_path.rglob("*.dcm")) + list(test_path.rglob("*.DCM"))
    
    if not ref_dicoms:
        logging.error(f"DICOM файлы не найдены в референсной директории: {reference_dir}")
        return False
    
    if not test_dicoms:
        logging.error(f"DICOM файлы не найдены в тестовой директории: {test_dir}")
        return False
    
    logging.info(f"Найдено {len(ref_dicoms)} референсных и {len(test_dicoms)} тестовых DICOM файлов")
    return True

def load_images_from_directory(directory: str, loader: DicomLoader, 
                              slice_range: Optional[str] = None) -> List[Dict]:
    """Загрузка изображений из директории"""
    try:
        # Загрузка серии
        images = loader.load_series_from_directory(directory, sort_by='InstanceNumber')
        
        if not images:
            logging.error(f"Не удалось загрузить изображения из: {directory}")
            return []
        
        # Применение диапазона срезов если указан
        if slice_range:
            try:
                start, end = map(int, slice_range.split(','))
                if 0 <= start < len(images) and start < end <= len(images):
                    images = images[start:end]
                    logging.info(f"Применен диапазон срезов [{start}:{end}]")
                else:
                    logging.warning(f"Некорректный диапазон срезов: {slice_range}")
            except:
                logging.warning(f"Не удалось распарсить диапазон срезов: {slice_range}")
        
        # Преобразование в нужный формат
        formatted_images = []
        for image, metadata in images:
            formatted_images.append({
                'image': image,
                'metadata': metadata,
                'file_path': metadata.get('filename', 'Unknown')
            })
        
        logging.info(f"Загружено {len(formatted_images)} изображений из {directory}")
        return formatted_images
        
    except Exception as e:
        logging.error(f"Ошибка при загрузке изображений из {directory}: {str(e)}")
        return []

def create_roi_config(args) -> Dict:
    """Создание конфигурации ROI из аргументов командной строки"""
    roi_config = {}
    
    if args.signal_roi:
        roi_config['signal'] = tuple(parse_roi_string(args.signal_roi))
    
    if args.background_roi:
        roi_config['background'] = tuple(parse_roi_string(args.background_roi))
    
    if args.metrics_roi:
        roi_config['metrics'] = tuple(parse_roi_string(args.metrics_roi))
    
    if args.use_wire_mtf and args.wire_roi:
        roi_config['wire'] = tuple(parse_roi_string(args.wire_roi))
    elif args.edge_roi:
        roi_config['edge'] = tuple(parse_roi_string(args.edge_roi))
    
    return roi_config

def create_output_structure(output_dir: str) -> Dict[str, Path]:
    """Создание структуры выходных папок"""
    output_path = Path(output_dir)
    
    paths = {
        'base': output_path,
        'csv': output_path / 'csv' / 'phantoms',
        'figures': output_path / 'figures' / 'phantoms',
        'slices': output_path / 'figures' / 'phantoms' / 'slices',
        'reports': output_path / 'reports'
    }
    
    # Создание всех папок
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    
    return paths

def save_analysis_info(output_paths: Dict[str, Path], args, roi_config: Dict, 
                      results_summary: Dict) -> None:
    """Сохранение информации об анализе"""
    try:
        analysis_info = {
            'analysis_timestamp': datetime.now().isoformat(),
            'script_version': '1.0.0',
            'parameters': {
                'reference_dir': args.reference,
                'test_dir': args.test,
                'pixel_size': args.pixel_size,
                'metrics': args.metrics.split(',') if args.metrics else [],
                'slice_range': args.slice_range,
                'use_wire_mtf': args.use_wire_mtf,
            },
            'roi_config': {k: list(v) for k, v in roi_config.items()},
            'results_summary': results_summary
        }
        
        # Сохранение в JSON
        info_file = output_paths['reports'] / 'analysis_info.json'
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_info, f, indent=2, ensure_ascii=False)
        
        logging.info(f"Информация об анализе сохранена: {info_file}")
        
    except Exception as e:
        logging.error(f"Ошибка при сохранении информации об анализе: {str(e)}")

def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(
        description="Анализ качества фантомных КТ изображений",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:

Базовый анализ:
    python run_phantom_analysis.py --reference data/raw/phantoms/reference --test data/raw/phantoms/test --output data/results/phantom_analysis

Анализ с кастомными ROI:
    python run_phantom_analysis.py --reference data/raw/phantoms/reference --test data/raw/phantoms/test --output data/results --signal_roi 200,200,30,30 --background_roi 250,200,30,30

Анализ с MTF по проволоке:
    python run_phantom_analysis.py --reference data/raw/phantoms/reference --test data/raw/phantoms/test --output data/results --use_wire_mtf --wire_roi 250,250,40,40

Анализ с определенными метриками:
    python run_phantom_analysis.py --reference data/raw/phantoms/reference --test data/raw/phantoms/test --output data/results --metrics "noise,cnr,ssim,rmse"
        """
    )
    
    # Обязательные аргументы
    parser.add_argument('--reference', '-r', required=True,
                       help='Путь к директории с референсными изображениями')
    parser.add_argument('--test', '-t', required=True,
                       help='Путь к директории с тестовыми изображениями')
    parser.add_argument('--output', '-o', required=True,
                       help='Путь для сохранения результатов')
    
    # ROI параметры
    parser.add_argument('--signal_roi', 
                       help='ROI для сигнала (x,y,width,height), например: 200,200,30,30')
    parser.add_argument('--background_roi',
                       help='ROI для фона (x,y,width,height), например: 250,200,30,30')
    parser.add_argument('--metrics_roi',
                       help='ROI для структурных метрик (x,y,width,height), например: 150,150,200,200')
    parser.add_argument('--edge_roi',
                       help='ROI с краем для MTF (x,y,width,height), например: 200,100,30,30')
    parser.add_argument('--wire_roi',
                       help='ROI с проволокой для MTF (x,y,width,height), например: 250,250,40,40')
    
    # MTF параметры
    parser.add_argument('--use_wire_mtf', action='store_true',
                       help='Использовать расчет MTF по проволоке (требует --wire_roi)')
    
    # Параметры анализа
    parser.add_argument('--pixel_size', type=float, default=0.488,
                       help='Размер пикселя в мм (по умолчанию: 0.488)')
    parser.add_argument('--metrics', 
                       help='Список метрик через запятую (например: noise,cnr,ssim,msssim,rmse)')
    parser.add_argument('--slice_range',
                       help='Диапазон срезов для обработки (start,end), например: 5,15')
    
    # Дополнительные опции
    parser.add_argument('--config', help='Путь к конфигурационному файлу')
    parser.add_argument('--log_level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Уровень логирования')
    parser.add_argument('--create_plots', action='store_true',
                       help='Создавать изображения срезов с ROI')
    
    args = parser.parse_args()
    
    # Настройка логирования
    setup_logging(args.log_level)
    
    logging.info("Запуск анализа фантомных КТ изображений")
    logging.info(f"Параметры: {vars(args)}")
    
    try:
        # Загрузка конфигурации
        config = load_config(args.config)
        
        # Валидация входных директорий
        if not validate_directories(args.reference, args.test):
            sys.exit(1)
        
        # Создание структуры выходных папок
        output_paths = create_output_structure(args.output)
        logging.info(f"Результаты будут сохранены в: {output_paths['base']}")
        
        # Создание конфигурации ROI
        roi_config = create_roi_config(args)
        
        # Применение ROI по умолчанию если не указаны
        default_rois = config['roi']['phantom']
        for roi_name, default_roi in default_rois.items():
            if roi_name not in roi_config:
                roi_config[roi_name] = tuple(default_roi)
                logging.info(f"Используется ROI по умолчанию для {roi_name}: {default_roi}")
        
        # Определение метрик для анализа
        if args.metrics:
            metrics_list = [m.strip() for m in args.metrics.split(',')]
        else:
            metrics_list = config['analysis']['default_metrics']
        
        logging.info(f"Метрики для анализа: {metrics_list}")
        logging.info(f"ROI конфигурация: {roi_config}")
        
        # Инициализация загрузчика и анализатора
        loader = DicomLoader()
        analyzer = PhantomAnalyzer(config, args.pixel_size)
        
        # Загрузка референсных изображений
        logging.info("Загрузка референсных изображений...")
        reference_images = load_images_from_directory(args.reference, loader, args.slice_range)
        
        if not reference_images:
            logging.error("Не удалось загрузить референсные изображения")
            sys.exit(1)
        
        # Загрузка тестовых изображений
        logging.info("Загрузка тестовых изображений...")
        
        # Поиск всех подпапок в тестовой директории
        test_path = Path(args.test)
        test_subdirs = [d for d in test_path.iterdir() if d.is_dir()]
        
        if not test_subdirs:
            # Если подпапок нет, загружаем из основной папки
            test_images = load_images_from_directory(args.test, loader, args.slice_range)
        else:
            # Загружаем из всех подпапок
            test_images = []
            for subdir in test_subdirs:
                subdir_images = load_images_from_directory(str(subdir), loader, args.slice_range)
                # Добавляем информацию о подпапке в путь файла
                for img_data in subdir_images:
                    img_data['file_path'] = f"{subdir.name}/{img_data['file_path']}"
                test_images.extend(subdir_images)
        
        if not test_images:
            logging.error("Не удалось загрузить тестовые изображения")
            sys.exit(1)
        
        logging.info(f"Загружено {len(reference_images)} референсных и {len(test_images)} тестовых изображений")
        
        # Запуск анализа
        logging.info("Начало анализа изображений...")
        results = analyzer.analyze_phantom_series(
            reference_images, test_images, roi_config, metrics_list
        )
        
        if not results:
            logging.error("Анализ не дал результатов")
            sys.exit(1)
        
        logging.info(f"Анализ завершен. Получено {len(results)} результатов")
        
        # Сохранение результатов в CSV
        csv_saved = analyzer.save_results_to_csv(
            output_paths['csv'], 
            'phantom_metrics_results.csv'
        )
        
        if not csv_saved:
            logging.error("Не удалось сохранить результаты в CSV")
            sys.exit(1)
        
        # Создание изображений срезов с ROI (если запрошено)
        if args.create_plots:
            logging.info("Создание изображений срезов с ROI...")
            try:
                # Сохраняем первое референсное изображение с ROI
                if reference_images:
                    save_slice_images_with_roi(
                        reference_images[0]['image'],
                        roi_config,
                        output_paths['slices'],
                        "reference_image_with_roi.png",
                        title="Референсное изображение с ROI"
                    )
                
                # Сохраняем несколько тестовых изображений
                for i, test_data in enumerate(test_images[:3]):  # Первые 3 изображения
                    algorithm = test_data.get('file_path', f'test_{i}').replace('/', '_')
                    save_slice_images_with_roi(
                        test_data['image'],
                        roi_config,
                        output_paths['slices'],
                        f"{algorithm}_with_roi.png",
                        title=f"Тестовое изображение: {algorithm}"
                    )
                
                logging.info(f"Изображения срезов сохранены в: {output_paths['slices']}")
                
            except Exception as e:
                logging.warning(f"Не удалось создать изображения срезов: {str(e)}")
        
        # Получение сводной статистики
        summary = analyzer.get_summary_statistics()
        
        # Сравнение алгоритмов
        comparison_results = analyzer.compare_algorithms('FBP', 100)
        
        # Расчет потенциала снижения дозы
        dose_reduction_results = analyzer.calculate_dose_reduction_potential('FBP', 100)
        
        # Сохранение дополнительной информации
        save_analysis_info(output_paths, args, roi_config, summary)
        
        # Сохранение сравнительного анализа
        try:
            with open(output_paths['reports'] / 'algorithm_comparison.json', 'w', encoding='utf-8') as f:
                json.dump(comparison_results, f, indent=2, ensure_ascii=False)
            
            with open(output_paths['reports'] / 'dose_reduction_analysis.json', 'w', encoding='utf-8') as f:
                json.dump(dose_reduction_results, f, indent=2, ensure_ascii=False)
                
            logging.info("Сравнительный анализ сохранен в папке reports")
            
        except Exception as e:
            logging.warning(f"Не удалось сохранить сравнительный анализ: {str(e)}")
        
        # Вывод сводной информации
        logging.info("=== РЕЗУЛЬТАТЫ АНАЛИЗА ===")
        logging.info(f"Общее количество изображений: {summary.get('total_images', 0)}")
        logging.info(f"Алгоритмы: {', '.join(summary.get('algorithms', []))}")
        logging.info(f"Уровни дозы: {summary.get('dose_levels', [])}")
        logging.info(f"Рассчитанные метрики: {', '.join(summary.get('metrics_calculated', []))}")
        
        # Вывод информации о потенциале снижения дозы
        if 'algorithm_results' in dose_reduction_results:
            logging.info("\n=== ПОТЕНЦИАЛ СНИЖЕНИЯ ДОЗЫ ===")
            for algorithm, data in dose_reduction_results['algorithm_results'].items():
                reduction = data.get('dose_reduction_potential_percent', 0)
                min_dose = data.get('min_acceptable_dose_percent', 100)
                logging.info(f"{algorithm}: {reduction:.1f}% снижения дозы (мин. доза: {min_dose}%)")
        
        logging.info(f"\nВсе результаты сохранены в: {output_paths['base']}")
        logging.info("Анализ завершен успешно!")
        
    except KeyboardInterrupt:
        logging.info("Анализ прерван пользователем")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Критическая ошибка при анализе: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
