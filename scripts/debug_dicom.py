# Полный исправленный scripts/debug_dicom.py

#!/usr/bin/env python3
"""
Скрипт отладки для анализа DICOM файлов фантома Philips
Помогает определить правильные координаты ROI и размер пикселя
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pydicom
from scipy import ndimage
import argparse

# Добавляем путь к модулям проекта
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

try:
    from src.data.loaders import DicomLoader
except ImportError:
    print("Ошибка импорта модулей. Убедитесь, что проект установлен: pip install -e .")
    print("Попробуйте: pip install -e .")
    sys.exit(1)

def analyze_phantom_structure(image_path, output_dir="data/debug"):
    """
    Анализирует структуру фантома Philips и предлагает оптимальные ROI координаты
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Загрузка DICOM изображения
    loader = DicomLoader()
    result = loader.load_dicom_image(image_path)
    
    if result is None:
        print(f"Ошибка загрузки DICOM файла: {image_path}")
        return None
    
    image, metadata = result
    
    print("=== АНАЛИЗ DICOM МЕТАДАННЫХ ===")
    print(f"Размер изображения: {image.shape}")
    
    # Извлечение pixel spacing
    pixel_spacing = metadata.get('PixelSpacing', None)
    if pixel_spacing:
        pixel_size = float(pixel_spacing[0])  # Предполагаем квадратные пиксели
        print(f"Pixel Spacing: {pixel_spacing}")
        print(f"Размер пикселя: {pixel_size:.4f} мм")
    else:
        pixel_size = 0.488  # Значение по умолчанию для Philips Head Phantom
        print(f"Pixel Spacing не найден, используется значение по умолчанию: {pixel_size} мм")
    
    # Анализ статистики изображения
    print(f"\n=== СТАТИСТИКА ИЗОБРАЖЕНИЯ ===")
    print(f"Минимальное значение HU: {np.min(image):.1f}")
    print(f"Максимальное значение HU: {np.max(image):.1f}")
    print(f"Среднее значение HU: {np.mean(image):.1f}")
    print(f"Стандартное отклонение HU: {np.std(image):.1f}")
    
    # Анализ структуры фантома
    analyze_phantom_regions(image, pixel_size, output_path)
    
    return {
        'image': image,
        'metadata': metadata,
        'pixel_size': pixel_size,
        'image_path': image_path
    }

def analyze_phantom_regions(image, pixel_size, output_path):
    """
    Анализирует регионы фантома и предлагает координаты ROI
    """
    print(f"\n=== АНАЛИЗ РЕГИОНОВ ФАНТОМА ===")
    
    # Создание карты изображения с контурами
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Исходное изображение
    im1 = axes[0,0].imshow(image, cmap='gray', vmin=-50, vmax=150)
    axes[0,0].set_title('Исходное изображение фантома')
    axes[0,0].grid(True, alpha=0.3)
    plt.colorbar(im1, ax=axes[0,0])
    
    # 2. Гистограмма HU значений
    axes[0,1].hist(image.flatten(), bins=100, alpha=0.7)
    axes[0,1].set_xlabel('HU значения')
    axes[0,1].set_ylabel('Количество пикселей')
    axes[0,1].set_title('Гистограмма HU значений')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Детекция областей различной плотности
    # Поиск вставок LEXAN/Acrylic (яркие области ~120 HU)
    lexan_mask = (image > 80) & (image < 160)
    lexan_regions = ndimage.label(lexan_mask)[0]
    
    # Поиск водных областей (~0 HU)
    water_mask = (image > -20) & (image < 20)
    water_regions = ndimage.label(water_mask)[0]
    
    # Визуализация масок
    combined_mask = np.zeros_like(image)
    combined_mask[lexan_mask] = 1  # LEXAN - красный
    combined_mask[water_mask] = 0.5  # Вода - зеленый
    
    im3 = axes[1,0].imshow(combined_mask, cmap='RdYlGn', alpha=0.7)
    axes[1,0].imshow(image, cmap='gray', alpha=0.3, vmin=-50, vmax=150)
    axes[1,0].set_title('Детекция областей\n(Красный=LEXAN, Зеленый=Вода)')
    plt.colorbar(im3, ax=axes[1,0])
    
    # 4. Предложение ROI координат
    suggest_roi_coordinates(image, axes[1,1], pixel_size)
    
    plt.tight_layout()
    plt.savefig(output_path / 'phantom_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Анализ сохранен в: {output_path / 'phantom_analysis.png'}")
    
    # Анализ центра масс для вставок
    analyze_inserts(image, pixel_size)

def suggest_roi_coordinates(image, ax, pixel_size):
    """
    Предлагает оптимальные координаты ROI на основе анализа изображения
    """
    h, w = image.shape
    
    # Поиск центра фантома
    # Создаем маску для фантома (исключаем воздух)
    phantom_mask = image > -500
    
    # Находим центр масс фантома
    center_y, center_x = ndimage.center_of_mass(phantom_mask)
    
    # Предлагаемые ROI
    roi_size = 30  # размер ROI в пикселях
    
    # ROI для сигнала (LEXAN вставка)
    signal_x = int(center_x + 60)  # Смещение для вставки
    signal_y = int(center_y)
    signal_roi = (signal_x, signal_y, roi_size, roi_size)
    
    # ROI для фона (вода)
    background_x = int(center_x - 60)
    background_y = int(center_y)
    background_roi = (background_x, background_y, roi_size, roi_size)
    
    # ROI для метрик (большая область)
    metrics_size = 150
    metrics_x = int(center_x - metrics_size//2)
    metrics_y = int(center_y - metrics_size//2)
    metrics_roi = (metrics_x, metrics_y, metrics_size, metrics_size)
    
    # Визуализация предлагаемых ROI
    ax.imshow(image, cmap='gray', vmin=-50, vmax=150)
    
    # Рисуем ROI
    from matplotlib.patches import Rectangle
    
    # Signal ROI - красный
    signal_rect = Rectangle((signal_x, signal_y), roi_size, roi_size, 
                           linewidth=2, edgecolor='red', facecolor='none', label='Signal ROI')
    ax.add_patch(signal_rect)
    
    # Background ROI - синий
    bg_rect = Rectangle((background_x, background_y), roi_size, roi_size, 
                       linewidth=2, edgecolor='blue', facecolor='none', label='Background ROI')
    ax.add_patch(bg_rect)
    
    # Metrics ROI - зеленый
    metrics_rect = Rectangle((metrics_x, metrics_y), metrics_size, metrics_size, 
                            linewidth=2, edgecolor='green', facecolor='none', label='Metrics ROI')
    ax.add_patch(metrics_rect)
    
    ax.set_title('Предлагаемые ROI координаты')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Выводим координаты
    print(f"\n=== ПРЕДЛАГАЕМЫЕ ROI КООРДИНАТЫ ===")
    print(f"Signal ROI (LEXAN): {signal_roi} (x,y,w,h)")
    print(f"Background ROI (вода): {background_roi} (x,y,w,h)")
    print(f"Metrics ROI (большая область): {metrics_roi} (x,y,w,h)")
    
    # Анализ значений в ROI
    signal_values = image[signal_y:signal_y+roi_size, signal_x:signal_x+roi_size]
    bg_values = image[background_y:background_y+roi_size, background_x:background_x+roi_size]
    
    print(f"\nСтатистика Signal ROI:")
    print(f"  Среднее HU: {np.mean(signal_values):.1f}")
    print(f"  Стд. откл.: {np.std(signal_values):.1f}")
    
    print(f"\nСтатистика Background ROI:")
    print(f"  Среднее HU: {np.mean(bg_values):.1f}")
    print(f"  Стд. откл.: {np.std(bg_values):.1f}")
    
    cnr = abs(np.mean(signal_values) - np.mean(bg_values)) / np.std(bg_values)
    print(f"\nРасчетный CNR: {cnr:.2f}")

def analyze_inserts(image, pixel_size):
    """
    Детальный анализ вставок фантома
    """
    print(f"\n=== АНАЛИЗ ВСТАВОК ФАНТОМА ===")
    
    # Поиск вставок по HU значениям
    # LEXAN/Acrylic: ~120 HU
    # PE (Polyethylene): ~-90 HU
    # Вода: ~0 HU
    
    lexan_mask = (image > 80) & (image < 160)
    pe_mask = (image > -120) & (image < -60)
    water_mask = (image > -20) & (image < 20)
    
    # Подсчет пикселей каждого типа
    lexan_pixels = np.sum(lexan_mask)
    pe_pixels = np.sum(pe_mask)
    water_pixels = np.sum(water_mask)
    
    print(f"LEXAN/Acrylic пиксели: {lexan_pixels}")
    print(f"PE пиксели: {pe_pixels}")
    print(f"Водные пиксели: {water_pixels}")
    
    # Расчет средних значений для каждого материала
    if lexan_pixels > 0:
        lexan_mean = np.mean(image[lexan_mask])
        lexan_std = np.std(image[lexan_mask])
        print(f"LEXAN: {lexan_mean:.1f} ± {lexan_std:.1f} HU")
    
    if pe_pixels > 0:
        pe_mean = np.mean(image[pe_mask])
        pe_std = np.std(image[pe_mask])
        print(f"PE: {pe_mean:.1f} ± {pe_std:.1f} HU")
    
    if water_pixels > 0:
        water_mean = np.mean(image[water_mask])
        water_std = np.std(image[water_mask])
        print(f"Вода: {water_mean:.1f} ± {water_std:.1f} HU")

def main():
    """
    Основная функция с автоматическим поиском файлов
    """
    # Определяем корневую директорию проекта
    project_root = Path(__file__).parent.parent
    
    # Автоматический поиск референсного изображения
    reference_dir = project_root / "data" / "raw" / "phantoms" / "reference"
    
    if not reference_dir.exists():
        print(f"Директория не найдена: {reference_dir}")
        print("Создайте структуру папок согласно инструкции:")
        print("  data/raw/phantoms/reference/ - для референсных изображений")
        print("  data/raw/phantoms/test/ - для тестовых изображений")
        return
    
    # Поиск первого DICOM файла
    dicom_files = list(reference_dir.rglob("*.dcm")) + list(reference_dir.rglob("*.DCM"))
    
    if not dicom_files:
        print("DICOM файлы не найдены в reference директории")
        print(f"Поместите DICOM файлы в: {reference_dir}")
        return
    
    print(f"Найдено {len(dicom_files)} DICOM файлов")
    print(f"Анализируется: {dicom_files[0]}")
    
    # Создание output директории
    output_dir = project_root / "data" / "debug"
    
    # Анализ первого файла
    result = analyze_phantom_structure(str(dicom_files[0]), str(output_dir))
    
    if result:
        print(f"\n✅ Анализ завершен успешно!")
        print(f"Результаты сохранены в: {output_dir}")
        print("\nИспользуйте предложенные координаты ROI при запуске основного анализа.")
    else:
        print(f"\n❌ Анализ завершился с ошибками.")

if __name__ == "__main__":
    main()