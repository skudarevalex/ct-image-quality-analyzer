#!/usr/bin/env python3
"""
Скрипт отладки для анализа MTF по проволоке в Physics Layer фантома Philips
Помогает проверить правильность детекции проволоки и расчета MTF
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pydicom
from scipy import ndimage, optimize
from skimage import filters, feature
import argparse

# Добавляем путь к модулям проекта
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from data.loaders import DicomLoader
    from metrics.transfer import calculate_mtf_wire
except ImportError:
    print("Ошибка импорта модулей. Убедитесь, что проект установлен: pip install -e .")
    print("Если модуль transfer не существует, будет использована упрощенная версия MTF.")

def find_wire_in_image(image, min_wire_length=50, threshold_factor=0.7):
    """
    Автоматический поиск проволоки в Physics Layer
    """
    print("=== ПОИСК ПРОВОЛОКИ В ИЗОБРАЖЕНИИ ===")
    
    # Создание бинарной маски для высококонтрастных объектов
    # Проволока должна быть очень яркой (металл)
    threshold = np.mean(image) + threshold_factor * np.std(image)
    binary_mask = image > threshold
    
    print(f"Порог детекции: {threshold:.1f} HU")
    print(f"Пикселей выше порога: {np.sum(binary_mask)}")
    
    # Морфологические операции для очистки маски
    from scipy.ndimage import binary_erosion, binary_dilation
    cleaned_mask = binary_erosion(binary_mask, iterations=1)
    cleaned_mask = binary_dilation(cleaned_mask, iterations=2)
    
    # Поиск связанных компонентов
    labeled, num_features = ndimage.label(cleaned_mask)
    
    print(f"Найдено объектов: {num_features}")
    
    # Анализ каждого объекта для поиска проволоки
    wire_candidates = []
    
    for i in range(1, num_features + 1):
        obj_mask = labeled == i
        obj_props = analyze_object_properties(obj_mask)
        
        # Проволока должна быть длинной и тонкой
        if (obj_props['length'] > min_wire_length and 
            obj_props['aspect_ratio'] > 5):
            wire_candidates.append({
                'label': i,
                'mask': obj_mask,
                'properties': obj_props
            })
    
    print(f"Найдено кандидатов на проволоку: {len(wire_candidates)}")
    
    return wire_candidates, binary_mask, labeled

def analyze_object_properties(mask):
    """
    Анализ свойств объекта (длина, ширина, ориентация)
    """
    # Находим координаты всех пикселей объекта
    coords = np.where(mask)
    y_coords, x_coords = coords
    
    if len(x_coords) == 0:
        return {'length': 0, 'width': 0, 'aspect_ratio': 0, 'angle': 0}
    
    # Расчет основных параметров через PCA
    points = np.column_stack([x_coords, y_coords])
    mean_point = np.mean(points, axis=0)
    centered_points = points - mean_point
    
    # Вычисление ковариационной матрицы
    cov_matrix = np.cov(centered_points.T)
    eigenvals, eigenvecs = np.linalg.eig(cov_matrix)
    
    # Сортировка по убыванию собственных значений
    sorted_indices = np.argsort(eigenvals)[::-1]
    eigenvals = eigenvals[sorted_indices]
    eigenvecs = eigenvecs[:, sorted_indices]
    
    # Длина и ширина объекта
    length = 2 * np.sqrt(eigenvals[0])
    width = 2 * np.sqrt(eigenvals[1]) if eigenvals[1] > 0 else 1
    
    # Соотношение сторон
    aspect_ratio = length / width if width > 0 else 0
    
    # Угол ориентации главной оси
    angle = np.arctan2(eigenvecs[1, 0], eigenvecs[0, 0]) * 180 / np.pi
    
    return {
        'length': length,
        'width': width,
        'aspect_ratio': aspect_ratio,
        'angle': angle,
        'center': mean_point,
        'num_pixels': len(x_coords)
    }

def extract_wire_profile(image, wire_mask, profile_width=10):
    """
    Извлечение профиля сигнала через проволоку
    """
    # Находим центральную линию проволоки
    wire_coords = np.where(wire_mask)
    y_coords, x_coords = wire_coords
    
    if len(x_coords) == 0:
        return None, None
    
    # Определяем направление проволоки
    props = analyze_object_properties(wire_mask)
    angle = props['angle']
    center = props['center']
    
    # Создаем профиль перпендикулярно проволоке
    perp_angle = angle + 90
    perp_angle_rad = np.radians(perp_angle)
    
    # Определяем линию для профиля
    profile_length = profile_width * 2
    profile_points = []
    profile_values = []
    
    for i in range(-profile_length//2, profile_length//2):
        x = int(center[0] + i * np.cos(perp_angle_rad))
        y = int(center[1] + i * np.sin(perp_angle_rad))
        
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            profile_points.append([x, y])
            profile_values.append(image[y, x])
    
    return np.array(profile_points), np.array(profile_values)

def calculate_simple_mtf(profile, pixel_size=0.488):
    """
    Упрощенный расчет MTF из профиля проволоки
    """
    if len(profile) < 10:
        return None, None, None
    
    # Сглаживание профиля
    from scipy.ndimage import gaussian_filter1d
    smoothed_profile = gaussian_filter1d(profile, sigma=0.5)
    
    # Поиск края (максимальный градиент)
    gradient = np.gradient(smoothed_profile)
    edge_position = np.argmax(np.abs(gradient))
    
    # Извлечение ESF (Edge Spread Function) вокруг края
    window_size = min(20, len(profile) // 2)
    start_idx = max(0, edge_position - window_size)
    end_idx = min(len(profile), edge_position + window_size)
    
    esf = smoothed_profile[start_idx:end_idx]
    
    if len(esf) < 10:
        return None, None, None
    
    # Нормализация ESF
    esf_norm = (esf - np.min(esf)) / (np.max(esf) - np.min(esf))
    
    # Расчет LSF (Line Spread Function) как производной ESF
    lsf = -np.gradient(esf_norm)
    
    # Расчет MTF как БПФ от LSF
    lsf_padded = np.pad(lsf, (0, max(0, 512 - len(lsf))), mode='constant')
    mtf_raw = np.abs(np.fft.fft(lsf_padded))
    mtf_raw = mtf_raw[:len(mtf_raw)//2]  # Берем только положительные частоты
    
    # Нормализация MTF
    mtf = mtf_raw / mtf_raw[0] if mtf_raw[0] > 0 else mtf_raw
    
    # Создание массива частот
    frequencies = np.fft.fftfreq(len(lsf_padded), d=pixel_size)[:len(mtf)]
    frequencies = frequencies * 10  # Конвертация в lp/cm
    
    return frequencies, mtf, esf_norm

def analyze_wire_mtf(image_path, output_dir="debug_mtf"):
    """
    Полный анализ MTF по проволоке
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Загрузка изображения
    loader = DicomLoader()
    result = loader.load_dicom_image(image_path)
    
    if result is None:
        print(f"Ошибка загрузки DICOM файла: {image_path}")
        return None
    
    image, metadata = result
    
    # Получение размера пикселя
    pixel_spacing = metadata.get('PixelSpacing', None)
    if pixel_spacing:
        pixel_size = float(pixel_spacing[0])
    else:
        pixel_size = 0.488  # Значение по умолчанию
    
    print(f"Размер пикселя: {pixel_size:.4f} мм")
    print(f"Размер изображения: {image.shape}")
    
    # Поиск проволоки
    wire_candidates, binary_mask, labeled = find_wire_in_image(image)
    
    if not wire_candidates:
        print("ОШИБКА: Проволока не найдена!")
        print("Проверьте:")
        print("1. Правильно ли выбран Physics Layer")
        print("2. Достаточен ли контраст проволоки")
        print("3. Правильная ли ориентация проволоки (перпендикулярно срезам)")
        return None
    
    # Выбираем лучшего кандидата (самый длинный)
    best_wire = max(wire_candidates, key=lambda x: x['properties']['length'])
    
    print(f"\n=== СВОЙСТВА НАЙДЕННОЙ ПРОВОЛОКИ ===")
    props = best_wire['properties']
    print(f"Длина: {props['length']:.1f} пикселей ({props['length']*pixel_size:.1f} мм)")
    print(f"Ширина: {props['width']:.1f} пикселей ({props['width']*pixel_size:.1f} мм)")
    print(f"Соотношение сторон: {props['aspect_ratio']:.1f}")
    print(f"Угол ориентации: {props['angle']:.1f}°")
    print(f"Количество пикселей: {props['num_pixels']}")
    
    # Извлечение профиля
    profile_points, profile_values = extract_wire_profile(image, best_wire['mask'])
    
    if profile_values is None or len(profile_values) < 10:
        print("ОШИБКА: Не удалось извлечь профиль проволоки")
        return None
    
    # Расчет MTF
    frequencies, mtf, esf = calculate_simple_mtf(profile_values, pixel_size)
    
    if mtf is None:
        print("ОШИБКА: Не удалось рассчитать MTF")
        return None
    
    # Расчет MTF50 и MTF10
    mtf50_idx = np.where(mtf <= 0.5)[0]
    mtf10_idx = np.where(mtf <= 0.1)[0]
    
    mtf50 = frequencies[mtf50_idx[0]] if len(mtf50_idx) > 0 else None
    mtf10 = frequencies[mtf10_idx[0]] if len(mtf10_idx) > 0 else None
    
    print(f"\n=== РЕЗУЛЬТАТЫ MTF ===")
    if mtf50:
        print(f"MTF50: {mtf50:.2f} lp/cm")
    if mtf10:
        print(f"MTF10: {mtf10:.2f} lp/cm")
    
    # Создание визуализации
    create_mtf_visualization(image, best_wire['mask'], binary_mask, 
                           profile_points, profile_values, 
                           frequencies, mtf, esf, output_path)
    
    # Сравнение с референсными значениями Philips
    compare_with_reference(mtf50, mtf10)
    
    return {
        'mtf50': mtf50,
        'mtf10': mtf10,
        'frequencies': frequencies,
        'mtf': mtf,
        'wire_properties': props
    }

def create_mtf_visualization(image, wire_mask, binary_mask, profile_points, 
                           profile_values, frequencies, mtf, esf, output_path):
    """
    Создание визуализации анализа MTF
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Исходное изображение с найденной проволокой
    axes[0,0].imshow(image, cmap='gray')
    axes[0,0].contour(wire_mask, colors='red', linewidths=2)
    axes[0,0].set_title('Исходное изображение\nс найденной проволокой (красный контур)')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Бинарная маска
    axes[0,1].imshow(binary_mask, cmap='gray')
    axes[0,1].set_title('Бинарная маска\n(детекция высококонтрастных объектов)')
    
    # 3. Профиль через проволоку
    if profile_points is not None and len(profile_points) > 0:
        axes[0,0].plot(profile_points[:, 0], profile_points[:, 1], 
                      'b-', linewidth=2, label='Линия профиля')
        axes[0,0].legend()
    
    axes[0,2].plot(profile_values, 'b-', linewidth=2)
    axes[0,2].set_title('Профиль сигнала\nчерез проволоку')
    axes[0,2].set_xlabel('Позиция (пиксели)')
    axes[0,2].set_ylabel('HU значения')
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. ESF (Edge Spread Function)
    axes[1,0].plot(esf, 'g-', linewidth=2)
    axes[1,0].set_title('ESF (Edge Spread Function)')
    axes[1,0].set_xlabel('Позиция')
    axes[1,0].set_ylabel('Нормализованная интенсивность')
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. MTF кривая
    axes[1,1].plot(frequencies, mtf, 'r-', linewidth=2)
    axes[1,1].axhline(y=0.5, color='k', linestyle='--', alpha=0.7, label='MTF50')
    axes[1,1].axhline(y=0.1, color='k', linestyle=':', alpha=0.7, label='MTF10')
    axes[1,1].set_title('MTF (Modulation Transfer Function)')
    axes[1,1].set_xlabel('Пространственная частота (lp/cm)')
    axes[1,1].set_ylabel('MTF')
    axes[1,1].set_xlim(0, min(10, np.max(frequencies)))
    axes[1,1].set_ylim(0, 1)
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. Сводная информация
    axes[1,2].axis('off')
    info_text = f"""
    РЕЗУЛЬТАТЫ АНАЛИЗА MTF:
    
    Размер пикселя: {float(np.mean([float(x) for x in [0.488]])):.4f} мм
    
    Свойства проволоки:
    • Длина: {analyze_object_properties(wire_mask)['length']:.1f} пикс
    • Соотношение сторон: {analyze_object_properties(wire_mask)['aspect_ratio']:.1f}
    
    Результаты MTF:
    • MTF50: {np.where(mtf <= 0.5)[0][0] if len(np.where(mtf <= 0.5)[0]) > 0 else 'N/A'} lp/cm
    • MTF10: {np.where(mtf <= 0.1)[0][0] if len(np.where(mtf <= 0.1)[0]) > 0 else 'N/A'} lp/cm
    
    Рекомендации:
    • Проволока найдена успешно
    • Проверьте визуальное качество
    • Убедитесь в перпендикулярности
      проволоки к плоскости среза
    """
    axes[1,2].text(0.1, 0.9, info_text, transform=axes[1,2].transAxes, 
                   fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(output_path / 'mtf_analysis.png', dpi=300, bbox_inches='tight')
    print(f"Визуализация MTF сохранена: {output_path / 'mtf_analysis.png'}")

def compare_with_reference(mtf50, mtf10):
    """
    Сравнение с референсными значениями Philips
    """
    print(f"\n=== СРАВНЕНИЕ С РЕФЕРЕНСНЫМИ ЗНАЧЕНИЯМИ PHILIPS ===")
    
    # Референсные значения для Head Phantom при FOV 50
    ref_mtf50_min = 2.72
    ref_mtf50_max = 3.68
    ref_mtf10_min = 4.67
    ref_mtf10_max = 6.32
    
    if mtf50:
        print(f"MTF50: {mtf50:.2f} lp/cm")
        print(f"Референс MTF50: {ref_mtf50_min:.2f} - {ref_mtf50_max:.2f} lp/cm")
        if ref_mtf50_min <= mtf50 <= ref_mtf50_max:
            print("✅ MTF50 в пределах референсных значений")
        else:
            print("❌ MTF50 вне референсных значений")
    
    if mtf10:
        print(f"MTF10: {mtf10:.2f} lp/cm")
        print(f"Референс MTF10: {ref_mtf10_min:.2f} - {ref_mtf10_max:.2f} lp/cm")
        if ref_mtf10_min <= mtf10 <= ref_mtf10_max:
            print("✅ MTF10 в пределах референсных значений")
        else:
            print("❌ MTF10 вне референсных значений")

def suggest_wire_roi(image, wire_candidates):
    """
    Предлагает координаты ROI для проволоки
    """
    if not wire_candidates:
        return None
    
    best_wire = max(wire_candidates, key=lambda x: x['properties']['length'])
    props = best_wire['properties']
    center = props['center']
    
    # ROI должен быть достаточно большим, чтобы захватить проволоку
    roi_size = 40
    roi_x = int(center[0] - roi_size//2)
    roi_y = int(center[1] - roi_size//2)
    
    wire_roi = (roi_x, roi_y, roi_size, roi_size)
    
    print(f"\n=== ПРЕДЛАГАЕМЫЙ ROI ДЛЯ ПРОВОЛОКИ ===")
    print(f"Wire ROI: {wire_roi} (x,y,w,h)")
    
    return wire_roi

def main():
    parser = argparse.ArgumentParser(description="Анализ MTF по проволоке в Physics Layer")
    parser.add_argument("--input", "-i", required=True,
                       help="Путь к DICOM файлу Physics Layer")
    parser.add_argument("--output", "-o", default="debug_mtf",
                       help="Папка для сохранения результатов")
    
    args = parser.parse_args()
    
    if not Path(args.input).exists():
        print(f"Файл не найден: {args.input}")
        return
    
    # Запуск анализа
    result = analyze_wire_mtf(args.input, args.output)
    
    if result:
        print(f"\n✅ Анализ MTF завершен успешно!")
        print(f"Результаты сохранены в: {args.output}")
    else:
        print(f"\n❌ Анализ MTF не удался. Проверьте исходные данные.")

if __name__ == "__main__":
    main()