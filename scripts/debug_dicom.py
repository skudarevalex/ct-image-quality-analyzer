import pydicom
import os
import matplotlib.pyplot as plt
import numpy as np
import sys

def main():
    """
    Анализ DICOM файлов и визуализация ROI для отладки
    """
    # Параметры ROI по умолчанию (можно изменить через командную строку)
    signal_roi = [200, 200, 30, 30]  # x, y, width, height
    background_roi = [250, 200, 30, 30]
    metrics_roi = [150, 150, 200, 200]
    edge_roi = [250, 250, 20, 20]

    # Проверяем переданные аргументы
    if len(sys.argv) > 1:
        dicom_path = sys.argv[1]
    else:
        # Ищем DICOM файлы в структуре проекта
        base_paths = ["data/raw/phantoms/reference", "data/raw/phantoms/test"]
        dicom_path = None
        
        for base_path in base_paths:
            if os.path.exists(base_path):
                for root, dirs, files in os.walk(base_path):
                    for file in files:
                        if file.endswith('.dcm'):
                            dicom_path = os.path.join(root, file)
                            break
                    if dicom_path:
                        break
            if dicom_path:
                break
                
        if not dicom_path:
            print("DICOM файлы не найдены. Укажите путь к DICOM файлу в аргументе.")
            return

    try:
        # Загрузка DICOM файла
        ds = pydicom.dcmread(dicom_path)
        print(f"Успешно загружен DICOM файл: {dicom_path}")
        
        # Вывод основных метаданных
        print("\n=== Основные метаданные DICOM ===")
        print(f"SOP Class: {ds.SOPClassUID.name if hasattr(ds.SOPClassUID, 'name') else ds.SOPClassUID}")
        print(f"Rows: {ds.Rows}, Columns: {ds.Columns}")
        
        # Вывод информации о размере пикселя
        if hasattr(ds, 'PixelSpacing'):
            pixel_size = ds.PixelSpacing
            print(f"Pixel Spacing: {pixel_size} мм")
            print(f"Параметр --pixel_size для программы: {pixel_size[0]}")
        else:
            print("Внимание: В файле отсутствует информация о PixelSpacing!")
        
        # Другие важные параметры
        if hasattr(ds, 'KVP'):
            print(f"kVp: {ds.KVP}")
        if hasattr(ds, 'XRayTubeCurrent'):
            print(f"mA: {ds.XRayTubeCurrent}")
        if hasattr(ds, 'ExposureTime'):
            print(f"Exposure Time: {ds.ExposureTime} мс")
        if hasattr(ds, 'SliceThickness'):
            print(f"Slice Thickness: {ds.SliceThickness} мм")
        
        # Визуализация изображения с ROI
        plt.figure(figsize=(10, 8))
        plt.imshow(ds.pixel_array, cmap='gray')
        plt.title(f'DICOM Image with ROIs\nPath: {os.path.basename(dicom_path)}')
        
        # Отображение ROI разными цветами
        roi_list = [
            (signal_roi, 'r', 'signal_roi'),
            (background_roi, 'b', 'background_roi'),
            (metrics_roi, 'g', 'metrics_roi'),
            (edge_roi, 'y', 'edge_roi')
        ]
        
        for roi, color, label in roi_list:
            x, y, w, h = roi
            rect = plt.Rectangle((x, y), w, h, linewidth=2, edgecolor=color, facecolor='none')
            plt.gca().add_patch(rect)
            plt.text(x, y-5, label, color=color)
        
        # Проверка статистики в ROI
        print("\n=== Статистика ROI ===")
        for roi, _, label in roi_list:
            x, y, w, h = roi
            if y+h <= ds.pixel_array.shape[0] and x+w <= ds.pixel_array.shape[1]:
                roi_data = ds.pixel_array[y:y+h, x:x+w]
                mean_val = np.mean(roi_data)
                std_val = np.std(roi_data)
                print(f"{label}: Среднее={mean_val:.2f}, СКО={std_val:.2f}, Размер={w}x{h} пикс")
            else:
                print(f"{label}: Ошибка - ROI выходит за границы изображения!")
        
        # Сохранение и отображение результата
        output_dir = "data/debug"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "debug_roi.png")
        plt.savefig(output_path)
        plt.savefig("debug_roi.png")
        print(f"\nИзображение с ROI сохранено в {output_path} и debug_roi.png")
        plt.show()
        
    except Exception as e:
        print(f"Ошибка при работе с DICOM файлом: {e}")

if __name__ == "__main__":
    main()