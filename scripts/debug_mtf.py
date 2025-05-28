import pydicom
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import os
import sys

def find_wire_center(image, roi):
    """
    Находит точные координаты центра проволоки внутри ROI
    """
    x, y, w, h = roi
    roi_data = image[y:y+h, x:x+w]
    
    # Находим минимум (для светлой проволоки на темном фоне)
    # или максимум (для темной проволоки на светлом фоне)
    is_dark_wire = np.mean(roi_data) < np.mean(image)
    
    if is_dark_wire:
        # Темная проволока на светлом фоне
        y_center, x_center = np.unravel_index(np.argmin(roi_data), roi_data.shape)
    else:
        # Светлая проволока на темном фоне
        y_center, x_center = np.unravel_index(np.argmax(roi_data), roi_data.shape)
    
    # Возвращаем глобальные координаты центра проволоки
    return x + x_center, y + y_center

def extract_profiles(image, wire_center, size=20):
    """
    Извлекает горизонтальный и вертикальный профили через центр проволоки
    """
    x_center, y_center = wire_center
    
    # Горизонтальный профиль (через строку)
    x_start = max(0, x_center - size)
    x_end = min(image.shape[1], x_center + size + 1)
    horizontal_profile = image[y_center, x_start:x_end]
    
    # Вертикальный профиль (через столбец)
    y_start = max(0, y_center - size)
    y_end = min(image.shape[0], y_center + size + 1)
    vertical_profile = image[y_start:y_end, x_center]
    
    # Координаты по x для построения графиков
    x_coords_h = np.arange(x_start, x_end) - x_center
    x_coords_v = np.arange(y_start, y_end) - y_center
    
    return horizontal_profile, vertical_profile, x_coords_h, x_coords_v

def calculate_mtf_from_profile(profile, x_coords, pixel_size_mm=0.5):
    """
    Рассчитывает MTF по профилю проволоки через преобразование Фурье
    """
    # Вычитаем базовую линию (среднее значение крайних точек)
    baseline = (profile[0] + profile[-1]) / 2
    corrected_profile = profile - baseline
    
    # Применяем преобразование Фурье
    fft_result = np.abs(np.fft.fft(corrected_profile))
    
    # Нормализуем результат
    fft_result = fft_result / fft_result[0]
    
    # Рассчитываем частоты
    n = len(profile)
    d = pixel_size_mm  # Размер пикселя в мм
    freq = np.fft.fftfreq(n, d)
    
    # Берем только положительные частоты до nyquist
    nyquist_index = n // 2
    mtf = fft_result[:nyquist_index]
    freq = freq[:nyquist_index]
    
    # Преобразуем в line pairs / cm
    spatial_freq = freq * 10  # переводим из 1/мм в пары линий/см
    
    return mtf, spatial_freq

def find_mtf_values(mtf, spatial_freq):
    """
    Находит значения частот, на которых MTF равна 50% и 10%
    """
    # Интерполяция для нахождения более точных значений
    from scipy.interpolate import interp1d
    
    # Проверяем, что MTF убывает к концу (отсекаем потенциальный шум)
    valid_idx = np.argwhere(mtf < 0.1)[0][0] if np.any(mtf < 0.1) else len(mtf) - 1
    mtf_valid = mtf[:valid_idx]
    freq_valid = spatial_freq[:valid_idx]
    
    if len(mtf_valid) < 3:
        return None, None
    
    # Интерполяция
    interp_func = interp1d(mtf_valid[::-1], freq_valid[::-1], bounds_error=False, fill_value="extrapolate")
    
    # Находим частоты при MTF=50% и MTF=10%
    mtf50_freq = float(interp_func(0.5))
    mtf10_freq = float(interp_func(0.1))
    
    return mtf50_freq, mtf10_freq

def main():
    """
    Анализ Physics Layer для определения MTF по проволоке
    """
    # Параметры по умолчанию
    wire_roi = [250, 250, 20, 20]  # [x, y, width, height]
    pixel_size_mm = 0.5
    
    # Проверяем переданные аргументы
    if len(sys.argv) > 1:
        dicom_path = sys.argv[1]
        if len(sys.argv) > 2:
            try:
                roi_params = sys.argv[2].split(',')
                wire_roi = [int(param) for param in roi_params]
            except:
                print("Ошибка в формате ROI. Используются значения по умолчанию.")
        if len(sys.argv) > 3:
            try:
                pixel_size_mm = float(sys.argv[3])
            except:
                print("Ошибка в формате размера пикселя. Используется значение по умолчанию.")
    else:
        # Ищем DICOM файлы Physics Layer
        dicom_path = None
        search_paths = [
            "data/raw/phantoms/physics_layer",
            "data/raw/phantoms/reference/physics_layer"
        ]
        
        for path in search_paths:
            if os.path.exists(path):
                for root, dirs, files in os.walk(path):
                    for file in files:
                        if file.endswith('.dcm'):
                            dicom_path = os.path.join(root, file)
                            break
                    if dicom_path:
                        break
            if dicom_path:
                break
        
        if not dicom_path:
            print("DICOM файлы Physics Layer не найдены. Укажите путь к DICOM файлу.")
            return
    
    try:
        # Загрузка DICOM файла
        ds = pydicom.dcmread(dicom_path)
        image = ds.pixel_array
        
        # Если есть информация о размере пикселя, используем её
        if hasattr(ds, 'PixelSpacing'):
            pixel_size_mm = float(ds.PixelSpacing[0])
            print(f"Обнаружен размер пикселя: {pixel_size_mm} мм")
        
        # Визуализация изображения с ROI проволоки
        plt.figure(figsize=(10, 8))
        plt.imshow(image, cmap='gray')
        plt.title('Physics Layer с ROI проволоки')
        
        # Отмечаем ROI
        x, y, w, h = wire_roi
        rect = plt.Rectangle((x, y), w, h, linewidth=2, edgecolor='r', facecolor='none')
        plt.gca().add_patch(rect)
        
        # Находим центр проволоки
        wire_center = find_wire_center(image, wire_roi)
        plt.plot(wire_center[0], wire_center[1], 'ro', markersize=5)
        
        # Создаем директорию для сохранения результатов
        output_dir = "data/debug"
        os.makedirs(output_dir, exist_ok=True)
        
        # Сохраняем изображение с ROI
        roi_image_path = os.path.join(output_dir, "debug_wire_roi.png")
        plt.savefig(roi_image_path)
        print(f"Изображение с ROI проволоки сохранено в {roi_image_path}")
        
        # Извлекаем профили и визуализируем их
        h_profile, v_profile, x_h, x_v = extract_profiles(image, wire_center)
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(x_h, h_profile)
        plt.title('Горизонтальный профиль')
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(x_v, v_profile)
        plt.title('Вертикальный профиль')
        plt.grid(True)
        
        # Сохраняем профили
        profiles_path = os.path.join(output_dir, "debug_wire_profiles.png")
        plt.savefig(profiles_path)
        print(f"Профили проволоки сохранены в {profiles_path}")
        
        # Рассчитываем MTF для обоих профилей
        mtf_h, freq_h = calculate_mtf_from_profile(h_profile, x_h, pixel_size_mm)
        mtf_v, freq_v = calculate_mtf_from_profile(v_profile, x_v, pixel_size_mm)
        
        # Находим MTF50 и MTF10
        mtf50_h, mtf10_h = find_mtf_values(mtf_h, freq_h)
        mtf50_v, mtf10_v = find_mtf_values(mtf_v, freq_v)
        
        # Визуализируем MTF
        plt.figure(figsize=(10, 6))
        plt.plot(freq_h, mtf_h, 'b-', label='Горизонтальный профиль')
        plt.plot(freq_v, mtf_v, 'r-', label='Вертикальный профиль')
        
        # Отмечаем MTF50 и MTF10
        if mtf50_h and mtf10_h:
            plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7)
            plt.axhline(y=0.1, color='gray', linestyle='--', alpha=0.7)
            plt.text(freq_h[-1]*0.8, 0.55, f'MTF50 = {mtf50_h:.2f} lp/cm', color='blue')
            plt.text(freq_h[-1]*0.8, 0.15, f'MTF10 = {mtf10_h:.2f} lp/cm', color='blue')
        
        plt.grid(True)
        plt.xlabel('Пространственная частота (пар линий/см)')
        plt.ylabel('MTF')
        plt.title('Функция передачи модуляции (MTF)')
        plt.legend()
        plt.ylim(0, 1.05)
        
        # Сохраняем MTF
        mtf_path = os.path.join(output_dir, "debug_wire_mtf.png")
        plt.savefig(mtf_path)
        print(f"График MTF сохранен в {mtf_path}")
        
        # Выводим результаты
        print("\n=== Результаты анализа MTF ===")
        print(f"MTF50 (горизонтальный профиль): {mtf50_h:.2f} lp/cm")
        print(f"MTF10 (горизонтальный профиль): {mtf10_h:.2f} lp/cm")
        print(f"MTF50 (вертикальный профиль): {mtf50_v:.2f} lp/cm")
        print(f"MTF10 (вертикальный профиль): {mtf10_v:.2f} lp/cm")
        
        # Референсные значения из документации
        print("\nРеференсные значения из документации Philips (для Head, 120 kV, FOV 50):")
        print("MTF50: 2.72-3.68 lp/cm")
        print("MTF10: 4.67-6.32 lp/cm")
        
    except Exception as e:
        print(f"Ошибка при анализе файла: {e}")

if __name__ == "__main__":
    main()