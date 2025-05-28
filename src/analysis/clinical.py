"""
Модуль для анализа клинических КТ-изображений.
Включает функции для сегментации органов, анализа шума, текстурных характеристик и поиска потенциальных поражений.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.feature import graycomatrix, graycoprops
from skimage import measure

from src.data.loaders import read_dicom_series, extract_roi
from src.metrics.structural import calculate_rmse, calculate_ssim_index, calculate_ms_ssim_index
from src.metrics.traditional import calculate_noise


def segment_liver(ct_image, threshold_min=-50, threshold_max=200):
    """
    Простая сегментация печени по пороговым значениям HU.
    
    Args:
        ct_image: КТ-изображение
        threshold_min: Минимальное значение HU для печени
        threshold_max: Максимальное значение HU для печени
    
    Returns:
        Маска печени (1 - печень, 0 - остальное)
    """
    liver_mask = (ct_image >= threshold_min) & (ct_image <= threshold_max)
    
    # Морфологические операции для улучшения сегментации
    liver_mask = ndimage.binary_opening(liver_mask, structure=np.ones((3, 3)))
    liver_mask = ndimage.binary_closing(liver_mask, structure=np.ones((3, 3)))
    
    # Выбор наибольшей связной области (предположительно печень)
    labeled, num_features = ndimage.label(liver_mask)
    if num_features > 0:
        sizes = ndimage.sum(liver_mask, labeled, range(1, num_features + 1))
        largest_label = np.argmax(sizes) + 1
        liver_mask = (labeled == largest_label)
    
    return liver_mask


def segment_lung(ct_image, threshold_min=-1000, threshold_max=-300):
    """
    Простая сегментация легких по пороговым значениям HU.
    
    Args:
        ct_image: КТ-изображение
        threshold_min: Минимальное значение HU для легких
        threshold_max: Максимальное значение HU для легких
    
    Returns:
        Маска легких (1 - легкие, 0 - остальное)
    """
    lung_mask = (ct_image >= threshold_min) & (ct_image <= threshold_max)
    
    # Морфологические операции для улучшения сегментации
    lung_mask = ndimage.binary_opening(lung_mask, structure=np.ones((3, 3)))
    lung_mask = ndimage.binary_closing(lung_mask, structure=np.ones((5, 5)))
    
    # Удаление маленьких областей
    labeled, num_features = ndimage.label(lung_mask)
    if num_features > 0:
        sizes = ndimage.sum(lung_mask, labeled, range(1, num_features + 1))
        mask_size = sizes > 1000  # Минимальный размер области легких
        lung_mask = np.zeros_like(lung_mask, dtype=bool)
        for i, size in enumerate(sizes):
            if size > 1000:  # Достаточно большая область
                lung_mask = lung_mask | (labeled == (i + 1))
    
    return lung_mask


def analyze_clinical_image(ct_image, target_organ='liver', analyze_noise=True, analyze_texture=True, analyze_lesions=False):
    """
    Анализирует клиническое КТ-изображение для оценки качества.
    
    Args:
        ct_image: КТ-изображение
        target_organ: Целевой орган ('liver' или 'lung')
        analyze_noise: Флаг для анализа шума
        analyze_texture: Флаг для анализа текстуры
        analyze_lesions: Флаг для анализа и поиска потенциальных поражений
    
    Returns:
        Словарь с результатами анализа
    """
    results = {}
    
    # Сегментация целевого органа
    if target_organ.lower() == 'liver':
        organ_mask = segment_liver(ct_image)
    elif target_organ.lower() == 'lung':
        organ_mask = segment_lung(ct_image)
    else:
        print(f"Неподдерживаемый орган: {target_organ}")
        return results
    
    # Применение маски к изображению
    masked_image = np.where(organ_mask, ct_image, np.nan)
    
    # Анализ шума
    if analyze_noise:
        # Расчет шума в гомогенных областях органа
        # Разбиение маски органа на маленькие области
        small_patches = []
        patch_size = 10
        
        for i in range(0, ct_image.shape[0] - patch_size, patch_size):
            for j in range(0, ct_image.shape[1] - patch_size, patch_size):
                patch_mask = organ_mask[i:i+patch_size, j:j+patch_size]
                if np.sum(patch_mask) > 0.8 * patch_size**2:  # >80% области принадлежит органу
                    patch = ct_image[i:i+patch_size, j:j+patch_size]
                    patch_std = np.std(patch[patch_mask])
                    small_patches.append((patch, patch_std, (i, j)))
        
        # Сортировка патчей по стандартному отклонению (наименее зашумленные)
        small_patches.sort(key=lambda x: x[1])
        
        # Берем 10 наименее зашумленных патчей для анализа
        if small_patches:
            top_patches = small_patches[:min(10, len(small_patches))]
            noise_values = [p[1] for p in top_patches]
            results['noise_mean'] = np.mean(noise_values)
            results['noise_std'] = np.std(noise_values)
            results['noise_patches'] = [(p[0], p[2]) for p in top_patches]
        else:
            results['noise_mean'] = None
            results['noise_std'] = None
    
    # Анализ текстуры
    if analyze_texture:
        # Выбор области для анализа текстуры
        if 'noise_patches' in results and results['noise_patches']:
            texture_patch, coords = results['noise_patches'][0]
        else:
            # Если патчи не найдены, выбираем произвольную область из маски
            mask_indices = np.where(organ_mask)
            if len(mask_indices[0]) > 0:
                idx = np.random.randint(0, len(mask_indices[0]))
                i, j = mask_indices[0][idx], mask_indices[1][idx]
                i = max(0, min(i - 5, ct_image.shape[0] - 10))
                j = max(0, min(j - 5, ct_image.shape[1] - 10))
                texture_patch = ct_image[i:i+10, j:j+10]
                coords = (i, j)
            else:
                texture_patch = None
                coords = None
        
        if texture_patch is not None:
            # Нормализация и квантование для GLCM
            texture_patch_norm = (texture_patch - np.min(texture_patch)) / (np.max(texture_patch) - np.min(texture_patch) + 1e-10)
            texture_patch_quantized = np.round(texture_patch_norm * 31).astype(np.uint8)
            
            # Расчет матрицы совместной встречаемости оттенков серого
            try:
                glcm = graycomatrix(texture_patch_quantized, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=32, symmetric=True, normed=True)
                
                # Расчет текстурных характеристик
                results['texture_contrast'] = np.mean(graycoprops(glcm, 'contrast')[0])
                results['texture_dissimilarity'] = np.mean(graycoprops(glcm, 'dissimilarity')[0])
                results['texture_homogeneity'] = np.mean(graycoprops(glcm, 'homogeneity')[0])
                results['texture_energy'] = np.mean(graycoprops(glcm, 'energy')[0])
                results['texture_correlation'] = np.mean(graycoprops(glcm, 'correlation')[0])
                results['texture_ASM'] = np.mean(graycoprops(glcm, 'ASM')[0])
            except Exception as e:
                print(f"Ошибка при расчете текстурных характеристик: {str(e)}")
    
    # Анализ и поиск потенциальных поражений
    if analyze_lesions:
        # Простой алгоритм для поиска гиподенсных участков в печени
        # или узелков в легких (в зависимости от target_organ)
        if target_organ.lower() == 'liver':
            # Для печени ищем гиподенсные участки
            organ_values = ct_image[organ_mask]
            organ_mean = np.nanmean(organ_values)
            organ_std = np.nanstd(organ_values)
            
            # Порог для потенциальных гиподенсных метастазов
            threshold = organ_mean - 2 * organ_std
            potential_lesions = (ct_image < threshold) & organ_mask
        else:  # lung
            # Для легких ищем уплотнения (узелки)
            organ_values = ct_image[organ_mask]
            organ_mean = np.nanmean(organ_values)
            organ_std = np.nanstd(organ_values)
            
            # Порог для потенциальных узелков
            threshold = organ_mean + 2 * organ_std
            potential_lesions = (ct_image > threshold) & organ_mask
        
        # Маркировка отдельных потенциальных поражений
        labeled_lesions, num_lesions = ndimage.label(potential_lesions)
        
        # Анализ каждого потенциального поражения
        lesion_props = []
        for i in range(1, num_lesions + 1):
            lesion_mask = (labeled_lesions == i)
            lesion_size = np.sum(lesion_mask)
            
            # Фильтрация по размеру (игнорируем очень маленькие области)
            min_size = 10  # Минимальное количество пикселей
            if lesion_size >= min_size:
                lesion_mean = np.mean(ct_image[lesion_mask])
                lesion_contrast = lesion_mean - organ_mean
                
                # Приблизительный "диаметр" поражения
                lesion_diameter = np.sqrt(lesion_size / np.pi) * 2
                
                # Координаты центра поражения
                coords = ndimage.center_of_mass(lesion_mask)
                
                lesion_props.append({
                    'size': lesion_size,
                    'diameter': lesion_diameter,
                    'mean_hu': lesion_mean,
                    'contrast': lesion_contrast,
                    'center': coords
                })
        
        results['potential_lesions'] = lesion_props
        results['num_potential_lesions'] = len(lesion_props)
    
    return results


def analyze_clinical_image_series(ct_series, target_organ='liver', analyze_every_nth_slice=5):
    """
    Анализирует серию КТ-изображений для оценки качества.
    
    Args:
        ct_series: 3D массив КТ-изображений
        target_organ: Целевой орган ('liver' или 'lung')
        analyze_every_nth_slice: Частота выборки срезов для анализа
    
    Returns:
        Словарь с агрегированными результатами анализа
    """
    all_results = []
    
    for i in range(0, ct_series.shape[0], analyze_every_nth_slice):
        ct_slice = ct_series[i]
        slice_results = analyze_clinical_image(ct_slice, target_organ)
        slice_results['slice_index'] = i
        all_results.append(slice_results)
    
    # Агрегация результатов
    aggregated_results = {}
    
    # Среднее значение шума
    noise_values = [r['noise_mean'] for r in all_results if 'noise_mean' in r and r['noise_mean'] is not None]
    if noise_values:
        aggregated_results['noise_mean'] = np.mean(noise_values)
        aggregated_results['noise_std'] = np.std(noise_values)
    
    # Агрегация текстурных характеристик
    texture_features = ['texture_contrast', 'texture_dissimilarity', 'texture_homogeneity', 
                        'texture_energy', 'texture_correlation', 'texture_ASM']
    
    for feature in texture_features:
        feature_values = [r[feature] for r in all_results if feature in r and r[feature] is not None]
        if feature_values:
            aggregated_results[feature + '_mean'] = np.mean(feature_values)
            aggregated_results[feature + '_std'] = np.std(feature_values)
    
    # Агрегация данных о потенциальных поражениях
    all_lesions = []
    for r in all_results:
        if 'potential_lesions' in r and r['potential_lesions']:
            for lesion in r['potential_lesions']:
                lesion['slice_index'] = r['slice_index']
                all_lesions.append(lesion)
    
    aggregated_results['potential_lesions'] = all_lesions
    aggregated_results['num_potential_lesions'] = len(all_lesions)
    
    # Статистика по размерам поражений
    if all_lesions:
        diameters = [l['diameter'] for l in all_lesions]
        aggregated_results['lesion_diameter_mean'] = np.mean(diameters)
        aggregated_results['lesion_diameter_std'] = np.std(diameters)
        aggregated_results['lesion_diameter_min'] = np.min(diameters)
        aggregated_results['lesion_diameter_max'] = np.max(diameters)
    
    return aggregated_results


def compare_clinical_images(reference_image, test_image, target_organ='liver', roi_size=20):
    """
    Сравнивает два клинических КТ-изображения для оценки качества.
    
    Args:
        reference_image: Референсное КТ-изображение
        test_image: Тестируемое КТ-изображение
        target_organ: Целевой орган ('liver' или 'lung')
        roi_size: Размер ROI для сравнения
    
    Returns:
        Словарь с результатами сравнения
    """
    # Проверка, что изображения имеют одинаковый размер
    if reference_image.shape != test_image.shape:
        print("Ошибка: изображения имеют разные размеры")
        return {}
    
    # Сегментация целевого органа
    if target_organ.lower() == 'liver':
        organ_mask_ref = segment_liver(reference_image)
        organ_mask_test = segment_liver(test_image)
    elif target_organ.lower() == 'lung':
        organ_mask_ref = segment_lung(reference_image)
        organ_mask_test = segment_lung(test_image)
    else:
        print(f"Неподдерживаемый орган: {target_organ}")
        return {}
    
    # Объединение масок для выбора ROI
    combined_mask = organ_mask_ref & organ_mask_test
    
    # Выбор случайных ROI внутри органа
    mask_indices = np.where(combined_mask)
    results = {}
    
    if len(mask_indices[0]) > 0:
        # Выбираем до 10 случайных ROI
        num_rois = min(10, len(mask_indices[0]))
        roi_metrics = []
        
        for _ in range(num_rois):
            idx = np.random.randint(0, len(mask_indices[0]))
            i, j = mask_indices[0][idx], mask_indices[1][idx]
            
            # Убедимся, что ROI полностью внутри изображения и органа
            half_size = roi_size // 2
            if (i >= half_size and i < reference_image.shape[0] - half_size and 
                j >= half_size and j < reference_image.shape[1] - half_size):
                
                roi_coords = (j - half_size, i - half_size, roi_size, roi_size)
                
                # Проверка, что ROI полностью внутри органа
                roi_mask = combined_mask[i-half_size:i+half_size, j-half_size:j+half_size]
                if np.sum(roi_mask) > 0.9 * roi_size**2:  # >90% области принадлежит органу
                    
                    # Расчет метрик для этой ROI
                    roi_metrics_dict = {
                        'coords': roi_coords,
                        'noise_ref': calculate_noise(reference_image, roi_coords),
                        'noise_test': calculate_noise(test_image, roi_coords),
                        'ssim': calculate_ssim_index(reference_image, test_image, roi_coords),
                        'rmse': calculate_rmse(reference_image, test_image, roi_coords)
                    }
                    
                    # Пытаемся рассчитать MS-SSIM
                    try:
                        roi_metrics_dict['ms_ssim'] = calculate_ms_ssim_index(reference_image, test_image, roi_coords)
                    except Exception as e:
                        print(f"Ошибка при расчете MS-SSIM: {str(e)}")
                        roi_metrics_dict['ms_ssim'] = None
                    
                    roi_metrics.append(roi_metrics_dict)
        
        # Агрегация метрик по всем ROI
        if roi_metrics:
            results['num_rois'] = len(roi_metrics)
            results['noise_ratio_mean'] = np.mean([m['noise_test'] / m['noise_ref'] for m in roi_metrics])
            results['ssim_mean'] = np.mean([m['ssim'] for m in roi_metrics if m['ssim'] is not None])
            results['rmse_mean'] = np.mean([m['rmse'] for m in roi_metrics if m['rmse'] is not None])
            
            ms_ssim_values = [m['ms_ssim'] for m in roi_metrics if m['ms_ssim'] is not None]
            if ms_ssim_values:
                results['ms_ssim_mean'] = np.mean(ms_ssim_values)
            
            results['roi_metrics'] = roi_metrics
    else:
        print("Не удалось найти общие области в органе")
    
    return results


def process_clinical_studies(reference_dirs, test_dirs, output_dir, target_organ='liver', slice_range=None):
    """
    Обрабатывает клинические исследования для оценки качества изображений.
    
    Args:
        reference_dirs: Словарь {patient_id: директория} с референсными DICOM файлами
        test_dirs: Словарь {patient_id: {protocol: директория}} с тестируемыми DICOM файлами
        output_dir: Директория для сохранения результатов
        target_organ: Целевой орган ('liver' или 'lung')
        slice_range: Диапазон срезов для обработки (None - все срезы)
    """
    # Создаем выходные директории, если они не существуют
    os.makedirs(os.path.join(output_dir, "csv", "clinical"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures", "clinical"), exist_ok=True)
    
    # Создаем файл CSV для сохранения результатов
    csv_path = os.path.join(output_dir, "csv", "clinical", "clinical_metrics_results.csv")
    
    # Определяем столбцы для CSV
    metrics_columns = ['PatientID', 'Protocol', 'Organ', 'Noise_Ratio', 'SSIM', 'MS_SSIM', 'RMSE', 
                       'Texture_Contrast', 'Texture_Homogeneity', 'Num_ROIs']
    
    # Записываем заголовок CSV
    with open(csv_path, 'w') as f:
        f.write(','.join(metrics_columns) + '\n')
    
    # Обрабатываем каждого пациента
    for patient_id, ref_dir in reference_dirs.items():
        if patient_id not in test_dirs:
            print(f"Предупреждение: для пациента {patient_id} отсутствуют тестовые данные")
            continue
        
        # Читаем референсные изображения
        try:
            ref_images, ref_meta = read_dicom_series(ref_dir, slice_range)
        except Exception as e:
            print(f"Ошибка при чтении референсных изображений для пациента {patient_id}: {str(e)}")
            continue
        
        # Обрабатываем каждый протокол для данного пациента
        for protocol, test_dir in test_dirs[patient_id].items():
            try:
                # Читаем тестовые изображения
                test_images, test_meta = read_dicom_series(test_dir, slice_range)
                
                # Проверяем, что количество срезов совпадает или корректируем
                min_slices = min(ref_images.shape[0], test_images.shape[0])
                if ref_images.shape[0] != test_images.shape[0]:
                    print(f"Предупреждение: количество срезов не совпадает для пациента {patient_id}, протокол {protocol}")
                    ref_images = ref_images[:min_slices]
                    test_images = test_images[:min_slices]
                
                # Анализируем изображения с шагом в 5 срезов для экономии ресурсов
                analysis_step = 5
                all_results = []
                
                for slice_idx in range(0, min_slices, analysis_step):
                    if slice_idx >= min_slices:
                        break
                    
                    ref_slice = ref_images[slice_idx]
                    test_slice = test_images[slice_idx]
                    
                    # Сравниваем клинические изображения
                    comparison_results = compare_clinical_images(ref_slice, test_slice, target_organ)
                    
                    if comparison_results and 'roi_metrics' in comparison_results:
                        all_results.append(comparison_results)
                
                # Агрегация результатов по всем проанализированным срезам
                if all_results:
                    aggregated_results = {
                        'PatientID': patient_id,
                        'Protocol': protocol,
                        'Organ': target_organ,
                        'Num_ROIs': sum([r.get('num_rois', 0) for r in all_results]),
                        'Noise_Ratio': np.mean([r.get('noise_ratio_mean', 0) for r in all_results if 'noise_ratio_mean' in r]),
                        'SSIM': np.mean([r.get('ssim_mean', 0) for r in all_results if 'ssim_mean' in r]),
                        'RMSE': np.mean([r.get('rmse_mean', 0) for r in all_results if 'rmse_mean' in r])
                    }
                    
                    # Добавляем MS-SSIM, если доступно
                    ms_ssim_values = [r.get('ms_ssim_mean', 0) for r in all_results if 'ms_ssim_mean' in r]
                    if ms_ssim_values:
                        aggregated_results['MS_SSIM'] = np.mean(ms_ssim_values)
                    else:
                        aggregated_results['MS_SSIM'] = ''
                    
                    # Текстурные метрики оставляем пустыми для заполнения в отдельном анализе
                    aggregated_results['Texture_Contrast'] = ''
                    aggregated_results['Texture_Homogeneity'] = ''
                    
                    # Запись результатов в CSV
                    with open(csv_path, 'a') as f:
                        row_values = [str(aggregated_results.get(col, '')) for col in metrics_columns]
                        f.write(','.join(row_values) + '\n')
                    
                    # Создаем визуализацию для одного среза
                    example_slice_idx = min_slices // 2  # Середина объема
                    ref_slice = ref_images[example_slice_idx]
                    test_slice = test_images[example_slice_idx]
                    
                    _save_clinical_comparison(
                        ref_slice, test_slice, 
                        os.path.join(output_dir, "figures", "clinical", f"{patient_id}_{protocol}_comparison.png"),
                        target_organ, aggregated_results
                    )
                else:
                    print(f"Предупреждение: не удалось проанализировать изображения для пациента {patient_id}, протокол {protocol}")
            
            except Exception as e:
                print(f"Ошибка при обработке пациента {patient_id}, протокол {protocol}: {str(e)}")
    
    print(f"Обработка клинических исследований завершена. Результаты сохранены в {output_dir}")


def _save_clinical_comparison(ref_slice, test_slice, output_path, target_organ, metrics):
    """
    Сохраняет сравнительную визуализацию референсного и тестового клинических срезов.
    
    Args:
        ref_slice: Референсный срез
        test_slice: Тестовый срез
        output_path: Путь для сохранения рисунка
        target_organ: Целевой орган ('liver' или 'lung')
        metrics: Словарь с рассчитанными метриками
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Настройка отображения в окне специфичном для органа
    if target_organ.lower() == 'lung':
        vmin, vmax = -1000, 200
    else:  # liver or other abdominal organs
        vmin, vmax = -150, 250
    
    axes[0].imshow(ref_slice, cmap='gray', vmin=vmin, vmax=vmax)
    axes[0].set_title('Референсное изображение')
    axes[1].imshow(test_slice, cmap='gray', vmin=vmin, vmax=vmax)
    axes[1].set_title(f'Тестируемое изображение ({metrics["Protocol"]})')
    
    # Добавляем маски для органов
    try:
        if target_organ.lower() == 'liver':
            mask = segment_liver(ref_slice)
        else:  # lung
            mask = segment_lung(ref_slice)
        
        # Накладываем контур маски
        contours = measure.find_contours(mask, 0.5)
        for contour in contours:
            axes[0].plot(contour[:, 1], contour[:, 0], 'r-', linewidth=0.5)
    except Exception as e:
        print(f"Ошибка при сегментации органа: {str(e)}")
    
    # Добавление информации о метриках
    info_text = f"Шум (отношение): {metrics.get('Noise_Ratio', 'N/A'):.2f}\n" \
               f"SSIM: {metrics.get('SSIM', 'N/A'):.4f}\n" \
               f"MS-SSIM: {metrics.get('MS_SSIM', 'N/A'):.4f}\n" \
               f"RMSE: {metrics.get('RMSE', 'N/A'):.2f}\n" \
               f"Проанализировано ROI: {metrics.get('Num_ROIs', 'N/A')}"
    
    plt.figtext(0.5, 0.01, info_text, ha='center', fontsize=12, bbox={'facecolor': 'white', 'alpha': 0.8, 'pad': 5})
    
    # Сохранение изображения
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
