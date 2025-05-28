# CT Image Quality Analysis Framework

Фреймворк для комплексной оценки качества КТ-изображений при использовании различных алгоритмов реконструкции и доз облучения. Особое внимание уделяется сравнению технологии Philips Precise Image с традиционными методами реконструкции.

## 🚀 Быстрый старт

### 1. Установка зависимостей

```bash
# Клонирование репозитория
git clone 
cd ct-image-quality

# Установка зависимостей
pip install -r requirements.txt

# Установка проекта как пакета (рекомендуется)
pip install -e .
```

### 2. Проверка установки

```bash
python test_installation.py
```

### 3. Подготовка данных

Создайте структуру папок для данных:

```bash
mkdir -p data/raw/phantoms/reference
mkdir -p data/raw/phantoms/test  
mkdir -p data/raw/clinical/reference
mkdir -p data/raw/clinical/test
mkdir -p data/results
```

## 📁 Структура проекта

```
ct-image-quality/
├── README.md                   # Документация
├── requirements.txt            # Зависимости
├── setup.py                    # Установка пакета
├── config.yaml                 # Конфигурация
├── test_installation.py        # Тест установки
├── .gitignore                  # Git ignore
├── src/                        # Исходный код
│   ├── __init__.py
│   ├── data/                   # Загрузка данных
│   │   ├── __init__.py
│   │   └── loaders.py
│   ├── metrics/                # Метрики качества
│   │   ├── __init__.py
│   │   ├── traditional.py      # Шум, CNR, SNR
│   │   ├── structural.py       # SSIM, MS-SSIM, RMSE
│   │   ├── noise.py            # NPS анализ
│   │   ├── transfer.py         # MTF, TTF
│   │   └── detectability.py    # Индекс обнаружения
│   ├── analysis/               # Анализ изображений
│   │   ├── __init__.py
│   │   ├── clinical.py
│   │   └── phantom.py
│   └── visualization/          # Визуализация
│       ├── __init__.py
│       └── plots.py
├── scripts/                    # Скрипты запуска
│   ├── run_phantom_analysis.py
│   ├── run_clinical_analysis.py
│   └── generate_visualizations.py
└── data/                       # Данные (в .gitignore)
    ├── raw/                    # Исходные DICOM
    ├── processed/              # Обработанные данные
    └── results/                # Результаты анализа
```

## 🔧 Использование

### Анализ фантомных исследований

```bash
python scripts/run_phantom_analysis.py \
    --reference data/raw/phantoms/reference \
    --test data/raw/phantoms/test \
    --output data/results \
    --signal_roi 100,100,20,20 \
    --background_roi 150,100,20,20 \
    --metrics_roi 50,50,150,150 \
    --edge_roi 200,100,30,30 \
    --pixel_size 0.6836 \
    --create_plots
```

### Анализ с MTF по проволоке

```bash
python scripts/run_phantom_analysis.py \
    --reference data/raw/phantoms/reference \
    --test data/raw/phantoms/test \
    --output data/results \
    --signal_roi 100,100,20,20 \
    --background_roi 150,100,20,20 \
    --metrics_roi 50,50,150,150 \
    --wire_roi 200,100,30,30 \
    --use_wire_mtf \
    --pixel_size 0.6836
```

### Анализ клинических исследований

```bash
python scripts/run_clinical_analysis.py \
    --reference data/raw/clinical/reference \
    --test data/raw/clinical/test \
    --output data/results \
    --target_organ liver
```

### Генерация визуализаций

```bash
python scripts/generate_visualizations.py \
    --data data/results/csv/phantoms/phantom_metrics_results.csv \
    --output data/results/figures/phantoms \
    --reference_algorithm iDose4_L4 \
    --reference_dose 100
```

## 📊 Поддерживаемые метрики

### Традиционные метрики
- **Шум** - стандартное отклонение в гомогенных областях
- **CNR** - отношение контраст/шум  
- **SNR** - отношение сигнал/шум

### Структурные метрики
- **SSIM** - индекс структурного сходства
- **MS-SSIM** - многомасштабный SSIM
- **RMSE** - среднеквадратичная ошибка

### Шумовые характеристики
- **NPS** - шумовой спектр мощности
- **f_av** - средняя пространственная частота шума

### Функции передачи
- **MTF** - функция передачи модуляции (по краю или проволоке)
- **TTF** - функция передачи задачи

### Комплексные метрики  
- **d'** - индекс обнаружения для различных клинических задач

## ⚙️ Конфигурация

Отредактируйте файл `config.yaml` для настройки параметров анализа:

```yaml
analysis:
  default_pixel_size: 0.6836
  lesion_sizes: [3, 5, 10]
  lesion_contrasts: [25, 50, 100]

roi:
  signal: [100, 100, 20, 20]
  background: [150, 100, 20, 20]
  # ... другие настройки
```

## 🐛 Устранение неполадок

### Проблемы с импортами

Если возникают ошибки импорта:

```bash
# Установите проект как пакет
pip install -e .

# Или добавьте в PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### Проблемы с DICOM файлами

Убедитесь, что:
- DICOM файлы имеют расширения `.dcm` или `.DCM`
- Файлы не повреждены
- Есть права на чтение файлов

### Проблемы с памятью

Для больших наборов данных:
- Используйте параметр `--slice_range` для ограничения обрабатываемых срезов
- Увеличьте виртуальную память системы
- Обрабатывайте данные пачками

## 📈 Примеры результатов

Фреймворк генерирует:

1. **CSV файлы** с количественными метриками
2. **Графики зависимости** метрик от дозы
3. **Тепловые карты** сравнения алгоритмов
4. **Лепестковые диаграммы** комплексного сравнения
5. **Анализ потенциала снижения дозы**

## 🤝 Вклад в проект

1. Создайте fork репозитория
2. Создайте ветку для новой функции (`git checkout -b feature/amazing-feature`)
3. Зафиксируйте изменения (`git commit -m 'Add amazing feature'`)
4. Отправьте в ветку (`git push origin feature/amazing-feature`)
5. Создайте Pull Request

## 📝 Лицензия

Проект разработан для внутреннего использования в рамках Philips Clinical Science GIG.

## 👨‍💻 Автор

**Alexey Skudarev**  
Senior Clinical Application Specialist CT/AMI, Philips RCA  
📧 skudarevalex@gmail.com

---

## 🔬 Научная основа

Этот фреймворк основан на рекомендациях из следующих источников:

- AAPM Task Group 233: Performance evaluation of computed tomography systems
- IEC 61223-3-5: X-ray equipment for computed tomography
- Современные публикации по оценке алгоритмов реконструкции CT

Подробную документацию по методологии см. в папке `docs/`.