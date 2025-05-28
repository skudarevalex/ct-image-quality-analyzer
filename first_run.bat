@echo off
echo Подготовка первого запуска CT Image Quality...

:: Проверка наличия папок
if not exist data\raw\phantoms\reference (
    echo Ошибка: Директория data\raw\phantoms\reference не существует!
    echo Создайте структуру папок и скопируйте DICOM файлы согласно инструкции.
    pause
    exit /b 1
)

if not exist data\raw\phantoms\test (
    echo Ошибка: Директория data\raw\phantoms\test не существует!
    echo Создайте структуру папок и скопируйте DICOM файлы согласно инструкции.
    pause
    exit /b 1
)

:: Активация виртуальной среды, если используется
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
    echo Виртуальная среда активирована.
)

:: Создание директорий для результатов
mkdir data\results 2>nul
mkdir data\debug 2>nul

:: Анализ DICOM метаданных и визуализация ROI
echo.
echo === Анализ DICOM файлов ===
python scripts/debug_dicom.py
if %ERRORLEVEL% NEQ 0 (
    echo Ошибка при анализе DICOM файлов!
    pause
    exit /b 1
)

:: Проверка проволоки для MTF (если есть Physics Layer)
echo.
echo === Анализ Physics Layer для MTF ===
python scripts/debug_mtf.py
if %ERRORLEVEL% NEQ 0 (
    echo Предупреждение: Проблемы при анализе Physics Layer.
    echo Это может повлиять на расчет MTF, но анализ будет продолжен.
)

:: Установка переменных для запуска основного анализа
set RESULT_DIR=data\results\phantom_first_run_%date:~-4,4%%date:~-10,2%%date:~-7,2%
set REFERENCE_PATH=data\raw\phantoms\reference
set TEST_PATH=data\raw\phantoms\test

:: Запрос параметров ROI и pixel_size
echo.
echo === Параметры для запуска анализа ===
set /p SIGNAL_ROI="Координаты signal_roi (x,y,width,height) [200,200,30,30]: "
if "%SIGNAL_ROI%"=="" set SIGNAL_ROI=200,200,30,30

set /p BACKGROUND_ROI="Координаты background_roi (x,y,width,height) [250,200,30,30]: "
if "%BACKGROUND_ROI%"=="" set BACKGROUND_ROI=250,200,30,30

set /p METRICS_ROI="Координаты metrics_roi (x,y,width,height) [150,150,200,200]: "
if "%METRICS_ROI%"=="" set METRICS_ROI=150,150,200,200

set /p EDGE_ROI="Координаты edge_roi или wire_roi (x,y,width,height) [250,250,20,20]: "
if "%EDGE_ROI%"=="" set EDGE_ROI=250,250,20,20

set /p PIXEL_SIZE="Размер пикселя в мм [0.488]: "
if "%PIXEL_SIZE%"=="" set PIXEL_SIZE=0.488

:: Запрос режима расчета MTF
echo.
set /p MTF_METHOD="Использовать расчет MTF по проволоке? (y/n) [y]: "
if "%MTF_METHOD%"=="" set MTF_METHOD=y

:: Запуск основного анализа с минимальным набором метрик
echo.
echo === Запуск анализа фантомных изображений ===
if /i "%MTF_METHOD%"=="y" (
    echo Используется расчет MTF по проволоке...
    python scripts/run_phantom_analysis.py ^
        --reference %REFERENCE_PATH% ^
        --test %TEST_PATH% ^
        --output %RESULT_DIR% ^
        --signal_roi %SIGNAL_ROI% ^
        --background_roi %BACKGROUND_ROI% ^
        --metrics_roi %METRICS_ROI% ^
        --wire_roi %EDGE_ROI% ^
        --pixel_size %PIXEL_SIZE% ^
        --use_wire_mtf ^
        --metrics "noise,cnr,ssim,msssim"
) else (
    echo Используется стандартный расчет MTF по краю...
    python scripts/run_phantom_analysis.py ^
        --reference %REFERENCE_PATH% ^
        --test %TEST_PATH% ^
        --output %RESULT_DIR% ^
        --signal_roi %SIGNAL_ROI% ^
        --background_roi %BACKGROUND_ROI% ^
        --metrics_roi %METRICS_ROI% ^
        --edge_roi %EDGE_ROI% ^
        --pixel_size %PIXEL_SIZE% ^
        --metrics "noise,cnr,ssim,msssim"
)

if %ERRORLEVEL% NEQ 0 (
    echo Ошибка при выполнении анализа фантомных изображений!
    pause
    exit /b 1
)

:: Создание визуализаций
echo.
echo === Создание визуализаций ===
python scripts/generate_visualizations.py ^
    --data %RESULT_DIR%/csv/phantoms/phantom_metrics_results.csv ^
    --output %RESULT_DIR%/figures/phantoms ^
    --reference_algorithm iDose4_L4 ^
    --reference_dose 100 ^
    --plot_types "heatmap,lineplot,radar,bar" ^
    --metrics "noise,cnr,ssim,msssim"

if %ERRORLEVEL% NEQ 0 (
    echo Ошибка при создании визуализаций!
) else (
    echo Визуализации успешно созданы.
)

echo.
echo === Первый запуск успешно завершен ===
echo Результаты сохранены в папке: %RESULT_DIR%
echo.
echo Проверьте следующие файлы/директории:
echo - %RESULT_DIR%\csv\phantoms\phantom_metrics_results.csv - основные метрики
echo - %RESULT_DIR%\figures\phantoms - визуализации и графики
echo.

pause