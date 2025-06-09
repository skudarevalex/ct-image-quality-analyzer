@echo off
echo ======================================================
echo    Philips CT Image Quality Analyzer - Первый запуск
echo ======================================================
echo.

:: Проверка наличия Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ОШИБКА: Python не найден. Установите Python и добавьте его в PATH.
    pause
    exit /b 1
)

:: Проверка структуры проекта
if not exist "src\" (
    echo ОШИБКА: Папка src не найдена. Убедитесь, что вы находитесь в корне проекта.
    pause
    exit /b 1
)

:: Создание необходимых папок
echo Создание структуры папок...
mkdir data\raw\phantoms\reference 2>nul
mkdir data\raw\phantoms\test 2>nul
mkdir data\raw\phantoms\physics_layer 2>nul
mkdir data\results 2>nul
mkdir debug_output 2>nul
mkdir debug_mtf 2>nul

:: Проверка наличия DICOM файлов
echo.
echo Проверка наличия данных...
set phantom_found=0

if exist "data\raw\phantoms\reference\*.dcm" set phantom_found=1
if exist "data\raw\phantoms\reference\*.DCM" set phantom_found=1

if %phantom_found%==0 (
    echo.
    echo ВНИМАНИЕ: DICOM файлы не найдены в data\raw\phantoms\reference\
    echo.
    echo Убедитесь, что вы:
    echo 1. Провели сканирование фантома согласно инструкции
    echo 2. Скопировали DICOM файлы в правильную структуру папок
    echo 3. Переименовали папки согласно требованиям
    echo.
    echo Продолжить без данных для настройки структуры? (y/n)
    set /p continue=
    if /i not "%continue%"=="y" (
        echo Настройте данные и запустите скрипт снова.
        pause
        exit /b 1
    )
)

:: Установка зависимостей
echo.
echo Установка зависимостей...
python -m pip install --upgrade pip
pip install -e .

if errorlevel 1 (
    echo ОШИБКА: Не удалось установить зависимости.
    echo Попробуйте запустить: pip install -r requirements.txt
    pause
    exit /b 1
)

:: Запуск отладочных скриптов для анализа данных
if %phantom_found%==1 (
    echo.
    echo ================================================
    echo          АНАЛИЗ DICOM МЕТАДАННЫХ
    echo ================================================
    
    :: Поиск референсного файла
    for %%f in ("data\raw\phantoms\reference\*.dcm" "data\raw\phantoms\reference\*.DCM") do (
        if exist "%%f" (
            echo Анализ референсного файла: %%f
            python scripts\debug_dicom.py --input "%%f" --output debug_output
            goto :found_ref
        )
    )
    
    :found_ref
    
    :: Поиск Physics Layer для MTF анализа
    echo.
    echo ================================================
    echo              АНАЛИЗ MTF ПРОВОЛОКИ
    echo ================================================
    
    set physics_found=0
    for %%f in ("data\raw\phantoms\physics_layer\*.dcm" "data\raw\phantoms\physics_layer\*.DCM") do (
        if exist "%%f" (
            echo Анализ Physics Layer: %%f
            python scripts\debug_mtf.py --input "%%f" --output debug_mtf
            set physics_found=1
            goto :found_physics
        )
    )
    
    :found_physics
    
    if %physics_found%==0 (
        echo ВНИМАНИЕ: Physics Layer не найден для анализа MTF
        echo Убедитесь, что вы скопировали файлы Physics Layer в:
        echo data\raw\phantoms\physics_layer\
    )
)

:: Интерактивный ввод параметров анализа
echo.
echo ================================================
echo         НАСТРОЙКА ПАРАМЕТРОВ АНАЛИЗА
echo ================================================

echo.
echo Изучите результаты отладочных скриптов в папках:
echo - debug_output\ (анализ DICOM метаданных)
echo - debug_mtf\ (анализ MTF проволоки)
echo.

if %phantom_found%==1 (
    echo На основе анализа введите параметры для ROI:
    echo.
    
    :: Ввод координат ROI
    set /p signal_roi="Signal ROI (x,y,width,height), например 200,200,30,30: "
    if "%signal_roi%"=="" set signal_roi=200,200,30,30
    
    set /p background_roi="Background ROI (x,y,width,height), например 250,200,30,30: "
    if "%background_roi%"=="" set background_roi=250,200,30,30
    
    set /p metrics_roi="Metrics ROI (x,y,width,height), например 150,150,200,200: "
    if "%metrics_roi%"=="" set metrics_roi=150,150,200,200
    
    echo.
    set /p use_wire="Использовать анализ MTF по проволоке? (y/n) [y]: "
    if "%use_wire%"=="" set use_wire=y
    
    if /i "%use_wire%"=="y" (
        set /p wire_roi="Wire ROI (x,y,width,height), например 250,250,40,40: "
        if "%wire_roi%"=="" set wire_roi=250,250,40,40
        set wire_flag=--use_wire_mtf --wire_roi %wire_roi%
    ) else (
        set /p edge_roi="Edge ROI (x,y,width,height), например 200,100,30,30: "
        if "%edge_roi%"=="" set edge_roi=200,100,30,30
        set wire_flag=--edge_roi %edge_roi%
    )
    
    set /p pixel_size="Размер пикселя в мм (из анализа DICOM) [0.488]: "
    if "%pixel_size%"=="" set pixel_size=0.488
    
    :: Выбор метрик для анализа
    echo.
    echo Выберите метрики для анализа:
    echo 1. Базовые (noise, cnr)
    echo 2. Структурные (noise, cnr, ssim, msssim)
    echo 3. Все доступные (noise, cnr, ssim, msssim, rmse)
    set /p metrics_choice="Выбор (1-3) [2]: "
    if "%metrics_choice%"=="" set metrics_choice=2
    
    if "%metrics_choice%"=="1" set metrics=noise,cnr
    if "%metrics_choice%"=="2" set metrics=noise,cnr,ssim,msssim
    if "%metrics_choice%"=="3" set metrics=noise,cnr,ssim,msssim,rmse
    
    :: Создание уникального имени папки результатов
    for /f "tokens=2 delims==" %%a in ('wmic OS Get localdatetime /value') do set "dt=%%a"
    set "YY=%dt:~2,2%" & set "YYYY=%dt:~0,4%" & set "MM=%dt:~4,2%" & set "DD=%dt:~6,2%"
    set "HH=%dt:~8,2%" & set "Min=%dt:~10,2%" & set "Sec=%dt:~12,2%"
    set "timestamp=%YYYY%-%MM%-%DD%_%HH%-%Min%-%Sec%"
    set "output_dir=data\results\phantom_first_run_%timestamp%"
    
    echo.
    echo ================================================
    echo            ЗАПУСК АНАЛИЗА ФАНТОМА
    echo ================================================
    echo.
    echo Параметры анализа:
    echo - Signal ROI: %signal_roi%
    echo - Background ROI: %background_roi%
    echo - Metrics ROI: %metrics_roi%
    echo - Размер пикселя: %pixel_size% мм
    echo - Метрики: %metrics%
    echo - Результаты: %output_dir%
    if /i "%use_wire%"=="y" echo - Wire ROI: %wire_roi%
    echo.
    
    set /p confirm="Начать анализ? (y/n) [y]: "
    if "%confirm%"=="" set confirm=y
    
    if /i "%confirm%"=="y" (
        echo.
        echo Запуск анализа фантомных изображений...
        
        python scripts\run_phantom_analysis.py ^
            --reference data\raw\phantoms\reference ^
            --test data\raw\phantoms\test ^
            --output "%output_dir%" ^
            --signal_roi %signal_roi% ^
            --background_roi %background_roi% ^
            --metrics_roi %metrics_roi% ^
            %wire_flag% ^
            --pixel_size %pixel_size% ^
            --metrics "%metrics%" ^
            --create_plots
        
        if errorlevel 1 (
            echo.
            echo ОШИБКА: Анализ завершился с ошибкой.
            echo Проверьте:
            echo 1. Правильность координат ROI
            echo 2. Наличие всех DICOM файлов
            echo 3. Корректность структуры папок
            pause
            exit /b 1
        )
        
        echo.
        echo ================================================
        echo           ГЕНЕРАЦИЯ ВИЗУАЛИЗАЦИЙ
        echo ================================================
        
        if exist "%output_dir%\csv\phantoms\phantom_metrics_results.csv" (
            echo Генерация графиков и визуализаций...
            
            python scripts\generate_visualizations.py ^
                --data "%output_dir%\csv\phantoms\phantom_metrics_results.csv" ^
                --output "%output_dir%\figures\phantoms" ^
                --reference_algorithm iDose4_L4 ^
                --reference_dose 100 ^
                --plot_types "heatmap,lineplot,radar,bar" ^
                --metrics "%metrics%"
            
            echo.
            echo ✅ АНАЛИЗ ЗАВЕРШЕН УСПЕШНО!
            echo.
            echo Результаты сохранены в: %output_dir%
            echo.
            echo Файлы результатов:
            echo - CSV данные: %output_dir%\csv\phantoms\
            echo - Графики: %output_dir%\figures\phantoms\
            echo - Изображения срезов: %output_dir%\figures\phantoms\slices\
            echo.
            echo Откройте папку с результатами для просмотра:
            explorer "%output_dir%"
            
        ) else (
            echo ОШИБКА: Файл результатов не найден.
            echo Проверьте лог выполнения выше.
            pause
            exit /b 1
        )
    )
) else (
    echo.
    echo Данные для анализа не найдены.
    echo Следуйте инструкции по подготовке данных.
)

echo.
echo ================================================
echo                  ЗАВЕРШЕНИЕ
echo ================================================
echo.
echo Первый запуск завершен.
echo.
echo Следующие шаги:
echo 1. Изучите результаты анализа
echo 2. При необходимости скорректируйте ROI координаты
echo 3. Проведите дополнительные анализы с различными параметрами
echo 4. Переходите к клиническим исследованиям
echo.
pause