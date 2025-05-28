#!/usr/bin/env python
"""
Файл настройки для установки пакета ct-image-quality.
"""

from setuptools import setup, find_packages

setup(
    name="ct-image-quality",
    version="0.1.0",
    description="Инструменты для оценки качества КТ-изображений при различных алгоритмах реконструкции и дозах облучения",
    author="Alexey Skudarev",
    author_email="skudarevalex@gmail.com",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "pandas>=1.3.0",
        "matplotlib>=3.4.0",
        "scipy>=1.7.0",
        "pydicom>=2.2.0",
        "scikit-image>=0.18.0",
        "torch>=1.9.0",
        "pytorch-msssim>=0.2.0",
        "seaborn>=0.11.0",
    ],
    entry_points={
        "console_scripts": [
            "phantom_analysis=scripts.run_phantom_analysis:main",
            "clinical_analysis=scripts.run_clinical_analysis:main",
            "generate_visualizations=scripts.generate_visualizations:main",
        ],
    },
)
