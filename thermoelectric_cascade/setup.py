"""
setup.py for thermoelectric_cascade
"""
from setuptools import setup, find_packages

setup(
    name="thermoelectric_cascade",
    version="0.1.0",
    author="[Author Name]",
    description=(
        "Advanced theory cascade for accurate ZT prediction in "
        "vacancy-containing chalcogenides"
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.22",
        "scipy>=1.8",
        "matplotlib>=3.5",
        "scikit-learn>=1.2",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
        "pymatgen": ["pymatgen>=2023.1"],
        "mp": ["mp_api>=0.46"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Chemistry",
    ],
)
