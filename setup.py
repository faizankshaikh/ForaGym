from setuptools import setup, find_packages

setup(
    name='ForaGym',
    version='0.0.1',
    packages=find_packages(),
    package_data={"foragym.data": ["*.csv"]},
    install_requires=[
        "gymnasium>=0.26.3",
        "numpy",
        "pandas"
    ],
)