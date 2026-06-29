from setuptools import setup, find_packages

setup(
    name='ForaGym',
    version='0.0.1',
    description='A Gym environment designed for simulating foraging tasks.',
    author='ForaGym Contributors',
    url='https://github.com/foragym/foragym',
    python_requires='>=3.12',
    packages=find_packages(),
    package_data={"foragym.data": ["*.csv"]},
    install_requires=[
        "gymnasium>=0.26.3",
        "numpy",
        "pandas"
    ],
)