from setuptools import setup

setup(
    name='ForaGym',
    version='0.0.1',
    packages=['foragym'],
    install_requires=[
        "gymnasium>=0.26.3",
        "numpy",
        "pandas"
    ],
)