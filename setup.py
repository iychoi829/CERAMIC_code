from setuptools import find_packages, setup

setup(
    name="ceramic",
    version="1.0.0",
    description="Discrete codebook retrieval for clinical prediction with missing modalities",
    packages=find_packages(include=["ceramic", "ceramic.*"]),
    python_requires=">=3.10",
)
