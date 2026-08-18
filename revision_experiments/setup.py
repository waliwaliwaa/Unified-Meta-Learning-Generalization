"""Compatibility shim for the server's older offline pip/setuptools stack."""

from setuptools import find_packages, setup


setup(
    name="pmlr-meta-bounds",
    version="0.1.0",
    description="Reviewer-aligned meta-generalization experiment utilities",
    package_dir={"": "src"},
    packages=find_packages("src"),
    python_requires=">=3.8,<3.13",
    install_requires=[
        "numpy>=1.23,<2",
        "torch==2.4.1",
        "matplotlib>=3.5,<3.10",
    ],
)
