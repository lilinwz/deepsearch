from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent


def parse_requirements(filename):
    """Load requirements from a pip requirements file."""
    with (ROOT / filename).open(encoding="utf-8") as handle:
        lines = (line.strip() for line in handle)
        return [line for line in lines if line and not line.startswith("#")]


setup(
    name="mmseeker",
    version="0.1.0",
    description="MMSeeker multimodal web inference and query-generation toolkit",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=parse_requirements("requirements.txt"),
    extras_require={"dev": ["pytest", "ruff"]},
)
