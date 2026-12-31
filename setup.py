"""Setup shim for the FlaxSegment package.

All package metadata and runtime dependency definitions live in
``pyproject.toml`` (PEP 621). ``VERSION`` must match ``pyproject.toml``
and ``flaxsegment.__version__``.
"""

import setuptools

VERSION = "0.1.0"

setuptools.setup(version=VERSION)
