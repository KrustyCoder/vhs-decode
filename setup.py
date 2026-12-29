#!/usr/bin/env python3
import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup


def extension(name, source, headers=()):
    # Reassociation or implicit FMA can change the last bit of a TBC sample.
    flags = ["/fp:strict"] if sys.platform == "win32" else [
        "-O3", "-fno-fast-math", "-ffp-contract=off"
    ]
    return Pybind11Extension(
        f"vhsdecode.{name}",
        [f"cpp/{source}.cpp"],
        cxx_std=17,
        depends=[f"cpp/{header}.hpp" for header in headers],
        extra_compile_args=flags,
    )


setup(
    py_modules=["vhsd_rust"],
    packages=[
        "lddecode",
        "vhsdecode",
        "vhsdecode.addons",
        "vhsdecode.format_defs",
        "cvbsdecode",
        "vhsdecode.hifi",
        "filter_tune",
    ],
    scripts=["ld-cut", "scripts/cx-expander", "decode.py"],
    ext_modules=[
        extension("_native", "bindings", ["angles", "demod", "filter", "resample", "sync", "video"]),
        extension("_chroma", "chroma"),
        extension("_pipeline", "pipeline", ["workers", "block_cache"]),
        extension("_audio_pipeline", "audio_pipeline"),
        extension("sync", "lines", ["lines", "refine"]),
        extension("linear_filter", "linear_filter"),
    ],
)
