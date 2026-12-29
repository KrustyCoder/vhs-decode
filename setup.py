#!/usr/bin/env python3
import os
import subprocess
import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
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


class BuildExt(build_ext):
    def build_extension(self, ext):
        if ext.name == "vhsdecode._vulkan":
            generated = Path(self.build_temp).resolve() / "shaders"
            generated.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                "glslangValidator", "-V", "--target-env", "vulkan1.1",
                "--vn", "vhs_sinc", "-o", str(generated / "resample_spv.hpp"),
                "cpp/vulkan/resample.comp",
            ], check=True)
            ext.include_dirs.append(str(generated))
        super().build_extension(ext)


optional = []
if os.environ.get("VHS_BUILD_VULKAN") == "1":
    vulkan = extension("_vulkan", "vulkan/resampler", ["vulkan/compute", "resample"])
    vulkan.depends.append("cpp/vulkan/resample.comp")
    vulkan.libraries.append("vulkan")
    optional.append(vulkan)


setup(
    cmdclass={"build_ext": BuildExt},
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
        *optional,
    ],
)
