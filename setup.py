#!/usr/bin/env python3
import os
import shlex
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
        shaders = {"vhsdecode._vulkan": ("resample", "vhs_sinc"),
                   "vhsdecode._vulkan_rf": ("rf", "vhs_rf")}
        if ext.name in shaders:
            name, symbol = shaders[ext.name]
            generated = Path(self.build_temp).resolve() / "shaders"
            generated.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                "glslangValidator", "-V", "--target-env", "vulkan1.1",
                "--vn", symbol, "-o", str(generated / f"{name}_spv.hpp"),
                f"cpp/vulkan/{name}.comp",
            ], check=True)
            ext.include_dirs.append(str(generated))
        super().build_extension(ext)


optional = []
if os.environ.get("VHS_BUILD_VULKAN") == "1":
    vulkan = extension("_vulkan", "vulkan/resampler", ["vulkan/device", "vulkan/compute", "resample"])
    vulkan.depends.append("cpp/vulkan/resample.comp")
    vulkan.libraries.append("vulkan")
    optional.append(vulkan)

    if os.environ.get("VKFFT_INCLUDE"):
        rf = extension("_vulkan_rf", "vulkan/rf", ["vulkan/device", "vulkan/fft"])
        rf.sources.append("cpp/vulkan/fft.cpp")
        rf.include_dirs.extend([
            os.environ["VKFFT_INCLUDE"],
            os.environ.get("GLSLANG_INCLUDE", "/usr/include/glslang/Include"),
        ])
        rf.depends.append("cpp/vulkan/rf.comp")
        rf.libraries.append("vulkan")
        # Debian glslang and SPIRV-Tools ship interdependent static archives.
        libs = subprocess.check_output(["pkg-config", "--libs", "spirv"], text=True)
        rf.extra_link_args.extend([
            "-Wl,--start-group", *shlex.split(libs), "-Wl,--end-group", "-pthread",
        ])
        optional.append(rf)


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
        *optional,
        extension("_native", "bindings", ["angles", "demod", "filter", "resample", "sync", "video"]),
        extension("_chroma", "chroma"),
        extension("_pipeline", "pipeline", ["workers", "block_cache"]),
        extension("_audio_pipeline", "audio_pipeline"),
        extension("sync", "lines", ["lines", "refine"]),
        extension("linear_filter", "linear_filter"),
    ],
)
