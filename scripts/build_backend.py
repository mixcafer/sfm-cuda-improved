"""Build the pinned InstantGS training and image loading extensions without a viewer."""

import os
from pathlib import Path

from setuptools import Extension, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parents[1] / "third_party" / "InstantGS"
os.chdir(ROOT)
package = Path("instantgs")
loader = package / "interface" / "image_loader.cpp"
context = package / "interface" / "context.cpp"
sources = sorted(
    str(p) for p in package.rglob("*") if p.suffix in {".cu", ".cpp"} and p not in (context, loader)
)
headers = sorted(str(p) for p in package.rglob("*") if p.suffix in {".h", ".cuh"})
flags = [
    "-O3",
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "-ffp-contract=off",
]
includes = [str(ROOT / package)]
setup(
    name="reconstruction-backend",
    version="0.1.0",
    packages=[],
    ext_modules=[
        CUDAExtension(
            "_instantgs",
            sources,
            include_dirs=includes,
            depends=headers,
            extra_compile_args={"nvcc": ["-O3"], "cxx": flags},
        ),
        Extension(
            "instantgs_image_loader",
            [str(loader)],
            language="c++",
            include_dirs=includes,
            libraries=["jpeg", "deflate"],
            extra_compile_args=flags,
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
