"""Build (and import) the k31i8 extension: python3 build.py [BUILD_DIR]. JIT through torch.utils.cpp_extension,
sm_103a, sources in this directory. K31I8_NVCC_EXTRA: more nvcc flags (test builds, e.g. -DK31_I8_W1)."""
import os
import sys

from torch.utils.cpp_extension import load

here = os.path.dirname(os.path.abspath(__file__))
build = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "build")
os.makedirs(build, exist_ok=True)
m = load(name="k31i8", sources=[os.path.join(here, f) for f in ("bindings.cpp", "dense_i8.cu")],
         extra_include_paths=[here, os.environ.get("K31I8_INC", "/build/inc")],
         build_directory=build, verbose=True, extra_cflags=["-O3"],
         extra_cuda_cflags=["-O3", "-gencode", "arch=compute_103a,code=sm_103a", "-lineinfo"]
         + os.environ.get("K31I8_NVCC_EXTRA", "").split())   # e.g. -DK31_I8_W1 for a test build
print("k31i8 built:", [n for n in dir(m) if not n.startswith("_")])
