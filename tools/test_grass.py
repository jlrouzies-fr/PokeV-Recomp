"""Exercise the grass shader guards and validate all three generated stages, without a GPU."""
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parent.parent
cc = shlex.split(os.environ.get("CC", "clang"))
with tempfile.TemporaryDirectory() as folder:
    exe = Path(folder) / ("test.exe" if os.name == "nt" else "test")
    subprocess.run(cc + ["-std=gnu11", "-Wall", "-Wextra", "-Werror", "-Iruntime",
                         "runtime/nvn/vulkan/grass.c", "runtime/nvn/vulkan/fur.c",
                         "tools/test_grass.c", "-o", str(exe)],
                   cwd=root, check=True)
    subprocess.run([exe], cwd=folder, check=True)
    if shutil.which("glslc"):
        for shader in ("shell.vert", "shell.geom", "shell.frag", "fur.vert", "fur.geom", "fur.frag", "eye.frag"):
            subprocess.run(["glslc", "--target-env=vulkan1.2", shader, "-o", "test.spv"],
                           cwd=folder, check=True)
            if shutil.which("spirv-val"):
                subprocess.run(["spirv-val", "--target-env", "vulkan1.2", "test.spv"], cwd=folder, check=True)
    else:
        print("glslc unavailable, skipped shader compilation")
print("Grass and fur shader tests passed")
