"""Check the world geometry capture guards and generated shaders on synthetic inputs."""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
cc = shlex.split(os.environ.get("CC", "clang"))
with tempfile.TemporaryDirectory() as folder:
    exe = Path(folder) / ("test.exe" if os.name == "nt" else "test")
    subprocess.run(cc + ["-std=gnu11", "-Wall", "-Wextra", "-Werror", "-Iruntime",
                         "runtime/nvn/vulkan/grass.c", "runtime/nvn/vulkan/ray_capture.c",
                         "tools/test_ray_capture.c", "-lm", "-o", str(exe)], cwd=root, check=True)
    subprocess.run([exe], cwd=folder, check=True)
    for shader in ("test.vert", "four.geom", "six.geom", "paving.geom", "wall.geom", "ground.vert", "ground.geom", "path.geom", "branch.geom", "canopy.geom",
                   "world.vert", "world_ground.vert", "world_sparse.geom", "world_grass.geom",
                   "world_cascade.geom", "world_canopy.geom", "world_solid.geom",
                   "world_stone.geom", "world_water.geom", "world_blades.geom", "world_local.frag", "world_inline.frag", "world_diffuse.frag"):
        subprocess.run(["glslc", "--target-env=vulkan1.2", shader, "-o", "test.spv"],
                       cwd=folder, check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", "test.spv"], cwd=folder, check=True)
print("Geometry capture shaders validated")
