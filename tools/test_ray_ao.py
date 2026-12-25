"""Compile the Vulkan visibility pass with and without the ray query path."""
import ast
from pathlib import Path
import re
import subprocess
import tempfile


def strings(block):
    return "".join(ast.literal_eval(s) for s in re.findall(r'^\s*("(?:\\.|[^"\\])*")', block, re.M))


def stages():
    src = (Path(__file__).resolve().parents[1] / "runtime/nvn/vulkan/shaders.c").read_text(encoding="utf-8")
    src = src.split("static const char gtao_common[] =", 1)[1]
    row = src.split("bool rq =", 1)
    common = strings(row[0])
    body = strings(row[1].split("static const char body[] =", 1)[1].split("const char *def =", 1)[0])
    prefix = ast.literal_eval(row[1].split("const char *prefix = rq ? ", 1)[1].splitlines()[0].rsplit(" : ", 1)[0])
    yield common + "#define GN\n" + body
    yield prefix + common.split("\n", 1)[1] + "#define GN\n" + body


with tempfile.TemporaryDirectory() as temp:
    for index, src in enumerate(stages()):
        shader = Path(temp) / "ao.frag"
        shader.write_text(src, encoding="utf-8")
        spv = shader.with_suffix(".spv")
        subprocess.run(["glslc", "--target-env=vulkan1.2", shader, "-o", spv], check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
        assert (b"SPV_KHR_ray_query" in spv.read_bytes()) == bool(index)
print("Raster and ray AO shaders validated")
