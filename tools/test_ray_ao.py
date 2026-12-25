"""Compile the Vulkan visibility pass with and without the ray query path."""
import argparse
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

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--log", type=Path, help="check a Vulkan validation run with an outdoor camera turn")
parser.add_argument("--ground", action="store_true", help="require terrain capture and both stone materials")
args = parser.parse_args()
if args.ground and not args.log:
    parser.error("--ground requires --log")
if args.log:
    log = args.log.read_text(encoding="utf-8", errors="replace")
    if "[vk] validation enabled (stop on error)" not in log or "[vk] validation run: ending" not in log:
        raise SystemExit("Expected a complete strict Vulkan validation run")
    if "VUID-" in log or "[ray] scene build failed" in log or "[ray] world AO active" not in log:
        raise SystemExit("Ray AO inactive or validation failure")
    frames = list(map(int, re.findall(r"\[ray\] scene ready from frame (\d+)", log)))
    counts = re.findall(r"\[ray\] captured (\d+)/(\d+) triangles", log)
    if len(frames) < 2 or any(b <= a for a, b in zip(frames, frames[1:])):
        raise SystemExit("Expected multiple completed scene builds in order")
    if len(counts) < len(frames) or any(int(a) <= 0 or a != b for a, b in counts):
        raise SystemExit("Missing or truncated triangle capture")
    print(f"Verified {len(frames)} published ray scenes")
    if args.ground:
        if "[ray] capture shader ready (2 varyings)" not in log:
            raise SystemExit("Terrain capture shader missing")
        for material in ("accd52c92c1bfb3c", "e8527beec660be1e"):
            if f"[stone] relief draw {material}," not in log:
                raise SystemExit(f"Missing stone draw {material}")
        print("Verified terrain shader and both stone draws")
