"""Validate live ray-query passes and optionally check a renderer capture."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
src = (root / "runtime/nvn/vulkan/shaders.c").read_text(encoding="utf-8")
with tempfile.TemporaryDirectory() as folder:
    for name in ("world", "bounce", "world_filter", "world_apply"):
        path = Path(folder) / (name + ".frag")
        body = src.split('if (!strcmp(name, "' + path.name + '")) {', 1)[1].split("\n    }", 1)[0]
        shader = "".join(ast.literal_eval(s) for s in re.findall(r'^\s*("(?:\\.|[^"\\])*")', body, re.M))
        path.write_text(shader, encoding="utf-8")
        spv = path.with_suffix(".spv")
        subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
        if name in ("world", "bounce"):
            assert b"SPV_KHR_ray_query" in spv.read_bytes()
            assert "rayQueryConfirmIntersectionEXT" in shader
        if name == "world":
            assert "original" not in shader and "binding=2" not in shader

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=Path)
args = parser.parse_args()
if args.log:
    log = args.log.read_text(encoding="utf-8", errors="replace")
    for marker in ("validation enabled (stop on error)", "validation run: ending", "[world] live BVH ready",
                   "[sun] active frame", "[world] diffuse paths"):
        if marker not in log:
            raise SystemExit("Missing " + marker)
    if re.search(r"VUID-|validation error|device lost|scene build failed|shader compilation failed|\[world\].* OVERFLOW", log, re.I):
        raise SystemExit("Validation failure or scene overflow")
    counts = re.findall(r"\[world\] frame \d+ triangles (\d+)/(\d+) terrain (\d+) foliage (\d+) other (\d+) cascade (\d+)", log)
    outdoor = 0
    for row in counts:
        total, capacity, *parts = map(int, row)
        assert total == sum(parts) and total <= capacity
        if min(parts) > 0:
            outdoor += 1
    assert outdoor >= 2, "Need multiple outdoor frames with all geometry classes"
    from PIL import Image
    with Image.open(args.log.parent / "build" / "sun.png") as im:
        rgb = im.convert("RGB")
        assert rgb.getextrema() == ((0, 255),) * 3
        r, g, b = rgb.split()
        assert r.tobytes() == g.tobytes() == b.tobytes()
    print(outdoor, "outdoor samples with active geometry")
print("World shaders validated")
