"""Compile the sun pass and optionally verify a native/traced visibility capture."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
src = (root / "runtime/nvn/vulkan/shaders.c").read_text(encoding="utf-8")
body = src.split('if (!strcmp(name, "sun.frag")) {', 1)[1].split("\n    }", 1)[0]
shader = "".join(ast.literal_eval(s) for s in re.findall(r'^\s*("(?:\\.|[^"\\])*")', body, re.M))
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "sun.frag"
    path.write_text(shader, encoding="utf-8")
    spv = path.with_suffix(".spv")
    subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
    assert b"SPV_KHR_ray_query" in spv.read_bytes()

parser = argparse.ArgumentParser()
parser.add_argument("--log", type=Path)
args = parser.parse_args()
if args.log:
    from PIL import Image, ImageChops
    log = args.log.read_text(encoding="utf-8", errors="replace")
    for marker in ("validation enabled (stop on error)", "validation run: ending", "[ray] scene ready", "[sun] active frame"):
        if marker not in log:
            raise SystemExit("Missing " + marker)
    if re.search(r"VUID-|validation error|device lost|scene build failed|shader compilation failed", log, re.I):
        raise SystemExit("Validation failure")
    counts = re.findall(r"\[ray\] captured (\d+)/(\d+) triangles", log)
    if not counts or any(a != b for a,b in counts):
        raise SystemExit("Missing or truncated ray geometry")
    with Image.open(args.log.parent / "build" / "sun.png") as im:
        final, native, rays = im.convert("RGB").split()
        if ImageChops.subtract(final, native).getextrema()[1] > 1:
            raise SystemExit("Fallback shadow lost")
        h = ImageChops.subtract(native, final).histogram()
        if not sum(h[4:]) or not sum(rays.histogram()[1:255]):
            raise SystemExit("Missing traced contribution or soft edge")
        print(im.size, sum(h[4:]), "changed shadow samples")
print("Sun shader validated")
