"""Compile the built-in ray probe and check a captured GPU run if supplied."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import tempfile


def probe_shader():
    source = (Path(__file__).resolve().parents[1] / "runtime/nvn/vulkan/ray.c").read_text(encoding="utf-8")
    fragment = source.split("static const char probe_shader[] =", 1)[1].split("\n\n", 1)[0]
    return "".join(ast.literal_eval(line.strip().removesuffix(";")) for line in fragment.splitlines() if line.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="stderr from a launch with LARECOMP_RAY_QUERY=1")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        comp = Path(temp) / "probe.comp"
        comp.write_text(probe_shader(), encoding="utf-8")
        for api in ("vulkan1.2", "vulkan1.3"):
            spv = comp.with_suffix(".spv")
            subprocess.run(["glslc", "--target-env=" + api, comp, "-o", spv], check=True)
            subprocess.run(["spirv-val", "--target-env", api, spv], check=True)
            print(api, "compute shader validated")
    if args.log:
        log = args.log.read_text(encoding="utf-8", errors="replace")
        hits = re.findall(r"\[ray\] probe hit=([\d.-]+) miss=([\d.-]+) PASS", log)
        if not hits or "[ray] probe failed" in log or any(
                abs(float(hit) - 2) > .001 or float(miss) != -1 for hit, miss in hits):
            raise SystemExit("Expected a triangle hit at distance 2 and a miss")
        print("GPU probe verified")


if __name__ == "__main__":
    main()
