"""Compile the palette pass and optionally verify a captured validation run."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--log', type=Path)
parser.add_argument('--wash', type=int, choices=range(101), metavar="0..100",
                    help="check the requested wash strength in a captured log")
args = parser.parse_args()
if args.wash is not None and not args.log:
    parser.error("--wash requires --log")
source = (Path(__file__).resolve().parents[1] / 'runtime/nvn/vulkan/shaders.c').read_text(encoding='utf8')
body = source.split('if (!strcmp(name, "pastel.frag")) {', 1)[1].split('\n    }', 1)[0]
shader = ''.join(ast.literal_eval(line.strip().rstrip(';')) for line in body.splitlines()
                 if line.strip().startswith('"'))
with tempfile.TemporaryDirectory() as folder:
    file = Path(folder) / 'pastel.frag'
    file.write_text(shader, encoding='utf8')
    spv = file.with_suffix('.spv')
    subprocess.run(['glslc', '--target-env=vulkan1.2', file, '-o', spv], check=True)
    subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', spv], check=True)
print('Palette shader validated')
if args.log:
    log = args.log.read_text(encoding='utf8', errors='replace')
    grade = re.search(r'\[pastel\] pre-HUD grade ([\d.]+) at (\d+x\d+)', log)
    if not grade or not 0 < float(grade[1]) <= 1:
        raise SystemExit('Missing or invalid palette strength')
    if not all(token in log for token in ('validation enabled (stop on error)', 'validation run: ending',
                                         '[vk] saved build/frames/', '(' + grade[2] + ')')):
        raise SystemExit('Incomplete validation run or wrong screenshot size')
    if 'VUID-' in log or 'validation error' in log:
        raise SystemExit('Validation failure')
    if args.wash is not None:
        wash = re.search(r'\[pastel\] pre-HUD grade [^\n]+wash (\d+\.\d+)', log)
        if not wash or round(100 * float(wash[1])) != args.wash:
            raise SystemExit('Missing or incorrect wash strength')
        print(wash[0])
    else:
        print(grade[0])
