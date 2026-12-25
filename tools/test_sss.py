"""Compile the two skin diffusion stages and optionally check a live Vulkan run."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--log', type=Path)
parser.add_argument('--strength', type=int, default=90)
parser.add_argument('--debug', action='store_true')
args = parser.parse_args()
source = (Path(__file__).resolve().parents[1] / 'runtime/nvn/vulkan/shaders.c').read_text(encoding='utf8')
with tempfile.TemporaryDirectory() as folder:
    for name in ('sss.frag', 'sss_add.frag'):
        body = source.split(f'if (!strcmp(name, "{name}")) {{', 1)[1].split('\n    }', 1)[0]
        shader = ''.join(ast.literal_eval(line.strip().rstrip(';')) for line in body.splitlines()
                         if line.strip().startswith('"'))
        path = Path(folder) / name
        path.write_text(shader, encoding='utf8')
        spv = path.with_suffix('.spv')
        subprocess.run(['glslc', '--target-env=vulkan1.2', path, '-o', spv], check=True)
        subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', spv], check=True)
if args.log:
    text = args.log.read_text(encoding='utf8', errors='replace')
    for needle in ('validation enabled (stop on error)', 'validation run: ending', '[vk] saved build/frames/'):
        if needle not in text:
            raise SystemExit('Missing ' + needle)
    if re.search(r'VUID-|validation error|device lost', text, re.I):
        raise SystemExit('Vulkan validation failed')
    enabled = '[sss] HDR diffusion' in text
    if enabled != (args.strength > 0):
        raise SystemExit('Unexpected diffusion state')
    if enabled and not re.search(r'\[sss\] HDR diffusion \d+x\d+ strength ' +
                                 re.escape(f'{args.strength/100:.2f} debug {int(args.debug)}'), text):
        raise SystemExit('Incorrect diffusion settings')
print('Skin diffusion checks passed')
