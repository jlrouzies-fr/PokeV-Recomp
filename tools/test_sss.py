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
parser.add_argument("--transmission", type=int, choices=range(101), metavar="0..100")
parser.add_argument("--pair", type=int, help="check the two PNG files captured at this frame")
args = parser.parse_args()
if (args.pair is not None or args.transmission is not None) and not args.log:
    parser.error("--pair and --transmission require --log")
source = (Path(__file__).resolve().parents[1] / 'runtime/nvn/vulkan/shaders.c').read_text(encoding='utf8')
with tempfile.TemporaryDirectory() as folder:
    for name in ('sss.frag', 'sss_add.frag', 'sss_view.frag'):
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
    if args.transmission is not None and f"transmission {args.transmission / 100:.2f}" not in text:
        raise SystemExit("Incorrect transmission strength")
    if args.pair is not None:
        if f"[sss] captured paired lighting views at {args.pair}\n" not in text:
            raise SystemExit("Missing pair in log")
        from PIL import Image, ImageChops
        prefix = args.log.parent / "build" / f"skin_{args.pair:05d}"
        with Image.open(f"{prefix}_before.png") as a, Image.open(f"{prefix}_after.png") as b:
            if a.size != b.size:
                raise SystemExit("Mismatched dimensions")
            diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
            if not diff.getbbox():
                raise SystemExit("Transmission made no visible change")
            print("Frame", args.pair, a.size, "changed bounds", diff.getbbox())
print('Skin diffusion checks passed')
