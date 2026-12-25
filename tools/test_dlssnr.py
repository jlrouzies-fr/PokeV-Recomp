"""Check an isolated Vulkan neural rendering smoke test."""
import argparse
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("log", type=Path)
parser.add_argument("--path-height", action="store_true")
parser.add_argument("--strict", action="store_true")
args = parser.parse_args()
text = args.log.read_text(encoding="utf-8", errors="replace")
required = ["[nr] feature 18 available=1", "[nr] created ", "[nr] evaluated neural rendering before HUD",
            "[vk] saved build/frames/"]
if args.strict:
    required += ["[vk] validation enabled (stop on error)", "[vk] validation run: ending"]
if args.path_height:
    required.append("[stone] relief draw 8592a4810605abf8")
for marker in required:
    if marker not in text:
        raise SystemExit(f"Missing {marker}")
if re.search(r"VUID-|\[nr\] NGX failed|validation error|device lost", text, re.I):
    raise SystemExit("Vulkan or neural rendering failure")
print("Neural rendering evaluated and frame captured")
