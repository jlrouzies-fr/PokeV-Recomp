"""Bake raised details over a shared terrain tile. Requires NumPy, Pillow and SciPy."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def coverage(height, threshold, feather):
    """Keep the original raised islands, with a smooth skirt on the ground."""
    if not (0 < threshold < 1 and np.isfinite(feather) and feather > 0):
        raise ValueError('threshold must be in (0,1) and feather must be positive')
    raised = height >= threshold
    if not raised.any() or raised.all():
        raise ValueError('expected a height map with distinct ground and raised areas')
    distance = distance_transform_edt(~raised)
    w = np.clip(1 - distance / feather, 0, 1).astype(np.float32)
    return w*w*(3 - 2*w)


def blend(detail, ground, weight):
    if detail.shape != ground.shape or detail.shape[:2] != weight.shape:
        raise ValueError('incompatible detail, ground and weight dimensions')
    return ground + (detail - ground) * weight[..., None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('path_rgba', 'path_normal', 'ground_rgb', 'ground_normal', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--threshold', type=float, default=.20)
    parser.add_argument('--feather', type=float, default=27, help='transition width in output texels')
    parser.add_argument('--floor', type=float, default=0, help='height value of the original flat base')
    parser.add_argument('--offset', type=float, nargs=3, default=(0, 0, 0), help='ground RGB correction in 8-bit units')
    args = parser.parse_args()
    if not 0 <= args.floor < args.threshold:
        parser.error('floor must be nonnegative and below threshold')
    with Image.open(args.path_rgba) as image:
        if 'A' not in image.getbands():
            parser.error('path alpha must carry height')
        path = np.asarray(image.convert('RGBA'), dtype=np.float32) / 255
        size = image.size

    def read(file):
        with Image.open(file) as im:
            if im.width * size[1] != im.height * size[0]:
                raise ValueError(f'{file}: different aspect ratio')
            return np.asarray(im.convert('RGB').resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 255

    h = path[..., 3]
    w = coverage(h, args.threshold, args.feather)
    soil = np.clip(read(args.ground_rgb) + np.asarray(args.offset, dtype=np.float32)/255, 0, 1)
    soil_n = read(args.ground_normal).copy()
    soil_n[..., 2] = 0  # destination uses only tangent X and Y in RG
    color = blend(path[..., :3], soil, w)
    normal = blend(read(args.path_normal), soil_n, w)
    raised = np.maximum(0, h - args.floor) * w
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in [('path', np.dstack((color, raised))), ('normal', normal),
                       ('ground', soil), ('ground_normal', soil_n), ('coverage', w)]:
        Image.fromarray(np.rint(data * 255).clip(0, 255).astype('uint8')).save(args.out / (name + '.png'))


if __name__ == '__main__':
    main()
