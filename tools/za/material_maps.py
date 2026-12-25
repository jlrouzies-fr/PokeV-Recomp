"""Bake local height fields into the runtime's two-channel normals and red roughness."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def bake(height, normal, roughness, strength, variation, wrap=False, flip_y=False, mask=None):
    """Inputs are float32 in [0,1]. White is raised. Normal stores XY in RG."""
    padded = np.pad(height, 1, mode='wrap' if wrap else 'edge')
    dx = (padded[1:-1, 2:] - padded[1:-1, :-2]) * (strength / 2)
    dy = (padded[2:, 1:-1] - padded[:-2, 1:-1]) * (strength / 2)
    if mask is not None:
        if mask.shape != height.shape or not np.all((mask >= 0) & (mask <= 1)):
            raise ValueError('mask must match height and contain finite values in [0,1]')
        # Mask each derivative stencil, not the height field. A step at a
        # material boundary must neither emboss the edge nor pull in its neighbor.
        m = np.pad(mask, 1, mode='wrap' if wrap else 'edge')
        dx *= np.minimum(mask, np.minimum(m[1:-1, 2:], m[1:-1, :-2]))
        dy *= np.minimum(mask, np.minimum(m[2:, 1:-1], m[:-2, 1:-1]))
    if flip_y:
        dy = -dy
    # Add slopes in tangent space. Reconstruct the positive hemisphere.
    x, y = normal[..., 0] * 2 - 1, normal[..., 1] * 2 - 1
    z = np.sqrt(np.maximum(0, 1 - x*x - y*y))
    x, y = x - dx*z, y - dy*z
    length = np.maximum(1e-6, np.sqrt(x*x + y*y + z*z))
    zero = np.zeros_like(height)
    n = np.stack((.5 + .5*x/length, .5 + .5*y/length, zero), axis=-1)
    if mask is None:
        shift = height.mean() - height
    else:
        # Preserve even quantized normals outside the painted area.
        n[..., :2] = np.where((mask == 0)[..., None], normal[..., :2], n[..., :2])
        total = mask.sum(dtype=np.float64)
        mean = float((height * mask).sum(dtype=np.float64) / total) if total else 0
        shift = (mean - height) * mask
    r = np.clip(roughness + variation * shift, 0, 1)
    return n, np.stack((r, zero, zero), axis=-1)


def field(path, size, mode, resample=Image.Resampling.BICUBIC):
    with Image.open(path) as src:
        if src.width * size[1] != src.height * size[0]:
            raise ValueError(f'{path} has a different aspect ratio from the height field')
        return np.asarray(src.convert(mode).resize(size, resample),
                          dtype=np.float32) / 255


def microdetail(height, radius):
    """Remove broad shading from a separate surface sample before atlas use."""
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError('detail radius must be positive and finite')
    image = Image.fromarray(np.rint(height * 255).astype(np.uint8))
    low = np.asarray(image.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255
    band = height - low
    # Limit gain on nearly uniform samples to avoid amplifying quantization.
    return np.clip(.5 + (band - band.mean()) * (.1 / max(.035, float(band.std()))), 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('height', type=Path, help='8-bit height or albedo used as a luminance proxy')
    parser.add_argument('out', type=Path, help='new scratch directory')
    parser.add_argument('--path-albedo', type=Path, help='pack a path height field into this diffuse map alpha')
    parser.add_argument('--normal', type=Path, help='existing RG tangent normal')
    parser.add_argument('--roughness', type=Path, help='existing red-channel roughness')
    parser.add_argument('--mask', type=Path, help='grayscale coverage, black preserves the original surface')
    parser.add_argument('--strength', type=float, default=1.0, help='relief height in texels')
    parser.add_argument('--variation', type=float, default=0.0, help='roughness change from white to black')
    parser.add_argument('--wrap', action='store_true', help='take gradients across tile edges')
    parser.add_argument('--flip-y', action='store_true', help='reverse the added vertical slope')
    parser.add_argument('--detail-radius', type=float, help='remove shading broader than this blur radius')
    args = parser.parse_args()
    with Image.open(args.height) as src:
        size = src.size
        height = np.asarray(src.convert('L'), dtype=np.float32) / 255
    if args.path_albedo and (args.detail_radius is not None or args.mask):
        parser.error('pass the finished path height field without detail filtering or masking')
    if args.detail_radius is not None:
        height = microdetail(height, args.detail_radius)
    normal = (field(args.normal, size, 'RGB') if args.normal else
              np.full((*height.shape, 2), .5, dtype=np.float32))
    rough = (field(args.roughness, size, 'RGB')[..., 0] if args.roughness else
             np.full_like(height, .65))
    mask = field(args.mask, size, 'L', Image.Resampling.BILINEAR) if args.mask else None
    maps = bake(height, normal, rough, args.strength, args.variation, args.wrap, args.flip_y, mask)
    path_rgba = None
    if args.path_albedo:
        rgb = field(args.path_albedo, size, 'RGB')
        path_rgba = np.dstack((rgb, height))
    args.out.mkdir(parents=True, exist_ok=False)
    if path_rgba is not None:
        Image.fromarray(np.rint(path_rgba * 255).astype(np.uint8)).save(args.out / 'albedo.png')
    for name, data in zip(('normal.png', 'roughness.png'), maps):
        Image.fromarray(np.rint(data * 255).astype(np.uint8)).save(args.out / name)


if __name__ == '__main__':
    main()
