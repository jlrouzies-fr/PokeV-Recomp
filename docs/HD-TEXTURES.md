# HD textures: how the pack is made, and what the release ships for it

**Files > HD Textures** on the start screen makes an HD texture pack from the player's own game files. The helper
`zahd` (`tools/za/hd_pack.py`, frozen by `tools/zahd.spec`) reads the game's colour textures out of `romfs.bin`. It
scales each one 2x with Real-ESRGAN on the graphics card, encodes it as BC7 with its mip levels, and writes it to
`textures/hd/<hash>.dds`. The runtime then draws that file in place of the game's texture
(`runtime/nvn/vulkan/textures.c`, `runtime/nvn/hd_read.c`).

Nothing of the game is shipped: the pack is made on the player's machine, from their files.

## What the run checks

- **`textures/hd/pack.txt`** records the texture hash that names the files (`hash tex_hash_full 1`). A change to
  `tex_hash_full` (`runtime/nvn/tex_hash.h`) has to raise `TEX_HASH_PACK_VERSION`. `tools/test_tex_hash.py` fails until
  it does: it compares fixed values with both the runtime's hash and `hd_native`'s. The runtime won't use a pack made
  for another hash and logs why, and the start screen asks the player to make the pack again.
- **Errors from the tools go to `textures/hd.log`.** If Real-ESRGAN or texconv makes nothing for a whole batch (no
  Vulkan GPU it can use, an antivirus blocking it), the run stops at once with exit code 4. It doesn't go on for hours
  making nothing.
- **Free disk space is checked** before the run starts (the files still to write, plus the work files) and again before
  each batch. If there isn't enough, the run stops with exit code 5.
- **Every texture is checked at the end.** Each one must be in `textures/hd` as a `.dds` that the runtime's own parser
  accepts (`hd_dds_layout`, built into `hd_native`) or as a `.png`, unless it is known to be data rather than colour.
  If any are missing, the run exits with code 3 and lists them in `textures/hd.missing`, and Continue tries them again.
  On a resume, any `.dds` that isn't readable is made again.
- **`textures/hd.status`** holds how the last run ended. The start screen only shows the pack as ready after a run
  that ended with 0.
- **Small textures come first** (up to 256 px). They are most of the count but little of the time.

## What it takes

These figures were measured once: Pokémon Violet on an RTX 4060, Ryzen 7 5700X.

- **Time:** about 11.6 h without a break, with the GPU at about 95%.
- **Disk:** about 30 GB for the pack, which has 15,961 `.dds` files. A further 2,279 textures were skipped as data. The
  4,320 textures that are 1024 px or larger come out at 2048 px, and they make up most of the size.

These are observations, not guarantees. Before it starts, the start screen asks for confirmation. It says how much
free space the run needs on that drive, how much the drive has, and that the run turns on HD textures in Settings >
Textures.

## Components shipped in `zahd/` (Windows release)

Every file taken from the official releases is pinned by SHA-256 in `tools/za/hdtools.sha256`, licences included.

- `tools/za/dist.sh` stops if any download or cached copy doesn't match, and checks the copies it puts in `zahd/tools`
  again.
- `build-all.yml` checks the same files inside the release ZIP.
- texconv's hash is the one GitHub lists for the release asset.
- Real-ESRGAN's 2022 release lists no hash, so its zip is pinned as first fetched. Its size matches the release's
  listing: 45,474,481 bytes.

| Component | Version and source | Licence | Licence file shipped |
|---|---|---|---|
| Real-ESRGAN ncnn Vulkan (`realesrgan-ncnn-vulkan.exe`) | `realesrgan-ncnn-vulkan-20220424-windows.zip` from [Real-ESRGAN v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0); the program is [Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) v0.2.0 | MIT | `zahd/tools/realesrgan/LICENSE-realesrgan-ncnn-vulkan.txt` |
| ncnn (inside that program) | [Tencent/ncnn](https://github.com/Tencent/ncnn) 20220420 | BSD 3-Clause | `zahd/tools/realesrgan/LICENSE-ncnn.txt` |
| `realesrgan-x4plus` model (`models/realesrgan-x4plus.bin`, `.param`) | the same zip | BSD 3-Clause (Real-ESRGAN) | `zahd/tools/realesrgan/LICENSE.txt` |
| `vcomp140.dll` (OpenMP runtime the program needs) | the same zip | Microsoft Visual C++ redistributable | (shipped in the official zip as it is) |
| texconv (`texconv.exe`) | [DirectXTex may2026](https://github.com/microsoft/DirectXTex/releases/tag/may2026) | MIT | `zahd/tools/texconv-LICENSE.txt` |
| ooz (`ooz.dll`: reads the game's Oodle-compressed packs) | `third_party/ooz` ([powzix/ooz](https://github.com/powzix/ooz) 05038060) | GPL v3 or later | `zahd/COPYING-GPLv3.txt` |
| `hd_native` (the hash, the `.dds` check, the deswizzle) | `tools/za/hd_native.c` (this repository) | MIT (`LICENSE`) | - |
| zahd's Python and its packages (frozen by PyInstaller) | Pillow, numpy, texture2ddecoder (pinned in `dist.sh`) | MIT-CMU (Pillow), BSD 3-Clause (numpy), MIT (texture2ddecoder); PyInstaller's bootloader: GPL v2 with its exception for frozen programs | - |

Because ooz is inside it, `zahd` is distributed under the GPL v3, like `zaprompts`. Its complete source is this
repository: `tools/za/hd_pack.py`, `tools/za/trinity.py`, `tools/za/hd_native.c`, `tools/zahd.spec` and
`third_party/ooz`. PokeV-Recomp itself doesn't link or load it: the start screen runs it as its own process.

## Not covered

- **Linux and macOS** don't get the pack maker in their releases. The tools are only bundled for Windows. Run from
  source, `hd_pack.py` works there with a Real-ESRGAN build in `tools/hdtools/realesrgan`. Without texconv it writes
  `.png` files instead of BC7, which take 4x the GPU memory.

## Checking material replacements

Set `LARECOMP_TEX_HD_TRACE=1` for one run with HD textures enabled to log
every successful PNG and DDS upload. The default log samples the first 20
of each format. Search stderr for `[tex] HD` and the 16-digit texture ID.
A level can preload models outside the camera, so an upload alone does
not prove a surface is visible. Compare the same camera with
`LARECOMP_TEX_HD=0` and `LARECOMP_TEX_HD=1`. For capture runs,
`LARECOMP_TEX_HD_ASYNC=0` makes the runtime wait for replacements.

## Local material maps

Run from the checkout with NumPy and Pillow installed. Supply a grayscale
height field with white peaks. A color image is accepted as a luminance
proxy for testing, but painted shadows and markings can produce false
relief. Use separate height fields for characters.

    python tools/za/material_maps.py height.png scratch --normal base-normal.png --roughness base-rough.png --strength 2 --variation 0.12 --wrap

The output directory must be new. The tool preserves the base tangent
normal and adds the detail slope. It uses the red channel of the base
roughness and optionally makes recesses rougher. Without input maps it
starts with a flat normal and 0.65 roughness. Use `--wrap` for repeating
tiles only. Check Y orientation with `--flip-y` in the same lighting.

In a separate test pack with a matching pack.txt, name normal.png and
roughness.png after the corresponding original map hashes, each with a
.png extension. Check for an existing DDS with the same hash first, as
DDS takes precedence. Use linear BC7_UNORM if encoding these maps.
Only use this for materials verified to use XY in RG and roughness in R.
The tool changes shading and leaves mesh silhouettes unchanged.

For a patterned atlas, keep the original normals and feed a separate
surface sample to the tool with `--detail-radius 6`. This subtracts broad
illumination before adding fine relief, so garment markings and stone
boundaries keep their existing shapes. The radius is in input pixels.
Use a seamless input for repeated materials and inspect the tile edges.

Use `--mask coverage.png` to limit the added detail to selected parts of
an atlas. Supply a grayscale image with the same aspect ratio. White allows
full strength, gray scales it and black preserves the resampled base maps.
Leave an unpainted margin around seams, eyes and other protected areas.
The tool limits each slope to the least coverage among its three samples.
Broad shading removal runs before masking, so keep the blur radius smaller
than the margin. Inspect lower mip levels for bleeding between islands.

## Matching a material to draws

Set `LARECOMP_MATERIAL_FRAME=940` to trace the fragment texture bindings
on frame 940 only. Use a positive frame number. This is disabled by default.
Run with `LARECOMP_DUMP_GLSL=1` to correlate the local shader files with
the hexadecimal `vs` and `fs` addresses from the same run. The addresses
may change between runs. Keep shader dumps local.

Each `[material]` record identifies a nonzero texture hash, the fragment
texture index, whether a replacement was loaded, render target count
and Vulkan primitive topology. The `shader` field is the fragment shader
hash. These are bindings at draw submission, including draws that can
be occluded or discarded later. The trace cannot count visible pixels.
## 2D array packs on Vulkan

When a material uses a 2D texture array, replace the whole array with
one DX10 DDS file named after the original array hash. The file must have
the same number of layers in the same order. Encode all layers with
matching dimensions, mip counts and DXGI format. Keep the original color
space and all packed channels. A complete mip chain helps prevent shimmer.
For example, to combine three already encoded slices in index order, run

    python tools/za/dds_array.py combined.dds 00.dds 01.dds 02.dds

The output path must be new and on a filesystem that supports hard links.
The runtime accepts BC1, BC3 and BC7 arrays of up to 2048 layers and
256 MiB of payload, subject to available GPU memory. Larger packs can
stall loading since array DDS files currently upload synchronously.
Missing files, rejected layouts and mismatched layer counts leave the
original texture in use. Cube maps, multisampled images, PNG arrays and
single-layer patches inside an array are unsupported. The regular PNG
dump is for single images. Look for `[tex] HD array` in the log to see
the replacement dimensions and number of layers.

## Experimental grass geometry

Set `LARECOMP_GRASS_SHELLS=1` before launch to try raised grass near the
camera on supported Vulkan devices. It defaults to off. This works with
the original terrain or a replacement array. Look for `[grass] shells
enabled` in the log to confirm that the renderer compiled the extra
geometry stage for a known terrain shader.

The geometry stage draws successive copies of nearby terrain triangles
up to 18 mm above the original ground on a recognized terrain array pair.
Close shots fade to the original surface below 4 units of camera depth.
Thin paving laid over grass can still intersect raised blades.
A world-space pattern cuts each layer into
tapered tufts, fading out between 7 and 16 game units. This adds depth
to the main view only. Collision and shadow maps stay unchanged. The
mask uses the green component of the surface color, so texture packs
can change the coverage. Fine details can shimmer in motion and extra
overdraw can be expensive at high resolution. Unset the variable to
return to the original terrain pass.

Run `python tools/test_grass.py` to check the shader selection guards.
Install glslc and spirv-val to also compile and validate the generated
stages against synthetic inputs.

## Short fur and down

Set `LARECOMP_FUR_SHELLS=1` to try the experimental coat on Sprigatito
and Quaxly, warm edge shading on Fuecoco's outer skin and a small
catchlight on the matching animated iris materials. The eye pass uses
the existing normal sample, so it follows eye animation. It approximates
a highlight and does not trace reflections. The reptile has no shells.
The option defaults to off and works independently of the
grass setting. The Vulkan renderer checks the body shader and the
original albedo hash for each draw. Other creatures using the same
shader keep their original silhouettes.

The geometry follows skinned normals and fades out between 5 and 10
game units. Head and body lengths differ. The pattern bends in UV
space, with a green or neutral color mask to avoid the nose and beak.
These are heuristic masks. Alternate colors may lose coverage. Layers can
show aliasing, especially at seams. They use the existing material
lighting and do not extend the shadow caster. Run
`python tools/test_grass.py` to check both shell effects.

With shells enabled, `LARECOMP_COAT_FINISH=1` adds directional fiber
shading to Sprigatito's coat and Quaxly's down. Quaxly's blue and
yellow regions get separate smooth highlights. This is a stylized
albedo adjustment using the animated UVs, surface orientation and view
angle. It fades between 2.5 and 5 game units. The option defaults off.
It keeps the existing geometry, shell count and eye shader unchanged.

### Blending a raised path into terrain

Use the surrounding terrain layer as a common base when a separate path
mesh has a visible outline. Inspect the material bindings first. The
following command requires NumPy, Pillow and SciPy. Its path input uses
alpha as linear height. The normal maps store tangent X and Y in RG.

    python tools/za/ground_blend.py path-rgba.png path-normal.png terrain.png terrain-normal.png output --threshold 0.20 --feather 27 --floor 0.08

The threshold selects raised islands. The feather extends outward in
texels and blends their surrounding detail into the base. Floor is the
original height bias to remove. The resulting alpha reaches zero away
from the islands. Inspect coverage.png before installing the paired
path and ground maps. Use --offset R G B only after comparing both
sides of a boundary under the same lighting. Each value is in 8-bit units.

This matches material appearance across meshes. It cannot synchronize
different UV projections or conceal gaps in geometry. For repeating
textures keep raised islands away from tile edges. Do not repurpose
opacity or packed material channels as height.
