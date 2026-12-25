# Experimental Vulkan neural rendering

On Windows, put your own signed NVIDIA nvngx_dlss.dll and nvngx_dlssnr.dll
beside the executable. Select DLAA for temporal AA, close the game and
start it from PowerShell with the following option.

    $env:LARECOMP_DLSSNR = '1'
    .\PokeV-Recomp.exe --play --game-slot scarlet

Start with 1920x1080 and SDR. The driver must report feature 18 as
available. Check the log for [nr] created and [nr] evaluated. A positive
capability check alone does not establish that the model ran. Missing
support or a failed evaluation leaves the regular rendering path in use.
Remove the variable to disable this experiment.

The renderer passes the resolved game picture to NGX before the HUD,
alongside reversed depth and pixel-space motion. The neural output uses a
separate half-float image. Only the main SDR picture is processed. When
enabled, DLAA resolves after the game tone map to feed that picture.
The model may alter faces, small objects, colors and texture details.
The interface is experimental and may change with driver releases.

The signed-model Vulkan parameter names and feature number were checked
against [Longshot](https://git.magicbean.dev/MagicBeanDev/Longshot/src/commit/453aa7c55bd17efccd286dd22af07115eb43b302/gpu/vk/vk_dlss.cpp).
No model or other NVIDIA binaries are included.

For an outdoor test with a saved frame, use the following command.

    python tools/test_dlssnr.py path/to/test.log --strict

Add --path-height if testing a compatible stepping-stone texture pack.

## Optional pastel palette

Set LARECOMP_PASTEL to an integer from 0 to 100 before launch. The
default is 0. Start at 60 for a lighter touch or 90 for a stronger grade.
The pass needs the Vulkan DLAA picture resolve with raw sRGB input and
the pre-interface copy enabled. It works with or without neural rendering.
It moves DLAA to the tone-mapped picture if necessary. If the renderer
cannot identify a compatible pre-interface picture it skips the grade.

The shader selectively softens green and cyan, preserves more red in
characters, and adds a violet tint with distance. Black fades stay black.
The filter runs after neural rendering and before the interface. It does
not replace textures or change the Windows display profile. Look for
[pastel] pre-HUD grade in the log. To validate a recorded test run:

    python tools/test_pastel.py --log path/to/test.log

### Foliage and distant scenery

With the pastel palette active, set LARECOMP_WASH from 0 to 100. Zero
(the default) keeps the palette alone. Try 90 for broad foliage strokes
and softer distant silhouettes. The overall pastel strength also applies
to this effect.

The pass uses the scene stencil to skip marked characters and identify
foliage. It also picks up unmarked greens beyond the foreground. Depth
and color differences reduce the contribution of neighboring pixels.
The filter favors groups of similar tones in four overlapping regions.
A light violet haze gradually softens distant surfaces. This is a
screen-space effect, so fine leaves may still shimmer in motion and
unmarked green objects can be affected.

    python tools/test_pastel.py --log path/to/test.log --wash 90

### Screen-space skin diffusion

Set `LARECOMP_SSS` from 0 (off, the default) to 100. Try 90 for the
Scarlet trainer, NPCs and red Pokémon skin. This Vulkan pass is independent
of the pastel palette, fur shells, SSGI and neural rendering.

The pass uses the lighting buffer before transparency and tone mapping.
It samples two rings around each eligible pixel, giving red light a wider
spread than green or blue. Depth, stencil and albedo differences limit
bleeding. The signed correction preserves the original alpha. The pass uses
one additional RGBA16F image (about 16 MiB at 1080p or 63 MiB at 4K).

With diffusion enabled, `LARECOMP_SSS_DEBUG=1` shows human skin in green
(stencil 0x15) and selected creature skin in red (0x16 with a red pigment
test). Later draws such as sky, transparent objects and HUD can remain visible.
The red test can also include other red Pokémon surfaces. This approximation
cannot model light passing through off-screen geometry or the thickness of
backlit ears. Distant subjects receive little or no diffusion.

    python tools/test_sss.py
    python tools/test_sss.py --log path/to/test.log --strength 90
    python tools/test_sss.py --log path/to/mask.log --strength 90 --debug

### Thickness-based skin transmission

With skin diffusion enabled, set `LARECOMP_TRANSMISSION` between 0 (the
default) and 100. The shader estimates thickness from opposing depth
samples along six screen-space axes. When available, smooth G-buffer normals supply local curvature
to pick up small rounded features. Red light travels farther than green
and blue. This uses nearby surface lighting as a proxy for incident light.
It cannot measure hidden geometry or trace a ray through the back of an
ear. Overlap, depth discontinuities and very small subjects can affect
the estimate. The extra sampling cost scales with visible skin coverage.

For a matched comparison, set `LARECOMP_SSS_COMPARE` to a comma-separated
list of frame numbers, such as `1580,2290`. Keep transmission positive
and the debug mask off. The renderer evaluates the same HDR inputs twice,
first with diffusion alone, then with transmission added. The two
`build/skin_NNNNN_before.png` and `build/skin_NNNNN_after.png` views
use one fixed display curve. Sky, transparency, temporal filtering, final
grading and HUD come later. Set `LARECOMP_SHOT_AT` to the same list to
also save the regular gameplay image. Comparison mode uses two extra
RGBA8 buffers and synchronous readbacks on the selected frames.

    python tools/test_sss.py --log path/to/test.log --strength 90 --transmission 100 --pair 2290
