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
