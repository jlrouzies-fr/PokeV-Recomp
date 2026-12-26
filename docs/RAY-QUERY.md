# Vulkan ray query diagnostic

Set `LARECOMP_RAY_QUERY=1` before launch to run a small compute test on
the selected Vulkan device. It is off by default. This diagnostic does
not change the game lighting.

The renderer checks support for acceleration structures, deferred host
operations, ray queries and buffer device addresses. It builds a triangle
and a translated instance, then dispatches two rays. The first must hit
at a distance of two units and the second must miss. The test releases
its allocations before gameplay. Look for this line in stderr.

```text
[ray] probe hit=2.0000 miss=-1.0000 PASS
```

If the driver lacks the required features, the renderer logs that ray
queries are unavailable and continues using its normal rendering path.
The diagnostic waits for the queue once during startup. The measured
result says nothing about the cost of tracing a full scene.

Run `python tools/test_ray_probe.py` with glslc and spirv-val on PATH
to compile and validate the compute shader for Vulkan 1.2 and 1.3.
Pass `--log path/to/stderr.log` to check a captured run. To also check
Vulkan API usage, install the Khronos validation layer and set
`LARECOMP_VK_VALIDATION_STOP=1` before launch.

## One-frame triangle capture

With the probe enabled, set `LARECOMP_RAY_CAPTURE_FRAME=N` to collect
world-space triangles from recognized opaque environment passes at
frame N. This requires geometry shaders and vertex pipeline atomics.
A diagnostic geometry stage passes the original vertices through and
appends triangles to a bounded storage buffer. The buffer holds at most
524288 triangles and stays allocated for the session.

The log reports the number retained, the total attempted and world
bounds after GPU completion. No mesh is written to disk. Coverage is
partial and can include repeated draws. The terrain passes supply world
positions directly. Other passes reconstruct positions from clip
coordinates, so check precision before using them for contact shadows.

Run `python tools/test_ray_capture.py` to exercise the selection rules
and compile and validate the generated stages with synthetic inputs.

## Experimental ray-traced ambient occlusion

Enable ambient occlusion in the game settings and set these three
variables before launch for automatic updates as the camera moves.

```powershell
$env:LARECOMP_RAY_QUERY = '1'
$env:LARECOMP_RAY_REFRESH = '1'
$env:LARECOMP_RAY_AO = '1'
```

The renderer submits a new acceleration structure build with the game
commands. The previous structure remains available until the new build
completes. The log shows `[ray] scene ready from frame` and then
`[ray] world AO active` when the lighting pass uses a structure.
Surfaces in the current depth
buffer receive occlusion from four cosine-weighted rays per pixel.
The shader uses the darker of the existing GTAO result and the attenuated
ray visibility. It fades the ray contribution out between 23 and 36
game units. The existing depth-aware filter smooths both contributions.

Automatic updates sample a new set of visible draws after a camera
translation of four game units or a horizontal turn of roughly 35 degrees.
The minimum interval is 24 frames. A stationary camera refreshes after
240 frames to pick up streamed objects. The pass falls back to GTAO when
the camera is more than 24 units from the last successful capture.

Selected buildings, doors, curbs, paving, pots, tree trunks, roots and
nearby terrain cast ray occlusion. Experimental grass shells take over
the terrain geometry stage and disable terrain capture while enabled. With sun tracing off, leaf cards are excluded from mixed foliage passes. Characters can
receive it. Each snapshot contains a subset of the world, so lighting
can change abruptly on a refresh. For a fixed snapshot, omit
`LARECOMP_RAY_REFRESH` and set `LARECOMP_RAY_CAPTURE_FRAME` instead.
Leave the variables unset for regular
play. Set `LARECOMP_GTAO_DEBUG=4` to inspect filtered ray visibility once
the structure is ready. Run `python tools/test_ray_ao.py` to validate the
raster and ray shader variants without running the game.

To check a camera-turn test, run `python tools/test_ray_ao.py --log
path/to/stderr.log` on the log from a complete strict validation run
with automatic refresh. The check requires multiple published scenes,
active AO and no truncated captures. Add `--ground` to check for terrain
and both relief materials in a run near the starting house with stone
relief enabled.

### Experimental hybrid sun shadows

On a Vulkan ray-query device set `LARECOMP_RAY_QUERY=1` and
`LARECOMP_RAY_SUN=1`. The latter requests automatic scene refresh
even when ray AO is off. Leave `LARECOMP_GTAO_GNORMAL` at its default.
The matched Scarlet outdoor lighting variant supplies its own sun direction,
inverse camera transform, normals and native visibility. Other variants
and unsupported devices keep the native pass.

The renderer traces twelve visibility rays per half-resolution sample
over a disk. `LARECOMP_SUN_RADIUS` controls its angular slope (0.016 by
default, range 0.001 to 0.06). `LARECOMP_SUN_STRENGTH` ranges from 0 to 1.
The lower of native and traced visibility feeds the game's own depth-aware
sun shadow upsampling. This can add missed shadows but cannot remove a
native shadow or fix a shadow that is already too dark. The effect fades
between 43 and 70 game units. This pass does not trace indirect bounces.

The scene still comes from submitted draws. Nearby leaf cards on selected
materials are approximated by a triangular grid filtered by the albedo
alpha at each cell centroid. Only ray geometry changes. Wind animation
can lag until the next snapshot. Characters, unrecognized materials and
off-camera objects that the game culled rely on the native fallback.
Rapid turns can temporarily expose missing casters.

For testing, `LARECOMP_SUN_FROM=630` starts the effect at frame 630.
`LARECOMP_SUN_DUMP=633` writes `build/sun.png` on frame 633. Red is
combined visibility, green is native visibility and blue is ray visibility.
The diagnostic readback stalls rendering. Test with
`python tools/test_ray_sun.py --log path/to/test.log` after a strict
validation run with a dump, or omit the log for an offline shader check.

## Experimental stone relief

Set `LARECOMP_STONE_RELIEF=1` alongside the ray capture options above.
On supported paving and exterior stone materials the geometry stage emits
25 subtriangles per nearby triangle, sampling the diffuse texture at mip 2
with the material UV transform. Light areas rise up to 16 mm on paving
and 12 mm on walls. Displacement fades between 6 and 12 units of camera
depth. The log reports the first matching draw per material slot.

Brightness approximates height, so painted details may appear raised.
The original face covers gaps and remains the ray acceleration geometry.
The original normal maps still drive shading. This option is off by default.
Run python tools/test_ray_capture.py to validate the shader variants.

### Blended stepping stones

A compatible HD pack can provide a linear height field in the otherwise
unused alpha channel of the path albedo (8592a4810605abf8). Black is ground
level and white raises the stone by 35 mm. Supply a matching tangent-space
normal map (5ff244a5f437da1d) for edge shading. Only set
LARECOMP_PATH_HEIGHT=1 with such a pack and the stone relief options above.
An opaque alpha channel will raise the entire path. Example bake with a
grayscale height map and a base normal that contains only the fine detail:

    python tools/za/material_maps.py height.png out --path-albedo path.png --normal detail.png --strength 6.5 --wrap

Use albedo.png and normal.png under the original hashes in the HD pack.

Each nearby path triangle is subdivided into 225 triangles. The geometry
shader applies the material UV transform and fades height according to
the sand blend. Collision, shadow casters and ray geometry remain at
their original positions. Subdivision can be expensive on large paths.

## Live world lighting for Scarlet

This experimental path is off by default. Launch the Vulkan renderer with
`LARECOMP_RAY_QUERY=1` and `LARECOMP_RAY_WORLD=1`. The ray-query probe must
pass and geometry shaders must be available. Keep geometry shell and
stone relief options off. The live capture stage uses that geometry slot.
The game, texture packs and saves are external.

On the tested outdoor renderer the mesh capture runs after skinning and
wind deformation. It covers the five-output material draws with compatible
camera buffers and up to eight vec4 varyings. It also collects the two
sun cascade submissions to include casters outside the camera frustum.
Those draws emit no raster primitives in world mode. The half-size guest
cascade resolve is bypassed. The lighting pass reads a new t7 visibility
image, with no minimum or distance blend against the original. The
local light volume draws use finite rays to their interpolated centers.
The matched 16-texture lighting variant reads depth at t7. Its replacement
uses the spare t8 lookup and takes the inline shader's no-cascade branch.
The first present initializes the geometry buffer before any live build.
The sun and local lights use the same scene and transmission tests.

The build runs on the graphics queue before the first supported light.
The GPU clears unused primitives to NaN and builds a single BLAS and
identity TLAS each frame. It reserves 2,434,464 triangle slots for the
current frame and 65,536 for water. Water is submitted after lighting, so
the next frame uses the preceding water surface. Camera and cascade meshes
can overlap. The mask pass and bounce integrator tag shadow-only
proxies (opacity byte 253) and reject a proxy intersection if the
projected hit lies in front of the nearest of four camera depth samples.
This prevents a coarse invisible facade from sealing a visible door.
Hits beyond the camera frustum keep their original masks. This test
does not create occlusion, and it does not apply to ordinary geometry. The counter reports submissions, not distinct meshes.
Grass and actors are subsets of the totals. A sampled count over capacity
logs `OVERFLOW` and excess writes are dropped.

A GPU table keeps previously submitted static scenery (landscape and
stencil class 1) within 72 m of the camera. Offscreen surfaces do not expire on
a timer when the camera remains in this neighborhood. It stores actual triangle positions, cutout coverage and color.
The key combines vertex buffer, material, instance, primitive and a 4 m
world cell. Geometry shaders claim a slot and publish the current source
index. After a barrier a compute dispatch refreshes each occupied slot
or emits its absent offscreen triangle into a separate three-million-primitive
region before the BLAS build. The current frame always takes priority.
Actor and cascade draws do not populate history. For a cached static
triangle that returns to the frustum without a live draw, the resolver
checks the current depth at its vertices and centroid. If all four
neighborhoods are fully in front of the triangle, it can still cast a
shadow behind that foreground surface. This also covers static geometry
culled by occlusion within the frustum. The counter `occluded casters`
is a subset of the retained triangle count. With no depth view, or
`LARECOMP_WORLD_OCCLUDED=0`, this extra retention is disabled.
Other in-view stale triangles are excluded immediately and retired
after 16 missed builds.
This avoids overlaying an older LOD or wind pose on a live surface.
After the primary pass, a compute shader projects the center of each fresh
cached triangle. When the measured depth matches it stores linear diffuse
color for later offscreen bounce hits. The albedo counters give the number
of refreshed samples and the number reused by retained triangles. A renderer reset or skipped build clears stale entries.
Frames without cascade draws can still reuse the cached scenery. The table is finite.
Index misses and retained counts are logged alongside capture statistics.
A CPU projection relative to the camera checks all three clip axes.
A triangle inside the screen rectangle but outside clip depth can still
cast a shadow, so the offscreen cache keeps it.
Wind and LOD changes can leave old silhouettes. The cache cannot supply
geometry never submitted. A warm-up turn helps populate it.

The outdoor cascade pass also read an animated cloud field. World mode
uses that independent texture and its world-space transform for sun and
secondary light transmission. The guest cascade depth and resolved
shadow image are not inputs to those rays.

The half-size GI pass samples cosine-weighted paths, testing visibility
to the sun at secondary hits. It uses depth-verified G-buffer colors,
then per-triangle material samples when available and a neutral fallback.
A diffuse path that escapes after a surface hit samples an approximate sky
gradient, scaled by sun power. The last bounce also checks sky visibility.
The renderer keeps the original material BRDF and specular probe. By
default it also keeps the diffuse environment probe. On the two verified
outdoor variants, the optional traced sky replaces a fraction of that
diffuse lookup with cosine-weighted rays that escape into the upper
hemisphere. It uses a daylight-dependent gradient, not the rendered clouds
or an HDR sky capture. It also lights secondary hits. At full replacement
the first-hit occlusion multiplier fades out to avoid darkening already
occluded surfaces twice. Changing the mix discards temporal history.
The sky contribution shares the diffuse GI gain. A camera-relative matrix
computed on the CPU projects bounce hits for material lookup.
The spatial filter and full-resolution reconstruction share the temporal
pass's surface metadata, including octahedral normals, depth and diffuse
brightness. Reconstruction uses the actual sample position (full-size
texel 2q + 1) and attenuates mismatches at geometry and material edges.
Samples without a matching neighbor fade to neutral occlusion and zero
extra light. A two-scale spatial filter precedes temporal reprojection.
Each frame rotates the path sequence. A double-precision solve maps this
frame's clip coordinates directly into the previous clip space, avoiding
a per-pixel matrix inverse and a round trip through large world coordinates.
Reprojection rejects inconsistent depth, normals and diffuse brightness.
It clamps retained light to the current neighborhood. Camera jumps over
eight metres, invalid transforms, resolution changes or skipped frames
start with fresh samples.
World lighting replaces the optional GTAO and SSGI passes on supported
frames. Other rendering paths may still use the base renderer.

| Variable | Default | Effect |
| --- | --- | --- |
| `LARECOMP_WORLD_HISTORY` | 1 | Cache static offscreen geometry on the GPU |
| `LARECOMP_WORLD_WEATHER` | 1 | Attenuate sunlight under moving clouds |
| `LARECOMP_WORLD_TEMPORAL` | 1 | Reproject diffuse lighting and proximity occlusion |
| `LARECOMP_WORLD_RAYS` | 8 | Sun samples per visibility pixel, 1–32 |
| `LARECOMP_WORLD_COLOR_CACHE` | 1 | Save verified diffuse albedo for offscreen hits |
| `LARECOMP_SUN_RADIUS` | 0.005 | Sun disk radius as a slope |
| `LARECOMP_WORLD_PATHS` | 6 | Diffuse paths per GI pixel, 1–24 |
| `LARECOMP_WORLD_BOUNCES` | 2 | Secondary surfaces per path, 1–6 |
| `LARECOMP_WORLD_GI` | 0.7 | Indirect diffuse contribution |
| `LARECOMP_WORLD_OCCLUSION` | 0.74 | Proximity occlusion strength |
| `LARECOMP_WORLD_RELIGHT` | 0 | Replace lit opaque RGB with isolated ray-query sun and diffuse transport |
| `LARECOMP_WORLD_RELIGHT_FROM` | 0 | First frame using isolated lighting |
| `LARECOMP_WORLD_RAYLEIGH` | 0 | Vertical optical depth at 550 nm in isolated mode (0–1) |
| `LARECOMP_WORLD_AIR_ORDERS` | 5 | Atmospheric scatter orders (1–12), independent of the surface bounce limit |
| `LARECOMP_WORLD_LOCAL` | 0 | Opt into authored point volumes, including unanchored fill lights |
| `LARECOMP_WORLD_MESH_LIGHTS` | 1 in isolated mode | Direct sampling of observed emissive surfaces |
| `LARECOMP_WORLD_EXTERIOR` | 1 | Recognize the tested house backdrop and sample its windows in isolated mode |
| `LARECOMP_WORLD_ROOM_EV` | automatic | Override indoor metering with a fixed exposure gain in stops, 0–14 |
| `LARECOMP_WORLD_TRANSMISSION` | 0 | Strength of the outdoor backlighting approximation for skin and red creature body material, 0 to 1 |
| `LARECOMP_WORLD_VARIANCE` | 0 | Adapt isolated temporal history and spatial filtering to luminance variance, requires temporal accumulation |
| `LARECOMP_WORLD_FULL_SUN` | 0 | Match directional shadow rays to the full depth buffer in isolated mode without increasing diffuse or glossy ray counts |
| `LARECOMP_WORLD_FULL` | 0 | In isolated mode trace at the full depth-buffer size. This quadruples the number of ray origins and increases memory usage |
| `LARECOMP_WORLD_GGX` | 1 | In isolated mode, evaluate the direct sun with material roughness, metalness and Smith GGX when the verified G-buffer is present |
| `LARECOMP_WORLD_SECONDARY_GGX` | 0 | Enable GGX at later hits when glossy paths are enabled and material data is available |
| `LARECOMP_WORLD_GLOSSY` | 1 | Additional glossy paths per ray pixel (0–4) on matched GGX materials. Zero disables glossy paths and local highlights |
| `LARECOMP_WORLD_DARK_TEST` | 0 | Zero directional, local, emission and atmosphere power in isolated mode for light leak checks |
| `LARECOMP_WORLD_SKY` | 0 | Fraction of diffuse probe replaced by traced sky, 0 to 1 |
| `LARECOMP_WORLD_SKY_FROM` | 0 | First frame for the sky replacement, for controlled comparisons |
| `LARECOMP_WORLD_BALANCE` | 0 | With a sun dump, write the lighting contributions to `build/balance.png` |
| `LARECOMP_WORLD_DEBUG` | 0 | 1 shows indirect light, 2 shows visibility from occlusion |

For outdoor validation enable Vulkan validation, set `LARECOMP_SUN_FROM`
to a frame after loading and `LARECOMP_SUN_DUMP` to a later frame.
For a matched comparison set `LARECOMP_WORLD_PAIR` to the same positive
frame as the dump, with isolated lighting on and debug views off. On that
frame only, native cascades, point volumes and the deferred probe run
normally for the reference. The renderer saves the opaque scene before
and after replacing the lit RGB, both using the same display curve.
See `build/pair_native.png` and `build/pair_traced.png`. Both omit the
later sky, forward draws, post-processing and HUD. These captures cannot
measure frame cost since they execute both lighting paths and read back
the results.

In isolated mode, geometry pixels get visible direct sunlight and diffuse
bounces. The two verified outdoor variants use color alpha for roughness,
material green for metalness and normal alpha for dielectric reflectivity.
Direct specular uses the traced sun visibility and a GGX microfacet BRDF.
Other layouts fall back to Lambertian diffuse. The old RGB has zero
blend weight. With zero air density, misses return black. For nonzero optical depth,
the renderer treats the directional source as incident solar irradiance
above a plane-parallel atmosphere. Beer–Lambert attenuation reduces
direct light. The CPU tabulates first-order scattering analytically.
Each subsequent order propagates radiance in 24 directions through 32
optical layers, integrating the three azimuthal harmonics of the Rayleigh
phase function. The cache key includes solar elevation, power, optical
depth and order count. Upper-hemisphere rays that escape the BVH evaluate
these harmonics from a 257×3 table. The atmosphere assumes a black lower
boundary and ignores ground curvature, aerosols and polarization. Ground
reflections within the scene still use the material path integrator. The visible sky background
is separate. Setting the light power to zero also extinguishes the air.
Native probes, weather mask, additive
GI gain, post-process skin diffusion and AO are excluded. With `LARECOMP_WORLD_SKIP_NATIVE=1` (default), the two recognized
14/16-input deferred shaders keep their stencil tests and background
path, but return black before native lighting on matched depth pixels.
The traced composite supplies the lighting there. Matched point volumes
still supply their light data but discard their fragments after activation
is known from the previous frame. The first frame can still execute them.
Forward draws, the visible sky and shading painted into albedo remain.
Water has a separate experimental override below.
Set the switch to zero to run the original lighting before discarding it.

### Night lighting

Night grading is opt-in. The directional beam retains a high elevation
at night. Use its incoming spectrum before atmospheric attenuation as
a proxy. The smooth weight uses (blue minus red) divided by luminance,
from 0.35 to 1.0. It can also respond to strongly blue weather. No time
or map is hard-coded. The diagnostic log prints the weight.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LARECOMP_WORLD_NIGHT_EV` | 0 | Attenuate the cold beam by up to eight stops, before calculating the atmosphere, reflections and GI. |
| `LARECOMP_WORLD_NIGHT_CHROMA` | 1 | Retain this fraction of the incoming beam chroma at fixed luminance. |
| `LARECOMP_WORLD_NIGHT_GRADE` | 0 | Fade the SDR pastel grade toward a less saturated shadow treatment and suppress pastel fog. Requires the pre-HUD pastel pass. |
| `LARECOMP_WORLD_EMISSION_EV` | 0 | Material emission adjustment in stops, also active in daylight. Applies once before direct display and sampling. |
| `LARECOMP_WORLD_NIGHT_KEY` | 0 | Optional log-average luminance target at the end of the traced outdoor water pass. Zero disables it. |

The outdoor meter samples a 32×18 grid of the HDR buffer, excluding
sky and zero radiance. Exposure increases by at most three stops.
It adapts more slowly to darkness than to brightness. The gain applies
to the camera image after transport, never to the light sources.
The water, sky and opaque diagnostic captures precede this step.
It shares the water pass's coverage limits.

### Traced water

In isolated mode, `LARECOMP_WORLD_WATER=1` disables the screen and
planar reflection paths. After the water draws it replaces newly written
near-horizontal depth with dielectric reflection and refraction using
the same scene and atmosphere as the opaque pass. Water intersections
are ignored in these rays. Ripple normals come from a band of gravity
waves filtered by the projected pixel footprint. Set
`LARECOMP_WORLD_WAVES=0` for a flat interface.

This is a single interface with a homogeneous medium, estimated RGB
absorption and scattering coefficients in inverse metres, one visibility
sample for single scattering, and direct sunlight on the bottom. Mirror
hits use cached diffuse and emission, direct sun and shadowed point
lights. With a nonzero local radius, reflection rays also see the
projected disk of in-range lamps before the first blocker. No local
light scattering underwater, multiple internal reflections, foam or
displacement yet. The depth
test can miss shore pixels or accept other horizontal depth writes.
Without a matching outdoor world pass the original surface stays.
`LARECOMP_WORLD_WATER_PAIR=1` at the sun dump frame exports
`water_before.png` and `water_after.png`. Both share the traced opaque
scene. Run `tools/test_ray_world.py --log PATH --water visible` or
`--water absent` for a control facing inland. With `--dark` the test
also requires black at every changed pixel.

With the traced water pass active, `LARECOMP_WORLD_DOME=1` draws a
clear sky at zero depth using the same atmosphere as GI and water.
The disc radiance is directional irradiance divided by the projected
solid angle. This replaces native clouds and stars wherever the pass
runs. It depends on a recognized outdoor water submission even if the
water itself is outside the viewport. It can cover effects with no
depth writes. `dome_after.png` is saved as a third diagnostic view with
the water pair. The capture test checks for overlap with changed water.

### Emission and local lights

`LARECOMP_WORLD_EMISSION=1` (default) carries the masked auxiliary
material emission on recognized outdoor stencil-1 pixels into primary
radiance and depth-validated on-screen secondary hits. It excludes the
room's baked target and character materials. With `LARECOMP_WORLD_EMISSION_CACHE=1` (default), the static
geometry cache remembers emission at depth-validated triangle centers.
It packs RGB and a shared exponent into 24 bits alongside the age
counter. Only fully opaque triangles within two meters of their
centroid can carry the cached sample. A reserved opacity byte (254)
lets traversal distinguish the sample from a cutout mask. The current
G-buffer takes priority for visible hits. This is a per-triangle
approximation and offscreen changes are unknown until reobservation.
Disable it for comparisons or rapidly animated sources. The dark test suppresses this source as well.

With `LARECOMP_WORLD_MESH_LIGHTS=1`, a GPU scan builds a cumulative
distribution over up to 4,096 cached emissive triangles. Weights are
area times linear luminance. At each eligible path vertex, a sample
on a triangle is tested against the BVH. Light and BRDF sampling
use the power heuristic in solid angle. The terminal environment
segment does not add another surface sample. Triangles outside the
proposal set are still reachable by ordinary paths. Coverage can
change as the cache is populated, including a one-frame delay for
newly observed surfaces. Small or masked details can be missed.
This requires history and emission. Disable direct sources separately
with `LARECOMP_WORLD_DIRECTIONAL=0` and `LARECOMP_WORLD_LOCAL=0`
to inspect the indirect contribution of emitting surfaces. The
directional switch also switches off atmospheric scattering.

Isolated mode defaults to observed emissive surfaces and the directional
source. Authored point volumes can illuminate large areas without any
fixture at their origin. To audit them, enable `LARECOMP_WORLD_LOCAL=1`
and `LARECOMP_WORLD_LIGHT_DUMP=1` on a sun dump frame. Read the emitter
coordinates from the log and compare with `build/emitters.png` (material
radiance before lighting). Repeat with `LARECOMP_WORLD_OMIT_LIGHT=x,y,z`
to exclude sources within 10 cm of a world position. Draw order is
unstable across camera moves. The filter only affects the traced pass.

The matched instanced point-light draw supplies up to 1024 positive
emitters per frame. The transport pass evaluates distance attenuation
and a finite visibility ray to each in-range source, including secondary
diffuse hits. By default the source is a point. Set
`LARECOMP_WORLD_LOCAL_RADIUS` to an assumed emitting radius in metres
(0–2) to sample the sphere subtended at each receiver. The source
range and attenuation parameters do not encode a known physical size.
The ray stops at the near surface, with a solid-angle correction to
preserve the irradiance on a facing diffuse plane. Up to four primary
samples and one secondary sample per light are used. For 128 or more sources, a stackless tree skips whole
groups whose bounding boxes exclude the hit. Set
`LARECOMP_WORLD_LIGHT_TREE=0` for exhaustive lookup or 1 to force
the tree above four lights. The `--gpu` suite also checks the CPU
layout against exhaustive sphere membership. A source must be submitted before the deferred pass. This
does not reconstruct arbitrary emissive meshes. A submitted source
may be far outside the loaded scene. The log reports both the number
of source ranges covering the eye and those intersecting a sphere of
radius 72 m around it. Neither indicates visibility at a given surface.
`LARECOMP_WORLD_LIGHT_DUMP=1` logs source positions, ranges, and
radiometric parameters on the sun dump frame.

In isolated mode, `LARECOMP_WORLD_VARIANCE=1` reuses the unused AO
channel for a running estimate of luminance variance. Diffuse and glossy
histories are independent. High relative variance permits longer history
and wider neighborhood clipping. An additional spatial pass only filters
the displayed estimate, leaving the reprojected samples untouched.
Disocclusion rejection still uses depth, normal, and material agreement.
Animation without object motion vectors can leave some lag.

The first glossy segment samples visible GGX normals in stretched
view space. Fresnel and the correlated Smith masking ratio weight its
contribution. The same material responds to finite lights, including
visibility to the source. Further hits are diffuse by default.
With secondary GGX enabled, depth-matched hits use the unlit G-buffer.
For retained triangles with a fully opaque mask, the high byte of
the cached color stores 14 roughness levels and four levels each of
metalness and dielectric specular strength. The published payload
uses marker 254 even when emission is zero. Cutout masks are preserved.
The solver evaluates both lobes for direct sources, chooses one lobe
for continuation, then divides its contribution by the selection
probability. Window and BRDF sampling use that same lobe. The secondary
normal is the geometric triangle normal. Unobserved hits without
material data remain diffuse. The glossy pass
has separate filtering and history so the diffuse color can still be
applied at full resolution. In rooms, window area sampling competes
with the glossy direction using the two solid-angle densities. A sun
dump also saves `build/gloss.png`, a compressed preview of reflected
radiance before exposure. The GPU test checks the actual sampler
against analytical white-furnace integrals at two view angles and
the mirror limit.
For a source-off control, capture a nonzero sun dump frame with relighting
and dark test enabled, then run `tools/test_ray_world.py --log LOG --dark`.
This checks the raw bounce visualization independently of the final HUD.

### Outdoor transmission

The optional transmission pass runs on the full-resolution depth grid.
It considers stencil 0x15 and red regions of 0x16. For backlit pixels
a ray follows the directional source through the body. The first hit
must carry the same material class (opacity tags 252 and 251), within
75 mm. A second ray tests whether that point can see the source.
A straight slab with approximate RGB attenuation lengths estimates
the transmitted diffuse light. This cannot disambiguate touching meshes
of the same material, or model a full scattering random walk. The
previous screen-space diffusion filter remains excluded in isolated mode.

A sun dump records eligibility, accepted exit and visibility in the
red, green and blue channels of `build/transmission.png`. On a paired
frame it also records `build/transmission_off.png` before transmission.
The comparison test verifies that changes stay inside illuminated exits.

### House validation

In the tested home interior the base directional channel is black. The
forward scenery visible outside the windows reads a separate channel
selected by its material. The renderer carries that selector forward
one frame, then uses the current source direction and spectral RGB power.
It does not read the room's baked illumination target. Use nonzero
`LARECOMP_WORLD_RAYLEIGH` (tested at 0.1) to scatter daylight.

The room is a cutaway. Rays escaping through its absent camera wall
would flood the house with sunlight. Bounds of the matched curtain
meshes define up to 16 approximate axis-aligned openings. The renderer
tests rays against the scene BVH and samples the sky through these openings
using both cosine and area samples. A power heuristic combines the two.
This assumes disjoint windows and does not model transmission through
the cloth. The exterior backdrop itself remains a forward draw.
Unrecognized rooms or missing window submissions can still go dark.

A 32 by 18 grid meters the geometric mean luminance of opaque surfaces
from the path buffer, albedo and direct visibility. The meter targets
18% gray, smooths changes and compresses highlights in the opaque pass.
No energy is added to the transport. HUD and translucent effects are
drawn later. For a fixed exposure comparison, set the room override.

For a 4K check use 6 paths, 5 bounces, a fixed camera and at least 100
frames after switching lighting. Check `tools/test_ray_world.py --room --log LOG`
with Vulkan validation and a sun dump. Repeat with the dark test enabled
and add `--dark`. The latter requires a completely black path buffer.

The optional balance image stores linear fractions as UNORM8. Blue marks
geometry. Red is the traced diffuse share (including any traced sky) of the composite luminance, and
green is the fraction of existing light removed by occlusion. For red below
one, the relative luminance change from the GI pass is approximately
`(red - green) / (1 - red)`. This measures the deferred buffer before tone
mapping and excludes the change from replacing the sun mask.
Capture gameplay before and after the switch. The renderer writes
`build/sun.png` (white is visible) and `build/bounce.png` (filtered
irradiance, mapped to SDR). Leave at least two 30-frame sampling intervals
after the switch. Run these checks with glslc and spirv-val on PATH.

    python tools/test_ray_capture.py
    python tools/test_ray_sun.py
    python tools/test_ray_world.py --log path/to/test.log

Run `python tools/test_ray_world.py --gpu` with a C compiler and Vulkan
1.2 development files for a headless retention check. The production
compute shader runs on a synthetic triangle through 2,048 missed builds.
The check covers positions, opacity masks, cached color and eviction.
A second dispatch exercises the same lookup function as geometry capture.
It removes the first key in a collision chain and updates a displaced
triangle before reusing the hole, then inserts 32 colliding keys in
parallel. Tombstones preserve probe chains until a later insertion.

For a retention test, enable world mode before turning the camera. Set
`LARECOMP_HISTORY_COMPARE=1` and pick a nonzero `LARECOMP_SUN_DUMP` frame
after the turn. The diagnostic retraces the same rays while skipping only
the retained primitive range and saves `build/current.png`. Compare with
`build/sun.png`. Run the world test with `--history` for a known view
where offscreen casters affect the mask. It checks visibility is monotonic
and that the cache contributed, with no sampled table misses or overflow.

The test targets an outdoor save with water, actors, grass and sunlight.
It cannot prove coverage of every map or shader. Camera and cascade
culling, unsubmitted objects, transparent effects, alternate lighting
programs and geometry with incompatible varyings remain limitations.
Cutout visibility uses 64 samples per triangle. Solid variants without
a discard read albedo once and preserve full coverage. Matched cutout
variants use the material threshold from CB7 or the grass cutoff of
0.5. Covered samples block a ray without another constant attenuation.
Coarse silhouettes,
faceted shadow boundaries and camera-dependent color at disocclusions
can still be visible.
