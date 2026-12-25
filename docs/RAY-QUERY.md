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
world-space triangles from two recognized opaque environment passes at
frame N. This requires geometry shaders and vertex pipeline atomics.
A diagnostic geometry stage passes the original vertices through and
appends triangles to a bounded storage buffer. The buffer holds at most
131072 triangles and stays allocated for the session.

The log reports the number retained, the total attempted and world
bounds after GPU completion. No mesh is written to disk. Coverage is
partial and can include repeated draws. The capture reconstructs world
positions from clip coordinates, so check precision before using it
for close contact shadows. It does not feed a lighting pass yet.

Run `python tools/test_ray_capture.py` to exercise the selection rules
and compile and validate the generated stages with synthetic inputs.
