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
