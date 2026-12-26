"""Validate live ray-query passes and optionally check a renderer capture."""
import argparse
import ast
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--dark", action="store_true", help="Verify an isolated light-off capture")
parser.add_argument("--plaza", action="store_true", help="Check urban geometry and a material emission dump")
parser.add_argument("--room", action="store_true", help="Check a house capture with traced window lighting")
parser.add_argument("--gpu", action="store_true", help="Run headless Vulkan retention tests")
parser.add_argument("--log", type=Path)
parser.add_argument("--water", choices=("visible", "absent"), help="Require a paired water capture")
parser.add_argument("--history", action="store_true", help="Require a paired offscreen-caster test after a camera turn")
args = parser.parse_args()
if args.water and not args.log:
    parser.error("--water requires --log")
if args.dark and not args.log:
    parser.error("--dark requires --log")
if args.plaza and (not args.log or args.room or args.history):
    parser.error("--plaza requires a separate urban capture")
if args.room and (not args.log or args.history):
    parser.error("--room requires --log and is separate from the outdoor --history check")
if args.history and not args.log:
    parser.error("--history requires --log")

root = Path(__file__).resolve().parents[1]
src = (root / "runtime/nvn/vulkan/shaders.c").read_text(encoding="utf-8")
query = (root / "runtime/nvn/vulkan/world_query.h").read_text(encoding="utf-8")
src = src.replace("            WORLD_QUERY", query)
sky = (root / "runtime/nvn/vulkan/world_sky_glsl.h").read_text(encoding="utf-8")
src = src.replace("            WORLD_SKY_GLSL", sky)
brdf = (root / "runtime/nvn/vulkan/world_brdf_glsl.h").read_text(encoding="utf-8")
src = src.replace("            WORLD_BRDF_GLSL", brdf)
with tempfile.TemporaryDirectory() as folder:
    for name in ("world", "world_water", "world_dome", "world_adapt", "world_gain", "bounce", "world_filter", "world_apply", "bounce_view", "world_temporal", "world_surface", "world_weather", "world_meter", "world_transmission", "world_gloss", "world_emission"):
        path = Path(folder) / (name + ".frag")
        body = src.split('if (!strcmp(name, "' + path.name + '")) {', 1)[1].split("\n    }", 1)[0]
        shader = "".join(ast.literal_eval(s) for s in re.findall(r'^\s*("(?:\\.|[^"\\])*")', body, re.M))
        path.write_text(shader, encoding="utf-8")
        spv = path.with_suffix(".spv")
        subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
        if name in ("world", "bounce", "world_water"):
            assert b"SPV_KHR_ray_query" in spv.read_bytes()
            assert "rayQueryConfirmIntersectionEXT" in shader
        if name == "world_water":
            water = shader[shader.index("const float eta="):shader.index("vec3 positionAt(")]
            water += shader[shader.index("float dielectric("):shader.index("vec3 sky(")]
            water += shader[shader.index("vec3 reflectedSources("):shader.index("vec3 mirror(")]
        if name == "bounce":
            glossy = shader[shader.index("vec3 fresnel("):shader.index("float random01(inout uint state);")]
            glossy += shader[shader.index("float lightPdf("):shader.index("// Next-event estimation")]
        if name == "world":
            assert "original" not in shader and "binding=2" not in shader

    source = (root / "runtime/nvn/vulkan/ray.c").read_text(encoding="utf-8")
    for name, end in (("history", "static const char color_source"), ("color", "static bool color_init")):
        compute = source.split(f"static const char {name}_source[] =", 1)[1].split(end, 1)[0]
        path = Path(folder) / (name + ".comp")
        spv = path.with_suffix(".spv")
        path.write_text("".join(ast.literal_eval(s) for s in re.findall(r'^\s*("(?:\\.|[^"\\])*")', compute, re.M)), encoding="utf-8")
        subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
        if name == "history" and args.gpu:
            exe = Path(folder) / ("history.exe" if os.name == "nt" else "history")
            cc = shlex.split(os.environ.get("CC", "clang"))
            lights = exe.with_name("lights" + exe.suffix)
            subprocess.run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", str(root / "tools/test_world_lights.c"),
                                 "-o", str(lights)], check=True)
            subprocess.run([lights], check=True)
            air = exe.with_name("air" + exe.suffix)
            subprocess.run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", str(root / "tools/test_world_air.c"),
                                 "-lm", "-o", str(air)], check=True)
            subprocess.run([air], check=True)
            lib = "-lvulkan-1" if os.name == "nt" else "-lvulkan"
            subprocess.run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", str(root / "tools/test_ray_history.c"),
                                 lib, "-o", str(exe)], check=True)
            subprocess.run([exe, spv], check=True)
            subprocess.run([exe, spv, "emission"], check=True)
            subprocess.run([exe, spv, "finish"], check=True)
            # Validate the production depth sampler, then replace just its input
            # with deterministic 2x2 neighborhoods for the buffer-only harness.
            occluded = path.read_text(encoding="utf-8").replace("#version 460", "#version 460\n#define WORLD_OCCLUDED")
            for depth in (None, "vec4(.8)", "vec4(.8,.8,0.,.8)", "vec4(.3)", "vec4(0.)"):
                fixture = occluded
                if depth:
                    fixture = fixture.replace("layout(binding=0) uniform sampler2D cameraDepth;", "")
                    fixture = fixture.replace("textureGather(cameraDepth,uv)", depth)
                path.write_text(fixture, encoding="utf-8")
                subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
                subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
                if depth:
                    subprocess.run([exe, spv] + (["hidden"] if depth == "vec4(.8)" else []), check=True)
            path = Path(folder) / "distribution.comp"
            body = source.split("static const char distribution_source[] =", 1)[1].split("static bool history_init", 1)[0]
            path.write_text("".join(ast.literal_eval(s) for s in re.findall(r'^\s*("(?:\\.|[^"\\])*")', body, re.M)), encoding="utf-8")
            subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
            for count in (0, 1, 127, 129, 1237, 4096, 5000):
                subprocess.run([exe, spv, f"cdf{count}"], check=True)
            path = Path(folder) / "gloss.comp"
            path.write_text("""#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(local_size_x=128) in;
layout(buffer_reference,std430) buffer Results {vec4 sums[];};
layout(push_constant) uniform Test {uvec2 outAddr;} pc;
""" + glossy + """
// Exercise the live mirror code with one unit source, no falloff
// clamp, range 2, radius 0.25, behind a tree node containing the eye.
const int weather=0,emitters=1,WORLD_LIGHT_COUNT=2;
vec4 sampleLight(int bindingIndex,ivec2 p,int lod){
    if(bindingIndex==weather)return vec4(0.,0.,.25,0.);
    if(p.y==0)return p.x==0?vec4(-2.):vec4(2.);
    return p.x==0?vec4(0.,0.,1.,2.):vec4(1.,.5,.25,0.);
}
#define texelFetch sampleLight
""" + water + """
void main(){
    uint k=gl_LocalInvocationID.x;
    vec3 sum=vec3(0);
    float disk=0.,lambert=0.,error=0.;
    const float pi=3.14159265;
    uvec4 source=uvec4(0u,floatBitsToUint(pi),floatBitsToUint(1.),0u);
    for(int i=0;i<256;i++){
        // Unit radiance disk at unit distance. The power heuristic should
        // integrate to sin^2(pi/4) across the two overlapping proposals.
        float u=(float(k*256u+uint(i))+.5)/32768.;
        float t,scale;
        float radius=.9;
        vec3 axis=vec3(0,0,1);
        vec3 L=sphereSample(axis,1.,radius,vec2(u,fract(219.33*u)),t,scale);
        lambert+=L.z*scale;
        error=max(error,max(abs(length(L)-1.),abs(length(t*L-axis)-radius)));
        float c=inversesqrt(1.+u);
        disk+=c/pi*emitterWeight(lightPdf(source,1.,1.+u,c),c/pi);
        if(u<.5){
            float cosTheta=sqrt(1.-u);
            disk+=hitWeight(lightPdf(source,1.,1./(1.-u),cosTheta),cosTheta/pi);
        }
        vec2 xi=vec2((float(k)+.5)/128.,(float(i)+.5)/256.);
        for(int j=0;j<3;j++){
            float z=j==1?.25:1.;
            vec3 V=vec3(sqrt(1.-z*z),0.,z);
            vec3 weight;
            vec3 D=glossyDirection(mat3(1),V,j==2?.002025:1.,vec3(1),xi,weight);
            if(D.z>0.)sum[j]+=weight.x;
        }
    }
    Results(pc.outAddr).sums[k]=vec4(sum/256.,disk/256.);
    vec3 p=vec3(0),d=vec3(0,0,1);
    vec3 energy=reflectedSources(p,d,2.)*(pi*.25*.25);
    float residual=length(energy-vec3(.5,.25,.125));
    residual+=length(reflectedSources(p,d,.74));
    residual+=length(reflectedSources(p,-d,2.));
    residual+=length(reflectedSources(p,d.yzx,2.));
    residual+=length(reflectedSources(vec3(0,0,-3),d,10.));
    float edge=dielectric(float(k)/127.);
    float reflectionError=abs(dielectric(0.)-1.)+abs(dielectric(1.)-.02037319);
    Results(pc.outAddr).sums[k+128u]=vec4(lambert/256.,error,residual,reflectionError+abs(edge-clamp(edge,0.,1.)));
}
""", encoding="utf-8")
            subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
            subprocess.run([exe, spv, "gloss"], check=True)
            capture = (root / "runtime/nvn/vulkan/ray_capture.c").read_text(encoding="utf-8")
            body = capture.split("char *world_geometry(", 1)[1]
            lines = "".join(ast.literal_eval(s) for s in re.findall(r'^\s*("(?:\\.|[^"\\])*")', body, re.M))
            claim = lines[lines.index("layout(buffer_reference"):lines.index("layout(location=10)")]
            path = Path(folder) / "publish.comp"
            path.write_text("""#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
layout(local_size_x=128) in;
layout(push_constant) uniform Test {uvec2 mesh,indexTable;} pc;
""" + claim + """
void main(){
    Index table=Index(pc.indexTable);
    uint j=gl_LocalInvocationID.x;
    if(j==0u){
        bool updated=publishTriangle(table,127u,128u,7u);
        bool reused=publishTriangle(table,127u,256u,8u);
        table.entry[128].x=(updated&&reused)?1u:0u;
    }
    memoryBarrierBuffer();
    barrier();
    if(j>0u&&j<=32u)publishTriangle(table,127u,128u*j+64u,j);
}
""", encoding="utf-8")
            subprocess.run(["glslc", "--target-env=vulkan1.2", path, "-o", spv], check=True)
            subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
            for scenario in ("collision", "saturated"):
                subprocess.run([exe, spv, scenario], check=True)

if args.log:
    log = args.log.read_text(encoding="utf-8", errors="replace")
    for marker in ("validation enabled (stop on error)", "validation run: ending", "[world] live BVH ready",
                   "[sun] active frame", "[world] diffuse paths", "[world] native cascade resolve bypassed",
                   "[world] local light visibility active"):
        if marker not in log:
            raise SystemExit("Missing " + marker)
    if re.search(r"VUID-|validation error|device lost|scene build failed|shader compilation failed|\[world\].* OVERFLOW", log, re.I):
        raise SystemExit("Validation failure or scene overflow")
    counts = re.findall(r"\[world\] frame \d+ triangles (\d+)/(\d+) terrain (\d+) foliage (\d+) other (\d+) cascade (\d+)", log)
    outdoor = 0
    for row in counts:
        total, capacity, *parts = map(int, row)
        assert total == sum(parts) and total <= capacity
        if min(parts) > 0:
            outdoor += 1
    if args.room:
        assert "[world] isolated sun transport frame" in log
        apertures = re.findall(r"\[world\] sampling (\d+) apertures", log)
        assert apertures and all(0 < int(n) <= 16 for n in apertures)
        assert sum(int(row[4]) > 0 and int(row[5]) > 0 for row in counts) >= 2
    elif args.plaza:
        assert sum(min(map(int, row[3:])) > 0 for row in counts) >= 2
        assert "[world] masked emission active" in log
        assert "[world] mesh lights " in log
        assert "[vk] saved build/emitters.png" in log
    else:
        assert outdoor >= 2, "Need multiple outdoor frames with all geometry classes"
    from PIL import Image
    with Image.open(args.log.parent / "build" / "sun.png") as im:
        rgb = im.convert("RGB")
        assert rgb.getextrema() == ((0, 255),) * 3
        r, g, b = rgb.split()
        assert r.tobytes() == g.tobytes() == b.tobytes()
    if "[world] paired deferred lighting at " in log:
        from PIL import ImageChops
        folder = args.log.parent / "build"
        with Image.open(folder / "pair_native.png") as original, Image.open(folder / "pair_traced.png") as traced:
            assert original.size == traced.size
            assert rgb.size in (original.size, tuple((n + 1) // 2 for n in original.size))
            assert ImageChops.difference(original.convert("RGB"), traced.convert("RGB")).getbbox()
            if args.dark:
                assert not traced.convert("RGB").getbbox(), "Residual light after replacing native RGB"
            print("Paired lighting views", traced.size)
    if args.water:
        from PIL import ImageChops
        folder = args.log.parent / "build"
        for phase in ("before", "after"):
            assert f"saved build/water_{phase}.png" in log
        with Image.open(folder / "water_before.png") as original, Image.open(folder / "water_after.png") as traced:
            assert original.size == traced.size
            assert f"[world] traced water {traced.width}x{traced.height}" in log
            after = traced.convert("RGB")
            r, g, b = ImageChops.difference(original.convert("RGB"), after).split()
            changed = ImageChops.lighter(r, ImageChops.lighter(g, b)).point(lambda x: 255 if x else 0)
            pixels = changed.histogram()[255]
            assert bool(pixels) == (args.water == "visible")
            if args.dark and pixels:
                assert not Image.composite(
                    after, Image.new("RGB", after.size), changed).getbbox(), "Residual water light"
            print("Water pixels changed", pixels)
            if "[world] traced background" in log:
                assert "saved build/dome_after.png" in log
                with Image.open(folder / "dome_after.png") as sky:
                    assert sky.size == after.size
                    final = sky.convert("RGB")
                    r, g, b = ImageChops.difference(after, final).split()
                    sky_mask = ImageChops.lighter(r, ImageChops.lighter(g, b)).point(lambda x: 255 if x else 0)
                    assert not ImageChops.multiply(changed, sky_mask).getbbox(), "Sky overwrote water"
                    if args.dark:
                        assert not Image.composite(final, Image.new("RGB", final.size), sky_mask).getbbox()
                    print("Sky pixels changed", sky_mask.histogram()[255])
    if args.history:
        rows = re.findall(r"retained (\d+)/(\d+) index-misses (\d+)", log)
        assert any(int(n) > 0 for n, cap, misses in rows), "No offscreen geometry retained"
        assert all(int(n) <= int(cap) and int(misses) == 0 for n, cap, misses in rows)
        from PIL import ImageChops
        with Image.open(args.log.parent / "build" / "current.png") as im:
            live = im.convert("RGB").getchannel(0)
            assert live.size == r.size
            darkened = sum(ImageChops.subtract(live, r).histogram()[3:])
            brightened = sum(ImageChops.subtract(r, live).histogram()[3:])
        print(f"Retained geometry darkened {darkened} shadow pixels, brightened {brightened}")
        assert darkened > 0 and brightened == 0, "Inconsistent history visibility"
        assert "[world] weather 1 transform" in log
        colors = re.findall(r"albedo refreshed (\d+) retained (\d+)", log)
        assert any(int(a) and int(b) for a,b in colors), "No offscreen albedo reused"
    stats = re.findall(r"grass (\d+) actors (\d+) water-next (\d+)/(\d+)", log)
    assert any((args.room or args.plaza or int(grass)) and int(actor) for grass, actor, _, _ in stats)
    assert all(int(n) <= int(cap) for _, _, n, cap in stats)
    with Image.open(args.log.parent / "build" / "bounce.png") as im:
        transport = im.size
        resolution = re.search(r"\[world\] resolutions sun (\d+)x(\d+) transport (\d+)x(\d+)", log)
        if resolution:
            assert tuple(map(int, resolution.groups())) == rgb.size + transport
            assert transport in (rgb.size, tuple((n + 1) // 2 for n in rgb.size))
            if transport != rgb.size and "[world] paired deferred lighting at " in log:
                with Image.open(args.log.parent / "build" / "pair_native.png") as original:
                    assert original.size == rgb.size
        else:
            assert transport == rgb.size
        if args.dark:
            assert "[world] isolated sun transport frame" in log
            assert "sun 0.00 0.00 0.00" in log
            assert im.convert("RGB").getextrema() == ((0, 0),) * 3, "Unexpected radiance with no source"
            print("Isolated path buffer is black with the light source disabled")
        else:
            assert all(high - low > 20 for low, high in im.convert("RGB").getextrema())
    if "[vk] saved build/transmission.png" in log:
        from PIL import ImageChops
        folder = args.log.parent / "build"
        with Image.open(folder / "transmission.png") as im:
            r, g, b = im.convert("RGB").split()
            assert not ImageChops.subtract(g, r).getbbox()
            assert not ImageChops.subtract(b, g).getbbox()
            print("Transmission candidates, exits and lit exits", *(sum(x.histogram()[1:]) for x in (r, g, b)))
        if "[vk] saved build/transmission_off.png" in log:
            with Image.open(folder / "transmission_off.png") as before, Image.open(folder / "pair_traced.png") as after:
                delta = ImageChops.difference(before.convert("RGB"), after.convert("RGB"))
                delta.paste((0, 0, 0), (0, 0, *delta.size), b.point(lambda x: 255 if x else 0))
                assert not delta.getbbox(), "Transmission outside illuminated exits"
    if "[world] glossy paths " in log:
        with Image.open(args.log.parent / "build" / "gloss.png") as im:
            assert im.size == transport
            peaks = im.convert("RGB").getextrema()
            if args.dark:
                assert peaks == ((0, 0),) * 3, "Unexpected glossy radiance with no source"
            else:
                assert any(high > 0 for low, high in peaks), "No glossy transport"
            print("Glossy radiance range", peaks)
    cascades = [line for line in log.splitlines() if line.startswith("[world-draw]") and "depth=1024x1024x2" in line]
    if cascades:
        assert all("cap=3" in line for line in cascades), "Native caster rasterized"
        print(len(cascades), "capture-only cascade draws")
    if args.room:
        print(len(apertures), "indoor samples with window geometry")
    elif args.plaza:
        with Image.open(args.log.parent / "build" / "emitters.png") as im:
            assert im.convert("RGB").getbbox(), "No material sources"
        print(len(counts), "plaza samples with emissive surfaces")
    else:
        print(outdoor, "outdoor samples with active geometry")
print("World shaders validated")
