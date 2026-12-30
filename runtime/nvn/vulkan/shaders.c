#include "world_query.h"
#include "world_sky_glsl.h"
#include "world_cloud_glsl.h"
#include "world_brdf_glsl.h"
#include "world_display_glsl.h"
#include "world_normal_glsl.h"
#include "world_paint_glsl.h"
#include "world_finish_glsl.h"
// GLSL -> SPIR-V (shaderc), descriptor layouts from the SPIR-V itself, translated NVN programs, built-in shaders.
#include <pthread.h>
#include <shaderc/shaderc.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "shaders.h"
#include "../screen_filter.h"

void vk_shaders_init(void) {  // (compilers are per thread: check shaderc works at all)
    shaderc_compiler_t c = shaderc_compiler_initialize();
    if (!c) FATAL("shaderc_compiler_initialize failed\n");
    shaderc_compiler_release(c);
}

static shaderc_shader_kind kind_of(int stage) {
    return stage == STAGE_VERTEX ? shaderc_vertex_shader : stage == STAGE_FRAGMENT ? shaderc_fragment_shader
         : stage == STAGE_GEOMETRY ? shaderc_geometry_shader : shaderc_compute_shader;
}

// SPIR-V disk cache: cache/spirv/<hash of stage + source>.spv, so a known shader costs a file read instead of a
// GLSL compile (the driver's pipeline cache only covers the step after this one).
static uint64_t src_hash(const char *src, int stage) {
    uint64_t h = (0xcbf29ce484222325ull ^ (uint64_t)stage) + 3;  // + version of the post-processing (no_contraction)
    if (g_vkc.api < VK_API_VERSION_1_3) h ^= (uint64_t)g_vkc.api << 32;  // (SPIR-V 1.5 for Vulkan 1.2: other files)
    for (const char *p = src; *p; p++) { h ^= (uint8_t)*p; h *= 0x100000001B3ull; }
    return h;
}

static uint32_t *cache_load(uint64_t h, size_t *nwords) {
    char path[64];
    snprintf(path, sizeof path, "cache/spirv/%016llx.spv", (unsigned long long)h);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *d = n > 20 && n % 4 == 0 ? malloc((size_t)n) : NULL;
    if (d && fread(d, 1, (size_t)n, f) != (size_t)n) { free(d); d = NULL; }
    fclose(f);
    if (d && d[0] != 0x07230203) { free(d); d = NULL; }
    if (d) *nwords = (size_t)n / 4;
    return d;
}

static void cache_store(uint64_t h, const uint32_t *spv, size_t nwords) {
    static int made;
    if (!made) { made = 1; mkdir("cache", 0755); mkdir("cache/spirv", 0755); }
    char path[64], tmp[80];
    snprintf(path, sizeof path, "cache/spirv/%016llx.spv", (unsigned long long)h);
    snprintf(tmp, sizeof tmp, "%s.%llx", path, (unsigned long long)(uintptr_t)&made ^ (unsigned long long)(uintptr_t)spv);
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    bool ok = fwrite(spv, 4, nwords, f) == nwords;
    fclose(f);
    if (!ok || rename(tmp, path) != 0) remove(tmp);  // (another thread may have stored it first)
}

// Vertex shaders: every float add/sub/mul/div/fma gets NoContraction, so no compiler fuses or splits them. Depth
// pre-pass and colour pass are different shaders computing the same position, and the colour pass tests EQUAL:
// any difference in fusing leaves holes (foliage flickered black). GLSL's `precise gl_Position` only covers what
// glslang traces back from the position, which the translated register code defeats.
static bool float_arith(const uint32_t *w, uint32_t wc, uint32_t op) {
    switch (op) {
    case 127: case 129: case 131: case 133: case 136:  // FNegate FAdd FSub FMul FDiv
    case 142: case 143: case 144: case 145: case 146: case 148:  // vector/matrix products, Dot
        return true;
    case 12: return wc >= 5 && w[4] == 50;  // ExtInst GLSL.std.450 Fma
    default: return false;
    }
}

static uint32_t *no_contraction(uint32_t *spv, size_t *nwords) {
    enum { OP_DECORATE = 71, DEC_NO_CONTRACTION = 42 };
    size_t n = *nwords, insert = 0, count = 0;
    uint32_t bound = spv[3];
    uint8_t *done = calloc(bound, 1);  // already decorated (glslang does it for what it traces from precise)
    for (size_t i = 5; i < n;) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFF;
        if (!wc) break;
        if (!insert && op >= 19 && op <= 39) insert = i;  // first type declaration: end of the annotations
        if (op == OP_DECORATE && wc >= 3 && spv[i + 2] == DEC_NO_CONTRACTION && spv[i + 1] < bound) done[spv[i + 1]] = 1;
        i += wc;
    }
    for (size_t i = 5; i < n;) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFF;
        if (!wc) break;
        if (float_arith(spv + i, wc, op) && spv[i + 2] < bound && !done[spv[i + 2]]) count++;
        i += wc;
    }
    if (!insert || !count) { free(done); return spv; }
    uint32_t *out = malloc((n + count * 3) * 4);
    memcpy(out, spv, insert * 4);
    size_t o = insert;
    for (size_t i = 5; i < n;) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFF;
        if (!wc) break;
        if (float_arith(spv + i, wc, op) && spv[i + 2] < bound && !done[spv[i + 2]]) {
            done[spv[i + 2]] = 1;
            out[o++] = 3u << 16 | OP_DECORATE;
            out[o++] = spv[i + 2];  // result id
            out[o++] = DEC_NO_CONTRACTION;
        }
        i += wc;
    }
    memcpy(out + o, spv + insert, (n - insert) * 4);
    *nwords = o + (n - insert);
    free(done);
    free(spv);
    return out;
}

// SPIR-V words of src, or NULL (error logged with the source). *nwords set on success. Thread-safe: one shaderc
// compiler per thread (a shared one behind a lock serialised all the pipeline workers).
// No spirv-opt by default: it rewrote the depth pre-pass and colour-pass vertex shaders differently enough that
// their depths stopped matching (EQUAL test: black holes in foliage), and it was most of the compile time; the
// driver optimises anyway. LARECOMP_VK_OPT=1 turns it back on (experiments).
uint32_t *vk_glsl_to_spirv(const char *src, int stage, const char *name, size_t *nwords) {
    uint64_t h = src_hash(src, stage);
    static int nocache = -1;
    if (nocache < 0) nocache = ENV("LARECOMP_VK_NO_SPIRV_CACHE") != NULL;
    uint32_t *out = nocache ? NULL : cache_load(h, nwords);
    if (out) return out;
    static __thread shaderc_compiler_t comp;
    if (!comp) comp = shaderc_compiler_initialize();
    shaderc_compile_options_t o = shaderc_compile_options_initialize();
    shaderc_compile_options_set_target_env(o, shaderc_target_env_vulkan,  // (SPIR-V 1.6 / 1.5: compat.c)
                                           g_vkc.api >= VK_API_VERSION_1_3 ? shaderc_env_version_vulkan_1_3 : shaderc_env_version_vulkan_1_2);
    shaderc_compile_options_set_optimization_level(o, ENV("LARECOMP_VK_OPT") ? shaderc_optimization_level_performance
                                                                                  : shaderc_optimization_level_zero);
    shaderc_compilation_result_t r = shaderc_compile_into_spv(comp, src, strlen(src), kind_of(stage), name, "main", o);
    shaderc_compile_options_release(o);
    if (shaderc_result_get_compilation_status(r) != shaderc_compilation_status_success) {
        static int nlog;
        if (nlog++ < 20) LOG("[shader] %s: GLSL compile failed:\n%s\n%s\n", name, shaderc_result_get_error_message(r), src);
    } else {
        size_t n = shaderc_result_get_length(r);
        out = malloc(n);
        memcpy(out, shaderc_result_get_bytes(r), n);
        *nwords = n / 4;
        if (stage == STAGE_VERTEX) out = no_contraction(out, nwords);
        if (!nocache) cache_store(h, out, *nwords);
    }
    shaderc_result_release(r);
    return out;
}

VkShaderModule vk_module(const uint32_t *spv, size_t nwords) {
    VkShaderModuleCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = nwords * 4, .pCode = spv};
    VkShaderModule m;
    return vkCreateShaderModule(g_vk.dev, &ci, NULL, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

VkShaderModule vk_compile_glsl(const char *src, int stage, const char *name) {
    size_t n;
    uint32_t *spv = vk_glsl_to_spirv(src, stage, name, &n);
    if (!spv) return VK_NULL_HANDLE;
    VkShaderModule m = vk_module(spv, n);
    free(spv);
    return m;
}

// ================================================================== reflection
// Just enough SPIR-V parsing to list the descriptor bindings a module declares (set, binding, type).
enum { OP_TYPE_IMAGE = 25, OP_TYPE_SAMPLER = 26, OP_TYPE_SAMPLED_IMAGE = 27, OP_TYPE_ARRAY = 28, OP_TYPE_RUNTIME_ARRAY = 29,
       OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32, OP_VARIABLE = 59, OP_DECORATE = 71 };
enum { DEC_BLOCK = 2, DEC_BUFFER_BLOCK = 3, DEC_BINDING = 33, DEC_SET = 34 };
enum { SC_UNIFORM_CONSTANT = 0, SC_UNIFORM = 2, SC_STORAGE_BUFFER = 12 };

int vk_reflect(const uint32_t *spv, size_t n, VkBindingInfo *out, int max) {
    if (n < 5 || spv[0] != 0x07230203) return 0;
    uint32_t bound = spv[3];
    int32_t *binding = malloc(bound * sizeof *binding), *set = malloc(bound * sizeof *set);
    uint8_t *flags = calloc(bound, 1);    // 1 Block, 2 BufferBlock
    uint32_t *op = calloc(bound, sizeof *op), *ref = calloc(bound, sizeof *ref), *sc = calloc(bound, sizeof *sc);
    for (uint32_t i = 0; i < bound; i++) binding[i] = set[i] = -1;
    for (size_t i = 5; i < n;) {
        uint32_t wc = spv[i] >> 16, o = spv[i] & 0xFFFF;
        if (!wc) break;
        const uint32_t *w = spv + i;
        if (o == OP_DECORATE && wc >= 3 && w[1] < bound) {
            if (w[2] == DEC_BINDING && wc >= 4) binding[w[1]] = (int32_t)w[3];
            else if (w[2] == DEC_SET && wc >= 4) set[w[1]] = (int32_t)w[3];
            else if (w[2] == DEC_BLOCK) flags[w[1]] |= 1;
            else if (w[2] == DEC_BUFFER_BLOCK) flags[w[1]] |= 2;
        } else if ((o == OP_TYPE_IMAGE || o == OP_TYPE_SAMPLER || o == OP_TYPE_SAMPLED_IMAGE || o == OP_TYPE_STRUCT) && wc >= 2 && w[1] < bound) {
            op[w[1]] = o;
        } else if ((o == OP_TYPE_ARRAY || o == OP_TYPE_RUNTIME_ARRAY) && wc >= 3 && w[1] < bound) {
            op[w[1]] = o;
            ref[w[1]] = w[2];
        } else if (o == OP_TYPE_POINTER && wc >= 4 && w[1] < bound) {
            op[w[1]] = o;
            sc[w[1]] = w[2];
            ref[w[1]] = w[3];
        } else if (o == OP_VARIABLE && wc >= 4 && w[2] < bound && w[1] < bound) {
            op[w[2]] = o;
            ref[w[2]] = w[1];  // pointer type
            sc[w[2]] = w[3];
        }
        i += wc;
    }
    int cnt = 0;
    for (uint32_t id = 0; id < bound && cnt < max; id++) {
        if (op[id] != OP_VARIABLE || binding[id] < 0) continue;
        uint32_t t = ref[ref[id]];  // pointee
        while (t < bound && (op[t] == OP_TYPE_ARRAY || op[t] == OP_TYPE_RUNTIME_ARRAY)) t = ref[t];
        VkDescriptorType dt;
        if (t >= bound) continue;
        if (op[t] == OP_TYPE_SAMPLED_IMAGE) dt = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (op[t] == OP_TYPE_IMAGE) dt = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        else if (op[t] == OP_TYPE_SAMPLER) dt = VK_DESCRIPTOR_TYPE_SAMPLER;
        else if (op[t] == OP_TYPE_STRUCT && (sc[id] == SC_STORAGE_BUFFER || (flags[t] & 2))) dt = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (op[t] == OP_TYPE_STRUCT && sc[id] == SC_UNIFORM) dt = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else continue;
        out[cnt++] = (VkBindingInfo){(uint32_t)(set[id] < 0 ? 0 : set[id]), (uint32_t)binding[id], dt};
    }
    free(binding); free(set); free(flags); free(op); free(ref); free(sc);
    return cnt;
}

VkDescriptorSetLayout vk_set_layout(const VkBindingInfo *b, int n, uint32_t set, VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding lb[96];
    uint32_t k = 0;
    for (int i = 0; i < n && k < 96; i++)
        if (b[i].set == set) lb[k++] = (VkDescriptorSetLayoutBinding){b[i].binding, b[i].type, 1, stages, NULL};
    VkDescriptorSetLayoutCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = k, .pBindings = lb};
    VkDescriptorSetLayout l;
    VK_CHECK(vkCreateDescriptorSetLayout(g_vk.dev, &ci, NULL, &l));
    return l;
}

// ================================================================== built-in shaders
static const char *builtin_src(const char *name, int *stage) {
    if (!strcmp(name, "present.vert")) {
        *stage = STAGE_VERTEX;
        // pv[0].x: flip (lower-left origin), pv[1]: uv crop (origin, size). Fullscreen triangle; Vulkan NDC y points down.
        return "#version 450\n"
               "layout(push_constant) uniform P { vec4 a; vec4 crop; } pc;\n"
               "layout(location = 0) out vec2 uv;\n"
               "void main() {\n"
               "  vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);\n"
               "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
               "  vec2 u = vec2(p.x, pc.a.x > 0.5 ? 1.0 - p.y : p.y);\n"
               "  uv = pc.crop.xy + u * pc.crop.zw;\n"
               "}\n";
    }
    if (!strcmp(name, "present.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D t;\n"
               "layout(push_constant) uniform F { layout(offset = 32) vec4 pf; };\n"  // (the screen filter)
               "layout(location = 0) in vec2 uv;\n"
               "layout(location = 0) out vec4 o;\n"
               "void main() {\n"
               "  vec3 c = texture(t, uv).rgb;\n"
               SCREEN_FILTER_SRC("vec3")
               "  o = vec4(c, 1.0);\n"
               "}\n";
    }
    // ---- decoded video, NV12 -> RGBA (exec.c vk_convert_nv12): limited range BT.601, as swscale did (the movies
    // declare no matrix). Fullscreen triangle; Vulkan NDC y points down, so uv = p.
    if (!strcmp(name, "nv12.vert")) {
        *stage = STAGE_VERTEX;
        return "#version 450\n"
               "layout(location = 0) out vec2 uv;\n"
               "void main() {\n"
               "  vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);\n"
               "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
               "  uv = p;\n"
               "}\n";
    }
    if (!strcmp(name, "nv12.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D ty;\n"
               "layout(set = 0, binding = 1) uniform sampler2D tuv;\n"
               "layout(location = 0) in vec2 uv;\n"
               "layout(location = 0) out vec4 o;\n"
               "void main() {\n"
               "  float y = (texture(ty, uv).r - 16.0 / 255.0) * (255.0 / 219.0);\n"
               "  vec2 c = (texture(tuv, uv).rg - 128.0 / 255.0) * (255.0 / 224.0);\n"
               "  o = vec4(clamp(vec3(y + 1.402 * c.y, y - 0.344136 * c.x - 0.714136 * c.y, y + 1.772 * c.x), 0.0, 1.0), 1.0);\n"
               "}\n";
    }
    if (!strcmp(name, "texcopy.frag")) {  // (texture dumps: alpha kept - foliage, fences, decals are cut out by it)
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D t;\n"
               "layout(location = 0) in vec2 uv;\n"
               "layout(location = 0) out vec4 o;\n"
               "void main() { o = texture(t, uv); }\n";
    }
    if (!strcmp(name, "world_weather.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(push_constant) uniform Weather {vec4 rows[8];} pc;\n"
            "layout(location=0) out vec4 value;\n"
            "void main(){value=pc.rows[int(gl_FragCoord.x)];}\n";
    }
    if (!strcmp(name, "world_dermal.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "layout(binding=2) uniform sampler2D base;\n"
            "layout(binding=3) uniform usampler2D stencilTex;\n"
            "layout(binding=4) uniform sampler2D visibility;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 flux;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 correction;\n"
            WORLD_NORMAL_GLSL
            "// A fixed pixel footprint shrinks on a face as render resolution rises.\n"
            "// Keep a dense footprint in screen space, then bound it in millimeters.\n"
            "// Both endpoints use the same normalized envelope. Rejected weight stays local.\n"
            "float dermalSigma(int height){\n"
            "    return clamp(float(height)/900.,1.,3.);\n"
            "}\n"
            "int dermalRadius(float sigma){\n"
            "    return int(ceil(2.*sigma));\n"
            "}\n"
            "float dermalNorm(float sigma,int radius){\n"
            "    float mass=1.;\n"
            "    for(int i=1;i<=radius;i++)mass+=2.*exp(-.5*float(i*i)/(sigma*sigma));\n"
            "    return 1./(mass*mass);\n"
            "}\n"
            "vec3 dermalWeight(ivec2 d,float distance2,float cosine,float sigma,float norm){\n"
            "    vec3 width=vec3(.004,.002,.0012);\n"
            "    float envelope=norm*exp(-.5*dot(vec2(d),vec2(d))/(sigma*sigma));\n"
            "    return envelope*smoothstep(.35,.85,cosine)*exp(-.5*distance2/(width*width));\n"
            "}\n"
            "// Signed azimuthal term for rough body materials. Opposite azimuths\n"
            "// cancel in a white furnace. The angular denominator is symmetric\n"
            "// and bounded even with both directions at the horizon.\n"
            "float coatDelta(vec3 n,vec3 v,vec3 l,float rough){\n"
            "    float nv=dot(n,v),nl=dot(n,l);\n"
            "    if(nv<=0.||nl<=0.||rough<=.42)return 0.;\n"
            "    float weight=.32*rough*rough*smoothstep(.42,.72,rough);\n"
            "    return weight*(dot(v,l)-nv*nl)/max(.5,max(nv,nl));\n"
            "}\n"
            "// Broad light planes, with soft transitions and no silhouette test.\n"
            "// Only remap the cosine. Visibility stays continuous in penumbrae.\n"
            "float actorRamp(float x){\n"
            "    // Complementary transitions preserve the cosine integral over a hemisphere.\n"
            "    // Keep the grazing response below the original until the first plane.\n"
            "    return .14*(smoothstep(0.,.20,x)+smoothstep(.80,1.,x))\n"
            "          +.36*(smoothstep(.235,.405,x)+smoothstep(.595,.765,x));\n"
            "}\n"
            "// Exchange the final diffuse response between skin samples. In a split\n"
            "// capture the base exchange already ran, leaving only the ramp delta.\n"
            "float skinFlux(float energy,float cosine,float base,float planes){\n"
            "    return energy*(base+planes*(actorRamp(cosine)-cosine)/max(cosine,.001));\n"
            "}\n"
            "vec3 unpackN(ivec2 p){\n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    return normalOf(e);\n"
            "}\n"
            "float incident(ivec2 p,ivec2 size,vec3 n,vec3 l){\n"
            "    float v=all(equal(textureSize(visibility,0),size))?texelFetch(visibility,p,0).r:textureLod(visibility,(vec2(p)+.5)/vec2(size),0.).r;\n"
            "    return max(0.,dot(n,l))*v;\n"
            "}\n"
            "void main(){\n"
            "    correction=vec4(0);\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy),size=textureSize(dep,0);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    bool plane=pc.opts.z>0.&&(tag==4u||tag==21u||tag==22u);\n"
            "    if(!plane&&!(tag==21u&&pc.flux.w>0.)&&!(tag==22u&&pc.opts.y>0.))return;\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    if(z<=0.)return;\n"
            "    vec2 stepUV=vec2(2.,-2.)/vec2(size);\n"
            "    vec4 h=pc.invVP*vec4((vec2(p)+.5)*stepUV+vec2(-1,1),z,1.);\n"
            "    if(abs(h.w)<1e-6)return;\n"
            "    vec3 n=unpackN(p),l=normalize(pc.sun.xyz);\n"
            "    float center=incident(p,size,n,l);\n"
            "    vec4 a=texelFetch(base,p,0);\n"
            "    float diffuse=pc.opts.x>0.?1.-.04*texelFetch(norms,p,0).a:1.;\n"
            "    if(plane){\n"
            "        float x=clamp(dot(n,l),0.,1.);\n"
            "        float response=(actorRamp(x)-x)/max(x,.001);\n"
            "        correction.rgb=pc.flux.rgb*a.rgb*(center*response*diffuse*pc.opts.z/3.14159265);\n"
            "    }\n"
            "    if(tag==4u||(tag==21u&&pc.flux.w<=0.&&pc.opts.w<=0.))return;\n"
            "    if(tag==22u){\n"
            "        vec3 v=normalize(pc.eye.xyz*h.w-h.xyz);\n"
            "        float change=coatDelta(n,v,l,a.a);\n"
            "        correction.rgb+=pc.flux.rgb*a.rgb*(center*change*diffuse*pc.opts.y/3.14159265);\n"
            "        return;\n"
            "    }\n"
            "    float local=skinFlux(center,clamp(dot(n,l),0.,1.),pc.flux.w,pc.opts.w);\n"
            "    vec3 delta=vec3(0);\n"
            "    float sigma=dermalSigma(size.y);\n"
            "    int radius=dermalRadius(sigma);\n"
            "    float norm=dermalNorm(sigma,radius);\n"
            "    for(int y=-radius;y<=radius;y++)for(int x=-radius;x<=radius;x++){\n"
            "        ivec2 d=ivec2(x,y),q=p+d;\n"
            "        if((x==0&&y==0)||any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,size)))continue;\n"
            "        if(texelFetch(stencilTex,q,0).r!=21u)continue;\n"
            "        float zq=texelFetch(dep,q,0).r;\n"
            "        if(zq<=0.)continue;\n"
            "        vec4 dh=pc.invVP*vec4(vec2(d)*stepUV,zq-z,0.);\n"
            "        if(abs(h.w+dh.w)<1e-6)continue;\n"
            "        vec3 separation=(dh.xyz-h.xyz*(dh.w/h.w))/(h.w+dh.w);\n"
            "        float dist2=dot(separation,separation);\n"
            "        if(dist2>.000144)continue;\n"
            "        // Check from both ends so integer rounding cannot make the exchange\n"
            "        // directional. A one-pixel eyelid, hair strand or gap breaks the path.\n"
            "        int steps=max(abs(x),abs(y));\n"
            "        bool clearPath=true;\n"
            "        for(int k=1;k<=steps/2;k++){\n"
            "            ivec2 offset=(d*k)/steps;\n"
            "            if(texelFetch(stencilTex,p+offset,0).r!=21u || texelFetch(stencilTex,q-offset,0).r!=21u){\n"
            "                clearPath=false;break;\n"
            "            }\n"
            "        }\n"
            "        if(!clearPath)continue;\n"
            "        vec3 m=unpackN(q);\n"
            "        float neighbor=skinFlux(incident(q,size,m,l),clamp(dot(m,l),0.,1.),pc.flux.w,pc.opts.w);\n"
            "        delta+=dermalWeight(d,dist2,dot(n,m),sigma,norm)*(neighbor-local);\n"
            "    }\n"
            "    correction.rgb+=delta*a.rgb*pc.flux.rgb*(diffuse/3.14159265);\n"
            "}\n";
    }
    if (!strcmp(name, "world_transmission.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_PROXY_DEPTH\n"
            WORLD_QUERY
            "layout(binding=2) uniform sampler2D base;\n"
            "layout(binding=3) uniform usampler2D stencilTex;\n"
            "layout(binding=4) uniform sampler2D weather;\n"
            "// A thin slab has opposing entry and exit normals. A grazing chord\n"
            "// on the same cheek or arm can also be short, but is not a slab.\n"
            "float slabSupport(vec3 n,vec3 farN,vec3 l){\n"
            "    vec3 outward=farN*sign(dot(farN,l));\n"
            "    return smoothstep(-.25,.65,-dot(n,outward));\n"
            "}\n"
            "// Thin foliage only. Confirm a masked sheet in the actual depth\n"
            "// footprint. Fully opaque cards and the unmasked grass stay unchanged.\n"
            "bool leafSheet(vec3 P, vec3 V, float radius, out vec3 face, out float tau){\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    rayQueryEXT q;\n"
            "    rayQueryInitializeEXT(q,accelerationStructureEXT(WORLD_SCENE),\n"
            "        gl_RayFlagsNoOpaqueEXT,255,P+V*radius,.001,-V,2.*radius);\n"
            "    while(rayQueryProceedEXT(q)){\n"
            "        if(rayQueryGetIntersectionTypeEXT(q,false)!=gl_RayQueryCandidateIntersectionTriangleEXT)continue;\n"
            "        uint i=3u*uint(rayQueryGetIntersectionPrimitiveIndexEXT(q,false));\n"
            "        uint tag=mesh.v[i].w>>24;\n"
            "        if(tag==127u || (tag>=251u && tag<=253u))continue;\n"
            "        uvec2 mask=uvec2(mesh.v[i+1].w,mesh.v[i+2].w);\n"
            "        if(tag==254u||all(equal(mask,uvec2(~0u)))){rayQueryConfirmIntersectionEXT(q);continue;}\n"
            "        vec2 st=rayQueryGetIntersectionBarycentricsEXT(q,false)*8.;\n"
            "        ivec2 uv=clamp(ivec2(st),ivec2(0),ivec2(7));\n"
            "        if(fract(st.x)+fract(st.y)>1.)uv=7-uv;\n"
            "        int j=uv.x+8*uv.y;\n"
            "        if((mask[j>>5]&(1u<<(j&31)))==0u)continue;\n"
            "        rayQueryConfirmIntersectionEXT(q);\n"
            "    }\n"
            "    if(rayQueryGetIntersectionTypeEXT(q,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)return false;\n"
            "    uint i=3u*uint(rayQueryGetIntersectionPrimitiveIndexEXT(q,true));\n"
            "    uint tag=mesh.v[i].w>>24;\n"
            "    if(tag<128u || tag>250u || (mesh.v[i+1].w==~0u && mesh.v[i+2].w==~0u))return false;\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 c=cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a);\n"
            "    if(!(dot(c,c)>1.e-14))return false;\n"
            "    face=normalize(c);\n"
            "    if(dot(face,V)<0.)face=-face;\n"
            "    float error=abs(rayQueryGetIntersectionTEXT(q,true)-radius);\n"
            "    tau=(1.-unpackUnorm4x8(mesh.v[i].w).a)*(1.-smoothstep(.45,1.,error/radius));\n"
            "    return tau>0.;\n"
            "}\n"
            "void main(){\n"
            "    color=vec4(0);\n"
            "    ivec2 size=textureSize(dep,0);\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    bool leaf=tag==1u && pc.opts.y>0.;\n"
            "    if(tag!=21u&&tag!=22u&&!leaf)return;\n"
            "    vec3 rho=texelFetch(base,p,0).rgb;\n"
            "    if(leaf && (rho.g<.012 || rho.g<=1.05*max(rho.r,rho.b)))return;\n"
            "    if(tag==22u&&(rho.r<.035||rho.g>.18*rho.r||rho.b>.065*rho.r))return;\n"
            "    bool debug=pc.opts.x>0.;\n"
            "    if(debug)color.r=1.;\n"
            "    vec2 uv=(vec2(p)+.5)/vec2(size);\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1.,-1.),z,1.);\n"
            "    if(z<=0.||abs(h.w)<1e-6)return;\n"
            "    vec3 P=h.xyz/h.w;\n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.)n.xy=(1.-abs(e.yx))*sign(e.xy);\n"
            "    n=normalize(n);\n"
            "    if(dot(n,pc.eye.xyz-P)<0.)n=-n;\n"
            "    vec3 L=normalize(pc.sun.xyz);\n"
            "    float back=-dot(n,L);\n"
            "    if(!leaf && back<=0.)return;\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            "    if(leaf){\n"
            "        vec3 V=pc.eye.xyz-P;\n"
            "        float zLeaf=length(V);\n"
            "        if(!(zLeaf>.08 && zLeaf<38.)) return;\n"
            "        V/=zLeaf;\n"
            "        vec3 face;float tau;\n"
            "        if(!leafSheet(P,V,.006+.00015*zLeaf,face,tau))return;\n"
            "        if(debug)color.g=1.;\n"
            "        float incidence=-dot(face,L);\n"
            "        if(incidence<=.045)return;\n"
            "        float cover=smoothstep(.028,.18,dot(face,V))*(1.-smoothstep(20.,38.,zLeaf));\n"
            "        float scatter=(1.+1.8*pow(clamp(dot(-V,L),0.,1.),4.))/1.60;\n"
            "        float response=smoothstep(.045,.35,incidence)*incidence*tau*scatter*cover;\n"
            "        if(response<=.001)return;\n"
            "        float reached=sunlit(P+.005*L-.002*face,L);\n"
            "        float energy=reached*response*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz);\n"
            "        if(debug){ color.b=clamp(energy*4.,0.,1.);return; }\n"
            "        vec3 pigment=pow(clamp(rho,vec3(0.),vec3(1.)),vec3(.50,.45,.65));\n"
            "        pigment.r=mix(pigment.r,pigment.g,.19);\n"
            "        float trans=.90*smoothstep(.02,.13,rho.g)*(.75+.25*pigment.g);\n"
            "        pigment=min(vec3(.64,.90,.34),pigment*(trans/max(.06,pigment.g))*vec3(1.05,1.,.72));\n"
            "        color.rgb=pc.dims.rgb*pigment*(energy*pc.dims.w*pc.opts.y/3.14159265);\n"
            "        return;\n"
            "    }\n"
            "    uint i;float d,vis;\n"
            "    if(!trace(P,L,.075,false,i,d,vis))return;\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    if((mesh.v[i].w>>24)!=(273u-tag))return;\n"
            "    if(debug)color.g=1.;\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 farN=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "    float support=slabSupport(n,farN,L);\n"
            "    if(support<=0.)return;\n"
            "    float incident=abs(dot(farN,L));\n"
            "    float reached=sunlit(P+(d+.002)*L,L);\n"
            "    if(debug){color.b=reached;return;}\n"
            "    // Straight-through slab approximation, RGB attenuation lengths in metres.\n"
            "    vec3 lengths=tag==21u?vec3(.008,.0035,.002):vec3(.012,.005,.003);\n"
            "    vec3 through=exp(-d/lengths);\n"
            "    color.rgb=pc.dims.rgb*rho*through*(min(back,incident)*support*reached*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz)*pc.dims.w/3.14159265);\n"
            "}\n";
    }
    if (!strcmp(name, "world_adapt.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D hdr;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D prior;\n"
            "layout(push_constant) uniform Params {vec4 controls;} pc;\n"
            "layout(location=0) out float ev;\n"
            "void main(){\n"
            "    ivec2 size=textureSize(hdr,0);\n"
            "    float sum=0.,count=0.;\n"
            "    for(int y=0;y<18;y++)for(int x=0;x<32;x++){\n"
            "        ivec2 p=ivec2((vec2(x,y)+.5)*vec2(size)/vec2(32,18));\n"
            "        if(texelFetch(dep,p,0).r<=0.)continue;\n"
            "        float v=dot(texelFetch(hdr,p,0).rgb,vec3(.2126,.7152,.0722));\n"
            "        if(!(v>0.))continue;\n"
            "        sum+=log2(clamp(v,.0001,.25));\n"
            "        count+=1.;\n"
            "    }\n"
            "    float target=count>8.?clamp(log2(pc.controls.x)-sum/count,0.,pc.controls.y):0.;\n"
            "    float previous=pc.controls.z>0.?texelFetch(prior,ivec2(0),0).r:target;\n"
            "    ev=mix(previous,target,target>previous?.035:.09);\n"
            "}\n";
    }
    if (!strcmp(name, "paint_profile.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            WORLD_NORMAL_GLSL
            PAINT_PROFILE_GLSL;
    }
    if (!strcmp(name, "paint_pigment.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            WORLD_NORMAL_GLSL
            PAINT_PIGMENT_GLSL;
    }
    if (!strcmp(name, "paint_block.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            PAINT_BLOCK_GLSL;
    }
    if (!strcmp(name, "paint_world.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            PAINT_INPUT_GLSL
            WORLD_QUERY
            WORLD_CAPTURED_WATER
            PAINT_WORLD_GLSL;
    }
    if (!strcmp(name, "paint_copy.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D src; layout(location=0) out vec4 outColor;\n"
            "void main(){vec4 c=texelFetch(src,ivec2(gl_FragCoord.xy),0);\n"
            "outColor=c.a>0.?vec4(0,0,0,1):c;}\n";
    }
    if (!strcmp(name, "world_actor_palette.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "layout(binding=2) uniform sampler2D base;\n"
            "layout(binding=3) uniform usampler2D tags;\n"
            "layout(binding=4) uniform sampler2D visibility;\n"
            "layout(push_constant) uniform Params {vec4 key;} pc;\n"
            "layout(location=0) out vec4 factor;\n"
            WORLD_NORMAL_GLSL
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy),size=textureSize(dep,0);\n"
            "    uint tag=texelFetch(tags,p,0).r;\n"
            "    if((tag!=4u&&tag!=21u&&tag!=22u&&tag!=31u)||texelFetch(dep,p,0).r<=0.)discard;\n"
            "    vec4 a=texelFetch(base,p,0);\n"
            "    float matte=smoothstep(.35,.68,a.a);\n"
            "    if(matte<=0.)discard;\n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec3 n=normalOf(vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.);\n"
            "    float v=all(equal(textureSize(visibility,0),size))?texelFetch(visibility,p,0).r:textureLod(visibility,(vec2(p)+.5)/vec2(size),0.).r;\n"
            "    float key=smoothstep(.08,.38,v*max(0.,dot(n,pc.key.xyz)));\n"
            "    vec3 shade=tag==21u?vec3(1.09,.94,1.08):vec3(.94,.99,1.14);\n"
            "    vec3 gain=mix(shade,vec3(1.055,1.,.945),key);\n"
            "    vec3 energy=max(vec3(.002),a.rgb)*vec3(.2126,.7152,.0722);\n"
            "    gain*=dot(energy,vec3(1))/dot(energy,gain);\n"
            "    factor=vec4(mix(vec3(1),gain,pc.key.w*matte),1.);\n"
            "}\n";
    }
    if (!strcmp(name, "world_actor_accents.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform usampler2D tags;\n"
            "layout(binding=1) uniform sampler2D aux;\n"
            "layout(binding=2) uniform sampler2D base;\n"
            "layout(location=0) out vec4 result;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            // 6 stores the animated glint and the intrinsic color of
            // luminous markings in aux. 22 uses it for unrelated data.
            "    if(texelFetch(tags,p,0).r!=6u)discard;\n"
            "    vec4 a=texelFetch(base,p,0);\n"
            "    vec3 e=clamp(texelFetch(aux,p,0).rgb,vec3(0),vec3(8));\n"
            "    float peak=max(e.r,max(e.g,e.b));\n"
            "    float highlight=smoothstep(.04,.40,peak);\n"
            "    float pigment=1.-smoothstep(.012,.065,max(a.r,max(a.g,a.b)));\n"
            "    if(highlight*pigment<=0.)discard;\n"
            "    result=vec4(e*highlight*pigment,0.);\n"
            "}\n";
    }
    if (!strcmp(name, "world_actor_tags.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform usampler2D tags;\n"
            "layout(location=0) out vec4 color;\n"
            "void main(){\n"
            "    float t=float(texelFetch(tags,ivec2(gl_FragCoord.xy),0).r);\n"
            "    color=vec4(vec3(t/255.),1.);\n"
            "}\n";
    }
    if (!strcmp(name, "world_actor_exposure.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D hdr;\n"
            "layout(binding=1) uniform sampler2D depth;\n"
            "layout(binding=2) uniform usampler2D tags;\n"
            "layout(push_constant) uniform Params {vec4 controls;} pc;\n"
            "layout(location=0) out float stops;\n"
            "bool actorSurface(uint t){return (t>=4u&&t<=7u)||t==21u||t==22u||t==31u;}\n"
            "float actorStops(float y,float key,float lift){\n"
            "    float t=key/(key+max(0.,y));\n"
            "    return log2(1.+(exp2(lift)-1.)*t*t);\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    stops=0.;\n"
            "    if(any(notEqual(textureSize(tags,0),textureSize(hdr,0))))return;\n"
            "    if(!actorSurface(texelFetch(tags,p,0).r)||texelFetch(depth,p,0).r<=0.)return;\n"
            "    float y=dot(texelFetch(hdr,p,0).rgb,vec3(.2126,.7152,.0722));\n"
            "    stops=actorStops(y,pc.controls.x,pc.controls.w);\n"
            "}\n";
    }
    if (!strcmp(name, "world_led_mask.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D sourceTex;\n"
            "layout(binding=1) uniform sampler2D baseTex;\n"
            "layout(binding=2) uniform usampler2D tags;\n"
            "layout(location=0) out vec2 weight;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    weight=vec2(0);\n"
            "    if(texelFetch(tags,p,0).r!=1u)return;\n"
            "    vec4 a=texelFetch(baseTex,p,0);\n"
            "    vec4 e=texelFetch(sourceTex,p,0);\n"
            "    float dr=abs(a.a-.314),dm=abs(e.a-.2);\n"
            "    float finish=(1.-smoothstep(.090,.120,dr))*(1.-smoothstep(.014,.023,dm));\n"
            "    if(finish<=0.)return;\n"
            "    float core=1.-smoothstep(.011,.028,max(dr,dm));\n"
            "    float peak=max(e.r,max(e.g,e.b));\n"
            "    if(peak<=.02)return;\n"
            "    float sat=1.-min(e.r,min(e.g,e.b))/peak;\n"
            "    float baseSat=1.-min(a.r,min(a.g,a.b))/max(max(a.r,max(a.g,a.b)),1e-6);\n"
            "    weight.r=finish*smoothstep(.35,.68,sat)*smoothstep(.24,.57,baseSat);\n"
            "    weight.g=core*weight.r;\n"
            "}\n";
    }
    if (!strcmp(name, "world_led_rgb.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D hdr;\n"
            "layout(binding=1) uniform sampler2D nowDepth;\n"
            "layout(binding=2) uniform sampler2D preDepth;\n"
            "layout(binding=3) uniform sampler2D gate;\n"
            "layout(location=0) out vec4 factor;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy),sz=textureSize(hdr,0);\n"
            "    factor=vec4(1.);\n"
            "    if(any(notEqual(textureSize(gate,0),sz)))return;\n"
            "    float m=texelFetch(gate,p,0).g;\n"
            "    float w=texelFetch(gate,p,0).r;\n"
            "    if(w<=0.)return;\n"
            "    float d=texelFetch(nowDepth,p,0).r;\n"
            "    if(d<=0.||d!=texelFetch(preDepth,p,0).r)return;\n"
            "    vec3 rgb=max(vec3(0),texelFetch(hdr,p,0).rgb);\n"
            "    float neutral=min(min(rgb.r,rgb.g),rgb.b);\n"
            "    w*=1.-smoothstep(.20,.70,neutral);\n"
            "    if(w<=0.)return;\n"
            "    // The compressed finish can deviate at the divider.\n"
            "    // Accept the tail only close to full-strength emitting panel pixels.\n"
            "    if(m<.995){\n"
            "        float anchor=m;\n"
            "        ivec2 dirs[4]=ivec2[4](ivec2(1,0),ivec2(-1,0),ivec2(0,1),ivec2(0,-1));\n"
            "        for(int i=1;i<=4;i++)for(int j=0;j<4;j++){\n"
            "            int r=max(1,int(round(float(sz.x*i)/192.)));\n"
            "            ivec2 q=clamp(p+dirs[j]*r,ivec2(0),sz-1);\n"
            "            anchor=max(anchor,texelFetch(gate,q,0).g);\n"
            "        }\n"
            "        w*=smoothstep(.07,.88,anchor);\n"
            "    }\n"
            "    float area=0.;\n"
            "    for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){\n"
            "        ivec2 q=clamp(p+ivec2(x,y),ivec2(0),sz-1);\n"
            "        area+=float((3-abs(x))*(3-abs(y)))*texelFetch(gate,q,0).r;\n"
            "    }\n"
            "    w*=smoothstep(.16,.96,area/81.);\n"
            "    vec3 excess=max(rgb-.68,vec3(0));\n"
            "    vec3 z=log(1.+excess/.35);\n"
            "    vec3 mapped=min(rgb,vec3(.68))+.35*z/(1.+z);\n"
            "    factor.rgb=mix(vec3(1),mapped/max(rgb,vec3(.000001)),w);\n"
            "}\n";
    }
    if (!strcmp(name, "world_led_apply.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D gainTex;\n"
            "layout(location=0) out vec4 factor;\n"
            "void main(){factor=texelFetch(gainTex,ivec2(gl_FragCoord.xy),0);}\n";
    }
    if (!strcmp(name, "world_sheen_mask.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D normalTex;\n"
            "layout(binding=1) uniform sampler2D finishTex;\n"
            "layout(binding=2) uniform usampler2D tags;\n"
            "layout(location=0) out float weight;\n"
            WORLD_NORMAL_GLSL
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    weight=0.;\n"
            "    if(texelFetch(tags,p,0).r!=1u)return;\n"
            "    float rough=texelFetch(finishTex,p,0).a;\n"
            "    if(rough>=.58)return;\n"
            "    uvec3 b=uvec3(round(texelFetch(normalTex,p,0).rgb*255.));\n"
            "    vec3 n=normalOf(vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.);\n"
            "    weight=smoothstep(.64,.90,n.y)*(1.-smoothstep(.38,.58,rough));\n"
            "}\n";
    }
    if (!strcmp(name, "world_sky_stops.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D hdr;\n"
            "layout(binding=1) uniform sampler2D nowDepth;\n"
            "layout(binding=2) uniform sampler2D preDepth;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out float stops;\n"
            "void main(){\n"
            "    stops=0.;\n"
            "    ivec2 size=textureSize(hdr,0),p=ivec2(gl_FragCoord.xy);\n"
            "    if(any(notEqual(textureSize(nowDepth,0),size))||any(notEqual(textureSize(preDepth,0),size)))return;\n"
            "    if(texelFetch(nowDepth,p,0).r!=0.||texelFetch(preDepth,p,0).r!=0.)return;\n"
            "    vec3 rgb=max(vec3(0.),texelFetch(hdr,p,0).rgb);\n"
            "    float peak=max(rgb.r,max(rgb.g,rgb.b));\n"
            "    float low=min(rgb.r,min(rgb.g,rgb.b));\n"
            "    float knee=pc.opts.z;\n"
            "    if(!(peak>knee))return;\n"
            "    // Preserve the chromatic dome and coloured atmospheric features.\n"
            "    float weight=pc.opts.y*smoothstep(.55,.83,low/peak);\n"
            "    if(weight<=0.)return;\n"
            "    vec2 uv=gl_FragCoord.xy/vec2(size);\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),0.,1.);\n"
            "    vec3 D=normalize(h.xyz-h.w*pc.eye.xyz);\n"
            "    vec3 L=normalize(pc.sun.xyz);\n"
            "    // Keep the solar disk and its immediate halo, plus the horizon haze.\n"
            "    float shield=max(.022,pc.opts.x*3.);\n"
            "    weight*=smoothstep(shield,shield+.045,length(D-L))*smoothstep(.035,.145,D.y);\n"
            "    if(weight<=0.)return;\n"
            "    float excess=peak-knee;\n"
            "    float rolled=knee+excess/(1.+excess/pc.opts.w);\n"
            "    stops=log2(mix(1.,rolled/peak,weight));\n"
            "}\n";
    }
    if (!strcmp(name, "world_sheen_stops.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D hdr;\n"
            "layout(binding=1) uniform sampler2D nowDepth;\n"
            "layout(binding=2) uniform sampler2D preDepth;\n"
            "layout(binding=3) uniform sampler2D maskTex;\n"
            "layout(push_constant) uniform Params {vec4 controls;} pc;\n"
            "layout(location=0) out float stops;\n"
            "float shoulderGain(float y,float knee){\n"
            "    if(y<=knee)return 1.;\n"
            "    float t=(y-knee)/knee;\n"
            "    // At the knee, both value and slope match the untreated signal.\n"
            "    // Logarithmic compression followed by a bounded roll-off preserves headroom.\n"
            "    float p=log(1.+t);\n"
            "    return knee*(1.+p/(1.+.45*p))/y;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    stops=0.;\n"
            "    if(any(notEqual(textureSize(maskTex,0),textureSize(hdr,0))))return;\n"
            "    float blend=texelFetch(maskTex,p,0).r*pc.controls.y;\n"
            "    if(blend<=0.)return;\n"
            "    float d=texelFetch(nowDepth,p,0).r;\n"
            "    if(d<=0.||d!=texelFetch(preDepth,p,0).r)return;\n"
            "    vec3 rgb=max(vec3(0),texelFetch(hdr,p,0).rgb);\n"
            "    float y=max(max(rgb.x,rgb.y),rgb.z);\n"
            "    stops=log2(mix(1.,shoulderGain(y,pc.controls.x),blend));\n"
            "}\n";
    }
    if (!strcmp(name, "world_night_curve.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D hdr;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(push_constant) uniform Params {vec4 controls;} pc;\n"
            "layout(location=0) out float stops;\n"
            "float shadowStops(float luminance,float key,float lift){\n"
            "    // For lift <= 2 the curve y*(1+(2^lift-1)/(1+y/key)^2)\n"
            "    // is monotonic. Zero signal remains zero and highlights converge\n"
            "    // to the original exposure without changing chromaticity.\n"
            "    float falloff=key/(key+max(0.,luminance));\n"
            "    return log2(1.+(exp2(lift)-1.)*falloff*falloff);\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    float y=dot(texelFetch(hdr,p,0).rgb,vec3(.2126,.7152,.0722));\n"
            "    stops=texelFetch(dep,p,0).r>0.?shadowStops(y,pc.controls.x,pc.controls.w):0.;\n"
            "}\n";
    }
    if (!strcmp(name, "world_gain.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D exposure;\n"
            "layout(location=0) out vec4 factor;\n"
            "void main(){ivec2 p=min(ivec2(gl_FragCoord.xy),textureSize(exposure,0)-1);factor=vec4(vec3(exp2(texelFetch(exposure,p,0).r)),1.);}\n";
    }
    // One exact 16-bit integer per float channel, 64 lights per texel.
    // The publication order is unstable, so never select by index stride.
    if (!strcmp(name, "world_air_sources.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            "layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer Mesh {uvec4 v[];};\n"
            "layout(binding=0) uniform sampler2D weather;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 mask;\n"
            "void main(){\n"
            "    mask=vec4(0);\n"
            "    uvec4 parts=uvec4(max(vec4(0.),texelFetch(weather,ivec2(1,0),0)));\n"
            "    uvec2 addr=parts.xz|(parts.yw<<16);\n"
            "    if(all(equal(addr,uvec2(0)))||(int(pc.dims.w)&4)==0)return;\n"
            "    Mesh table=Mesh(addr), mesh=Mesh(floatBitsToUint(pc.opts.zw));\n"
            "    uint n=min(14336u,table.v[1].y),base=uint(gl_FragCoord.x)*64u;\n"
            "    uvec4 bits=uvec4(0);\n"
            "    for(uint k=0u;k<64u&&base+k<n;k++){\n"
            "        uint i=table.v[2u+base+k].x;\n"
            "        uint g=mesh.v[i+1].w&0xffffffu;\n"
            "        if(g==0u||(mesh.v[i+2].w&0x800000u)!=0u)continue;\n"
            "        vec3 E=vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
            "        if(max(E.r,max(E.g,E.b))<12.)continue;\n"
            "        vec3 center=(uintBitsToFloat(mesh.v[i].xyz)+uintBitsToFloat(mesh.v[i+1].xyz)+uintBitsToFloat(mesh.v[i+2].xyz))/3.;\n"
            "        if(distance(center,pc.eye.xyz)>=64.)continue;\n"
            "        bits[k>>4]|=1u<<(k&15u);\n"
            "    }\n"
            "    mask=vec4(bits);\n"
            "}\n";
    }
    if (!strcmp(name, "world_beams.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D surface;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D scattered;\n"
            "layout(binding=3) uniform sampler2D weather;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_IGNORE_WATER\n"
            WORLD_QUERY
            "layout(binding=4) uniform sampler2D activeLights;\n"
            "uint airHalf(uvec4 words,uint h){return words[2u*h]|(words[2u*h+1u]<<16u);}\n"
            "uint airTake(inout uint bits,uint block,uint h){\n"
            "    uint j=64u*block+32u*h+uint(findLSB(bits));\n"
            "    bits&=bits-1u;return j;\n"
            "}\n"
            // Clip the view segment to the light's scattering sphere, then
            // integrate inverse-square falloff in angular coordinates.
            "vec2 airInterval(float t,float r2,float end,float radius){\n"
            "    float halfChord=sqrt(max(0.,16.-r2));\n"
            "    vec2 segment=clamp(vec2(t-halfChord,t+halfChord),0.,end);\n"
            "    return atan((segment-t)/radius);\n"
            "}\n"
            "// Integrate extinction exactly inside each stratum. Jitter visibility\n"
            "// in optical depth so unoccluded air has no sampling noise.\n"
            "vec2 airStep(int i,float seed,float nearEnd,float farEnd,float rate,inout float trans){\n"
            "    float u=float(i+1)/8.;\n"
            "    float bound=i<8?nearEnd*u*u:mix(nearEnd,farEnd,float(i-7)/6.);\n"
            "    float next=exp(-rate*bound);\n"
            "    float weight=(trans-next)/rate;\n"
            "    float xi=fract(seed+.61803399*float(i));\n"
            "    float t=-log(mix(trans,next,xi))/rate;\n"
            "    trans=next;\n"
            "    return vec2(clamp(t,0.,bound),max(0.,weight));\n"
            "}\n"
            "// Integrate compact emissive triangles along the camera segment.\n"
            "// Trace each bright source independently to keep lamp halos stable.\n"
            "vec3 localAir(vec3 D,float lengthToSurface){\n"
            "    uvec4 parts=uvec4(max(vec4(0.),texelFetch(weather,ivec2(1,0),0)));\n"
            "    uvec2 addr=parts.xz|(parts.yw<<16);\n"
            "    if(all(equal(addr,uvec2(0)))||(int(pc.dims.w)&4)==0)return vec3(0);\n"
            "    Mesh table=Mesh(addr), mesh=Mesh(WORLD_MESH);\n"
            "    uint n=table.v[1].y;\n"
            "    if(n==0u)return vec3(0);\n"
            "    vec3 sum=vec3(0);\n"
            "    for(uint block=0u;block*64u<min(n,14336u);block++){\n"
            "      uvec4 packedBits=uvec4(texelFetch(activeLights,ivec2(block,0),0));\n"
            "      for(uint halfIndex=0u;halfIndex<2u;halfIndex++){\n"
            "       uint bits=airHalf(packedBits,halfIndex);\n"
            "       while(bits!=0u){\n"
            "        uint j=airTake(bits,block,halfIndex);\n"
            "        uvec4 entry=table.v[2u+j];\n"
            "        uint i=entry.x;\n"
            "        uint g=mesh.v[i+1].w&0xffffffu;\n"
            "        vec3 E=vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
            "        vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "        vec3 b=uintBitsToFloat(mesh.v[i+1].xyz),c=uintBitsToFloat(mesh.v[i+2].xyz);\n"
            "        vec3 q=(a+b+c)/3.-pc.eye.xyz;\n"
            "        float t=dot(D,q);\n"
            "        if(t<=-4.||t>=lengthToSurface+4.)continue;\n"
            "        vec3 offset=q-t*D;\n"
            "        float r2=dot(offset,offset);\n"
            "        if(r2>=16.)continue;\n"
            "        float r=sqrt(r2+.075);\n"
            "        vec2 interval=airInterval(t,r2,lengthToSurface,r);\n"
            "        float span=interval.y-interval.x;\n"
            "        if(span<=0.)continue;\n"
            "        vec3 norm=cross(b-a,c-a);\n"
            "        float area=uintBitsToFloat(entry.y);\n"
            "        float fade=1.-smoothstep(56.,64.,length(q));\n"
            "        vec3 scale=E*(fade*area*.5*span/r);\n"
            // Two Gauss nodes avoid a single shadow decision at the emitter
            // centre and sample both sides of a lamp housing.
            "        // The active-light mask already rejects dim sources (peak below 12).\n"
            "        // Refine visibility only inside the narrow core of compact emitters.\n"
            "        // Blend fixed rules only in the transition band. Angular nodes never\n"
            "        // travel across occluders as the camera moves through the blend.\n"
            "        float core=(1.-smoothstep(1.35*1.35,1.95*1.95,r2))*(1.-smoothstep(.18,.32,area));\n"
            "        core*=1.-smoothstep(.085*.085,.128*.128,r2/max(.001,dot(q,q)));\n"
            "        const float nodes[6]=float[6](.033765243,.169395307,.380690407,.619309593,.830604693,.966234757);\n"
            "        const float weights[6]=float[6](.171324492,.360761573,.467913935,.467913935,.360761573,.171324492);\n"
            "        int first=core>=1.?2:0;\n"
            "        int last=core>0.?8:2;\n"
            "        for(int tap=first;tap<last;tap++){\n"
            "            int k=max(0,tap-2);\n"
            "            float weight=tap<2?1.-core:core*weights[k];\n"
            "            float node=tap<2?(tap==0?.211324865:.788675135):nodes[k];\n"
            "            float angle=interval.x+span*node;\n"
            "            float sampleT=clamp(t+r*tan(angle),0.,lengthToSurface);\n"
            "            vec3 delta=q-sampleT*D;\n"
            "            float cosine=abs(dot(norm,delta))*inversesqrt(max(1.e-14,dot(norm,norm)*dot(delta,delta)));\n"
            "            vec3 w=scale*(cosine*(1.-smoothstep(1.,16.,dot(delta,delta))));\n"
            "            float d=length(delta);\n"
            "            if(d<.025||max(w.r,max(w.g,w.b))<.005)continue;\n"
            "            uint tri;float distanceHit,vis;\n"
            "            trace(pc.eye.xyz+sampleT*D,delta/d,max(.012,d-.02),true,tri,distanceHit,vis);\n"
            "            sum+=w*vis*weight;\n"
            "        }\n"
            "       }\n"
            "      }\n"
            "    }\n"
            "    return sum*.00035;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 size=textureSize(surface,0);\n"
            "    vec2 uv=gl_FragCoord.xy/ceil(vec2(size)*.25);\n"
            "    float z=texelFetch(surface,ivec2(uv*vec2(size)),0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "    vec3 q=h.xyz-h.w*pc.eye.xyz;\n"
            "    vec3 D=normalize(q),L=normalize(pc.sun.xyz);\n"
            "    float end=z>0.?min(1400.,length(q)/max(1e-8,h.w)):1400.;\n"
            "    vec2 cfg=texelFetch(weather,ivec2(0),0).yz;\n"
            "    float seed=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n"
            "    float integral=0.;\n"
            "    if(end>1.&&L.y>0.){\n"
            // Sample the nearby canopy densely, then follow the view to the
            // cloud base. Stop at solid geometry and never march through sky.
            "        float nearEnd=min(end,160.);\n"
            "        float farEnd=min(end,max(160.,(cloudBase-pc.eye.y)/max(.01,D.y)));\n"
            "        float rate=.00125+max(0.,D.y)*.001,trans=1.;\n"
            "        for(int i=0;i<14;i++){\n"
            "            if(i>=8&&farEnd<=nearEnd)break;\n"
            "            vec2 sampleAir=airStep(i,seed,nearEnd,farEnd,rate,trans);\n"
            "            float t=sampleAir.x;\n"
            "            vec3 P=pc.eye.xyz+D*t;\n"
            "            float vis=sunlit(P,L);\n"
            "            if(vis>0.)integral+=vis*cloudLight(P,L,cfg,6)*sampleAir.y;\n"
            "        }\n"
            "    }\n"
            "    float g=.58, phase=(1.-g*g)/pow(max(.01,1.+g*g-2.*g*dot(D,L)),1.5);\n"
            "    vec3 beam=pc.dims.rgb*(phase*.000024*integral);\n"
            "    color=vec4((beam+localAir(D,end))*pc.opts.y,end);\n"
            "}\n"
            ;
    }
    if (!strcmp(name, "world_beam_view.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D surface;\n"
            "layout(binding=1) uniform sampler2D beams;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "// Quadratic B-spline weights vanish smoothly at the 3-tap boundary.\n"
            "float airSpline(float d){\n"
            "    float a=abs(d),r=max(0.,1.5-a);\n"
            "    return a<.5?.75-a*a:.5*r*r;\n"
            "}\n"
            "float airWeight(vec2 d,float depth,float target){\n"
            "    // Compact support prevents normalization from resurrecting an\n"
            "    // unrelated background ray behind a thin foreground silhouette.\n"
            "    float gap=abs(depth-target);\n"
            "    float gate=1.-smoothstep(0.,.16+.12*min(depth,target),gap);\n"
            "    return airSpline(d.x)*airSpline(d.y)*gate;\n"
            "}\n"
            "void main(){\n"
            "    vec2 uv=gl_FragCoord.xy/vec2(textureSize(surface,0));\n"
            "    float z=texelFetch(surface,ivec2(gl_FragCoord.xy),0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "    float end=z>0.?min(1400.,length(h.xyz-h.w*pc.eye.xyz)/max(1e-8,h.w)):1400.;\n"
            "    ivec2 size=textureSize(beams,0);\n"
            "    vec2 st=uv*vec2(size)-.5;\n"
            "    vec4 sum=vec4(0);\n"
            "    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){\n"
            "        ivec2 p=ivec2(round(st))+ivec2(x,y);\n"
            "        vec4 tap=texelFetch(beams,clamp(p,ivec2(0),size-1),0);\n"
            "        vec2 d=vec2(p)-st;\n"
            "        float w=airWeight(d,tap.a,end);\n"
            "        sum+=vec4(tap.rgb,1.)*w;\n"
            "    }\n"
            "    color=vec4(sum.rgb/max(sum.a,.0125),0.);\n"
            "}\n"
            ;
    }
    if (!strcmp(name, "world_dome.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D surface;\n"
            "layout(binding=1) uniform sampler2D scattered;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "layout(binding=2) uniform sampler2D weather;\n"
            "layout(binding=3) uniform sampler2D resolvedSky;\n"
            WORLD_SKY_GLSL
            WORLD_CLOUD_VIEW
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    if(z<=0.&&pc.eye.w>0.){color=vec4(texelFetch(resolvedSky,p,0).rgb,1.);return;}\n"
            "    vec2 jitter=pc.eye.w<0.?pc.opts.zw:vec2(0);\n"
            "    vec2 uv=(gl_FragCoord.xy-jitter)/vec2(textureSize(surface,0));\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),0.,1.);\n"
            "    vec3 D=normalize(h.xyz-h.w*pc.eye.xyz);\n"
            "    vec3 L=normalize(pc.sun.xyz);\n"
            "    if(z>0.){\n"
            "        if(pc.opts.y<=0.||(int(pc.dims.w)&1)==0)discard;\n"
            "        vec4 hit=h+pc.invVP[2]*z;\n"
            "        if(hit.w<=0.)discard;\n"
            "        vec3 delta=hit.xyz/hit.w-pc.eye.xyz;\n"
            "        float opacity=airOpacity(pc.opts.y,0.,D.y,length(delta),0.);\n"
            "        if(opacity<=0.)discard;\n"
            "        vec3 sky=airHorizon(D,L);\n"
            "        color=vec4(sky,opacity);return;\n"
            "    }\n"
            "    float r=pc.opts.x;\n"
            "    vec3 radiance=(int(pc.dims.w)&1)==0?vec3(0):airLight(D,L);\n"
            "    if(D.y>0.&&dot(D,L)>1.-.5*r*r)radiance+=pc.dims.rgb/(3.14159265*r*r);\n"
            "    color=vec4(cloudSky(pc.eye.xyz,D,L,pc.dims.rgb,radiance,texelFetch(weather,ivec2(0),0).yz,28),1.);\n"
            "}\n";
    }
    if (!strcmp(name, "sea_original.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D surface;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D scattered;\n"
            "layout(binding=3) uniform sampler2D weather;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_PROXY_DEPTH\n"
            "#define WORLD_IGNORE_WATER\n"
            "#define WORLD_RETAINED_BANKS\n"
            WORLD_QUERY
            "layout(binding=4) uniform sampler2D emitters;\n"
            "#define WORLD_LIGHT_COUNT (int(pc.dims.w)>>3)\n"
            WORLD_BRDF_GLSL
            WORLD_SKY_GLSL
            WORLD_CLOUD_VIEW
            "const float eta=1./1.333;\n"
            "const float pi=3.14159265;\n"
            "vec3 positionAt(ivec2 p){\n"
            "    ivec2 size=textureSize(surface,0);\n"
            "    p=clamp(p,ivec2(0),size-1);\n"
            "    vec2 uv=(vec2(p)+.5)/vec2(size);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "    return h.xyz/max(1e-8,h.w);\n"
            "}\n"
            "float dielectric(float c){\n"
            "    float t=sqrt(1.-eta*eta*(1.-c*c));\n"
            "    float rs=(eta*c-t)/(eta*c+t),rp=(c-eta*t)/(c+eta*t);\n"
            "    return .5*(rs*rs+rp*rp);\n"
            "}\n"
            "vec3 sky(vec3 D,vec3 L){\n"
            "    if((int(pc.dims.w)&1)==0||D.y<=0.)return vec3(0);\n"
            "    return airLight(D,L);\n"
            "}\n"
            "// The same filtered surface drives reflection, refraction and focusing.\n"
            "// The slope derivative is the Hessian of the wave height in world metres.\n"
            "vec2 waveSlope(vec2 P,vec2 dx,vec2 dy,float time,out mat2 curvature){\n"
            "    vec2 slope=vec2(0),dir=vec2(.8,.6);\n"
            "    curvature=mat2(0.);\n"
            "    // Interleave independent wave directions at half the former\n"
            "    // logarithmic spacing. A small phase detune keeps the crests\n"
            "    // from locking into a repeating diamond pattern in shallow water.\n"
            "    float k=.62;\n"
            "    for(int j=0;j<24;j++){\n"
            "        vec2 K=dir*k;\n"
            "        vec2 w=vec2(dot(K,dx),dot(K,dy));\n"
            "        float amp=exp(-dot(w,w)*.125)*(.01768/(1.+.045*float(j)));\n"
            "        // Bend the shorter crests with a travelling transverse phase.\n"
            "        // Its first and second spatial derivatives enter both normals\n"
            "        // and the footprint so focusing follows the visible ripples.\n"
            "        vec2 side=vec2(-dir.y,dir.x);\n"
            "        float w0=sqrt(9.81*k);\n"
            "        float crossPhase=dot(side,P)*(.23*k)-.32*w0*time;\n"
            "        float bend=smoothstep(.8,6.,k)*1.8;\n"
            "        float phase=dot(K,P)-w0*time+float(j*j)*.736+bend*sin(crossPhase);\n"
            "        vec2 grad=dir+side*(.23*bend*cos(crossPhase));\n"
            "        slope+=grad*cos(phase)*amp;\n"
            "        curvature-=outerProduct(grad,grad)*(sin(phase)*amp*k);\n"
            "        curvature-=outerProduct(side,side)*(.23*.23*bend*sin(crossPhase)*cos(phase)*amp*k);\n"
            "        dir=mat2(-.269601,.962972,-.962972,-.269601)*dir;\n"
            "        k*=1.23693;\n"
            "    }\n"
            "    return slope;\n"
            "}\n"
            "// Linearize Snell refraction around a horizontal interface. A ray bundle\n"
            "// at depth h covers the surface area times det(I + h*A*curvature).\n"
            "// Estimate the entry point once, then soften poorly resolved folds.\n"
            "float waveFocus(vec2 entry,vec3 sunDir,float depth,float footprint,float time){\n"
            "    float fade=smoothstep(.04,.28,depth)*(1.-smoothstep(3.,7.,depth))\n"
            "              *smoothstep(.09,.32,sunDir.y)*(1.-smoothstep(.09,.28,footprint));\n"
            "    if(fade<=0.)return 1.;\n"
            "    float ct=sqrt(1.-eta*eta*(1.-sunDir.y*sunDir.y));\n"
            "    vec2 r=sunDir.xz*(eta/ct);\n"
            "    mat2 shift=(mat2(1.)+outerProduct(r,r))*(depth*(1.-eta*sunDir.y/ct));\n"
            "    float sigma=sqrt(footprint*footprint+.0009+.0004*depth*depth);\n"
            "    vec2 dx=vec2(sigma,0),dy=dx.yx;\n"
            "    mat2 curvature;\n"
            "    vec2 slope=waveSlope(entry,dx,dy,time,curvature);\n"
            "    waveSlope(entry-shift*slope,dx,dy,time,curvature);\n"
            "    float area=abs(determinant(mat2(1.)+shift*curvature));\n"
            "    return mix(1.,clamp(1.04/sqrt(area*area+.08),.45,2.4),.75*fade);\n"
            "}\n"
            "// Jacobi-Anger expansion of sin(phase+beta*sin(crossPhase)).\n"
            "// The nth sideband has wave vector k*(dir+.23*n*side).\n"
            "// Filter each component in the actual screen-space footprint.\n"
            "// At beta <= 1.8, orders beyond four carry < .009% of slope energy.\n"
            "vec4 seaTransfer(vec4 a,vec4 b){\n"
            "    return exp(-.125*(a*a+b*b))*(1.-smoothstep(vec4(.72*pi),vec4(pi),max(abs(a),abs(b))));\n"
            "}\n"
            "vec2 bandSlope(vec2 P,vec2 dx,vec2 dy,float time){\n"
            "    const float center[24]=float[24](1.7680000000e-02,1.6918660287e-02,1.6220107610e-02,1.5574357013e-02,1.4960473783e-02,1.4325411079e-02,1.3545719591e-02,1.2382443678e-02,1.0504801316e-02,7.7805461107e-03,4.9598180117e-03,4.0207088610e-03,3.9032206151e-03,3.7924036260e-03,3.6877053664e-03,3.5886326849e-03,3.4947440391e-03,3.4056429163e-03,3.3209722360e-03,3.2404095672e-03,3.1636630249e-03,3.0904677364e-03,3.0205827876e-03,2.9537885736e-03);\n"
            "    const vec4 bands[24]=vec4[24](vec4(0.0000000000e+00,0.0000000000e+00,0.0000000000e+00,0.0000000000e+00),vec4(0.0000000000e+00,0.0000000000e+00,0.0000000000e+00,0.0000000000e+00),vec4(3.5081710702e-05,3.7938234946e-08,2.7351556902e-11,1.4789319061e-14),vec4(2.0641099261e-04,1.3677291323e-06,6.0418474734e-09,2.0016960779e-11),vec4(5.8128394349e-04,1.1287114029e-05,1.4609375926e-07,1.4181424365e-09),vec4(1.2406296293e-03,5.3587705895e-05,1.5421514146e-06,3.3276853102e-08),vec4(2.2632440800e-03,1.8734417772e-04,1.0314978005e-05,4.2556213299e-07),vec4(3.6659031251e-03,5.2761813759e-04,5.0279511823e-05,3.5837928807e-06),vec4(5.2711973867e-03,1.2262500958e-03,1.8684254734e-04,2.1204344628e-05),vec4(6.5782842907e-03,2.3134488522e-03,5.2142135554e-04,8.6823454609e-05),vec4(7.0333817497e-03,3.3895077158e-03,1.0139857850e-03,2.2159910441e-04),vec4(6.8770700379e-03,3.6204800699e-03,1.1684412287e-03,2.7432402559e-04),vec4(6.6761166926e-03,3.5146868211e-03,1.1342984655e-03,2.6630806381e-04),vec4(6.4865739474e-03,3.4149007600e-03,1.1020944081e-03,2.5874726704e-04),vec4(6.3074967525e-03,3.3206243586e-03,1.0716684889e-03,2.5160393758e-04),vec4(6.1380416159e-03,3.2314135550e-03,1.0428773951e-03,2.4484442881e-04),vec4(5.9774533178e-03,3.1468707585e-03,1.0155928121e-03,2.3843861527e-04),vec4(5.8250536581e-03,3.0666389261e-03,9.8969951096e-04,2.3235944377e-04),vec4(5.6802318821e-03,2.9903965219e-03,9.6509372201e-04,2.2658255153e-04),vec4(5.5424364995e-03,2.9178532100e-03,9.4168174493e-04,2.2108593976e-04),vec4(5.4111682666e-03,2.8487461603e-03,9.1937875623e-04,2.1584969382e-04),vec4(5.2859741422e-03,2.7828368661e-03,8.9810778244e-04,2.1085574204e-04),vec4(5.1664420636e-03,2.7199083942e-03,8.7779881248e-04,2.0608764737e-04),vec4(5.0521964160e-03,2.6597629998e-03,8.5838802793e-04,2.0153042666e-04));\n"
            "    vec2 dir=vec2(.8,.6),slope=vec2(0);\n"
            "    float k=.62;\n"
            "    // Lower bound on the shortest singular value of the projected footprint.\n"
            "    // Once even this frequency lies outside the square passband all later\n"
            "    // carriers and sidebands must be outside too.\n"
            "    float minor=abs(dx.x*dy.y-dx.y*dy.x)*inversesqrt(max(1e-14,dot(dx,dx)+dot(dy,dy)));\n"
            "    const vec4 shift=vec4(.23,.46,.69,.92);\n"
            "    for(int j=0;j<24;j++){\n"
            "        if(k*minor>1.414214*pi)break;\n"
            "        vec2 side=vec2(-dir.y,dir.x);\n"
            "        vec2 base=k*vec2(dot(dir,dx),dot(dir,dy));\n"
            "        vec2 crossK=k*vec2(dot(side,dx),dot(side,dy));\n"
            "        float w0=sqrt(9.81*k);\n"
            "        float phase=dot(dir*k,P)-w0*time+float(j*j)*.736;\n"
            "        float C=cos(phase);\n"
            "        slope+=dir*(C*center[j]*exp(-.125*dot(base,base))*(1.-smoothstep(.72*pi,pi,max(abs(base.x),abs(base.y)))));\n"
            "        if(j>=2){\n"
            "            float phi=dot(side,P)*(.23*k)-.32*w0*time;\n"
            "            float S=sin(phase),c=cos(phi),s=sin(phi);\n"
            "            float c2=2.*c*c-1.,s2=2.*s*c;\n"
            "            vec4 cp=vec4(c,c2,c*c2-s*s2,2.*c2*c2-1.);\n"
            "            vec4 sp=vec4(s,s2,c*s2+s*c2,2.*s2*c2);\n"
            "            vec4 plus=(C*cp-S*sp)*bands[j]*seaTransfer(base.x+shift*crossK.x,base.y+shift*crossK.y);\n"
            "            vec4 minus=(C*cp+S*sp)*bands[j]*vec4(-1.,1.,-1.,1.)*seaTransfer(base.x-shift*crossK.x,base.y-shift*crossK.y);\n"
            "            slope+=dir*dot(plus+minus,vec4(1))+side*dot(plus-minus,shift);\n"
            "        }\n"
            "        dir=mat2(-.269601,.962972,-.962972,-.269601)*dir;\n"
            "        k*=1.23693;\n"
            "    }\n"
            "    return slope;\n"
            "}\n"
            "vec3 waterNormal(vec2 P,vec2 dx,vec2 dy,vec3 V){\n"
            "    vec3 up=vec3(0,1,0);\n"
            "    if((int(pc.dims.w)&2)==0)return up;\n"
            "    mat2 unused;\n"
            "    float footprint=sqrt(max(dot(dx,dx),dot(dy,dy)));\n"
            "    float fade=smoothstep(85.,150.,distance(pc.eye.xz,P))*smoothstep(.28,.80,footprint);\n"
            "    vec2 slope=vec2(0);\n"
            "    if(fade<1.)slope=waveSlope(P,dx,dy,pc.opts.y,unused);\n"
            "    if(fade>0.)slope=mix(slope,bandSlope(P,dx,dy,pc.opts.y),fade);\n"
            "    // A flat depth mesh cannot represent self-masking at grazing angles.\n"
            "    float limit=max(1.,dot(slope,V.xz)/(.45*V.y));\n"
            "    return normalize(vec3(-slope.x,limit,-slope.y));\n"
            "}\n"
            "// The fractional flag selects the comparison draw without diffuse sky.\n"
            "bool waterSky(){return (int(pc.dims.w)&1)!=0&&fract(pc.dims.w)<.5;}\n"
            "vec3 skySample(vec3 P,vec3 D,vec3 L){\n"
            "    return cloudSky(P,D,L,pc.dims.rgb,sky(D,L),texelFetch(weather,ivec2(0),0).yz,8);\n"
            "}\n"
            "// Integrate a delta reflection against finite light sources. Under the\n"
            "// same normalization as sphereSample, irradiance E on an aligned plane\n"
            "// is pi * sin(theta)^2 * radiance. A point has no visible solid angle.\n"
            "vec3 reflectedSources(vec3 P,vec3 D,float distanceToHit){\n"
            "    float radius=texelFetch(weather,ivec2(2,0),0).z;\n"
            "    vec3 sum=vec3(0);\n"
            "    if(!(radius>0.))return sum;\n"
            "    for(int i=0;i<WORLD_LIGHT_COUNT;i++){\n"
            "        vec4 pt=texelFetch(emitters,ivec2(0,i),0);\n"
            "        if(pt.w<0.){\n"
            "            vec3 hi=texelFetch(emitters,ivec2(1,i),0).xyz;\n"
            "            if(any(lessThan(P,pt.xyz))||any(greaterThan(P,hi)))i=int(-pt.w)-1;\n"
            "            continue;\n"
            "        }\n"
            "        vec3 delta=pt.xyz-P;\n"
            "        float d2=dot(delta,delta);\n"
            "        if(d2>=pt.w*pt.w||d2<.0004)continue;\n"
            "        float projected=dot(delta,D), r2=min(.9801*d2,radius*radius);\n"
            "        vec3 off=delta-projected*D;\n"
            "        float h=r2-dot(off,off);\n"
            "        if(projected<=0.||h<=0.||projected-sqrt(h)>=distanceToHit)continue;\n"
            "        vec4 power=texelFetch(emitters,ivec2(1,i),0);\n"
            "        float falloff=power.w>0.?min(1.,power.w*power.w/d2):1./d2;\n"
            "        sum+=power.rgb*((1.-sqrt(d2)/pt.w)*falloff*d2/(pi*r2));\n"
            "    }\n"
            "    return sum;\n"
            "}\n"
            "vec3 mirror(vec3 P,vec3 D,vec3 L,out bool hit){\n"
            "    uint i;float t,vis;\n"
            "    hit=trace(P,D,3000.,false,i,t,vis);\n"
            "    vec3 sources=reflectedSources(P,D,hit?t:3000.);\n"
            "    if(!hit){\n"
            "        float r=pc.opts.x;\n"
            "        vec3 disk=dot(D,L)>1.-.5*r*r?pc.dims.rgb/(pi*r*r):vec3(0);\n"
            "        return cloudSky(P,D,L,pc.dims.rgb,sky(D,L)+disk,texelFetch(weather,ivec2(0),0).yz,16)+sources;\n"
            "    }\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 N=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "    if(dot(N,D)>0.)N=-N;\n"
            "    vec3 point=P+t*D+.008*N;\n"
            "    float nl=max(0.,dot(N,L));\n"
            "    vec3 result=vec3(0);\n"
            "    vec3 albedo=unpackUnorm4x8(mesh.v[i].w).rgb;\n"
            "    if(nl>0.)result=albedo*pc.dims.rgb*(nl*sunlit(point,L)*cloudShadow(point,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            "    // One deterministic direction within the visible sky hemisphere.\n"
            "    // The projected sky fraction for a diffuse plane is (1+N.y)/2.\n"
            "    if(waterSky()&&N.y>-.999){\n"
            "        vec3 wi=normalize(N+vec3(0,1,0));\n"
            "        float w=.5*(1.+N.y)*sunlit(point,wi);\n"
            "        if(w>0.)result+=albedo*skySample(point,wi,L)*w;\n"
            "    }\n"
            "    uint seed=i;\n"
            "    result+=localLight(point,N,albedo,-D,vec3(0),0.,0.,seed);\n"
            "    if((int(pc.dims.w)&4)!=0&&(mesh.v[i].w>>24)==254u){\n"
            "        uvec4 parts=uvec4(max(vec4(0.),texelFetch(weather,ivec2(1,0),0)));\n"
            "        uvec2 addr=parts.xz|(parts.yw<<16);\n"
            "        uint g=(mesh.v[i+2].w&0x800000u)!=0u?0u:hitGlow(mesh,i,addr);\n"
            "        result+=vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
            "    }\n"
            "    if((int(pc.dims.w)&1)!=0){\n"
            "        float fog=reflectedHaze(P-pc.eye.xyz,D,t);\n"
            "        if(fog>0.)result=mix(result,airHorizon(D,L),fog);\n"
            "    }\n"
            "    return result+sources;\n"
            "}\n"
            "// Integrate a single incident direction through a homogeneous water column.\n"
            "// The refracted view ray and its first bottom hit are shared by both sources.\n"
            "vec3 waterColumn(vec3 P,vec3 D,vec3 N,vec3 wi,vec3 irradiance,float d,vec3 n,vec3 rho,float footprint){\n"
            "    float above=dot(wi,N);\n"
            "    if(above<=0.)return vec3(0.);\n"
            "    vec3 S=-refract(-wi,N,eta);\n"
            "    float below=dot(S,N);\n"
            "    vec3 incident=irradiance*((1.-dielectric(above))*above/below);\n"
            "    vec3 sigmaS=vec3(.012,.025,.032);\n"
            "    vec3 sigma=vec3(.38,.09,.055)+sigmaS;\n"
            "    vec3 k=sigma*(1.+abs(dot(N,D))/below);\n"
            "    vec3 T=exp(-d*k);\n"
            "    float t=min(.5*d,1./k.y);\n"
            "    vec3 sampleP=P+t*D;\n"
            "    float lengthToAir=-t*dot(N,D)/below;\n"
            "    uint i_dummy;float d_dummy;float transmission=1.;\n"
            "    if(lengthToAir>.008)trace(sampleP,S,lengthToAir,true,i_dummy,d_dummy,transmission);\n"
            "    float visibility=transmission*sunlit(sampleP+S*lengthToAir+.005*N,wi);\n"
            "    vec3 result=incident*(1.-T)*sigmaS/k*(visibility/(4.*pi));\n"
            "    float nl=dot(n,S);\n"
            "    if(nl>0.){\n"
            "        vec3 bottom=P+d*D+.006*n;\n"
            "        float path=-d*dot(N,D)/below;\n"
            "        float v=1.;\n"
            "        if(path>.008)trace(bottom,S,path,true,i_dummy,d_dummy,v);\n"
            "        vec3 entry=bottom+S*path;\n"
            "        float focus=1.;\n"
            "        if(footprint>=0.&&(int(pc.dims.w)&2)!=0&&fract(pc.dims.w*2.)>.25)\n"
            "            focus=waveFocus(entry.xz,wi,path*below,footprint,pc.opts.y);\n"
            "        result+=T*incident*rho*(focus*v*nl*sunlit(entry+.005*N,wi)/pi);\n"
            "    }\n"
            "    return result;\n"
            "}\n"
            "vec3 submerged(vec3 P,vec3 D,vec3 N,vec3 L,float footprint,out float shelf,out vec2 bottom){\n"
            "    uint i;float d,vis;\n"
            "    vec3 n=vec3(0),rho=vec3(0);\n"
            "// Water is excluded from trace(). Start just above the interface\n"
            "// along the same ray so the 3 mm query minimum cannot skip wet sand.\n"
            "    const float lead=.012;\n"
            "    if(trace(P-lead*D,D,150.+lead,false,i,d,vis)){\n"
            "        d=max(0.,d-lead);\n"
            "        Mesh mesh=Mesh(WORLD_MESH);\n"
            "        vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "        n=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "        if(dot(n,D)>0.)n=-n;\n"
            "        rho=unpackUnorm4x8(mesh.v[i].w).rgb;\n"
            "    }else d=150.;\n"
            "    vec3 direct=pc.dims.rgb*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz);\n"
            "    // Estimate vertical depth from the hit plane, independent of view slant.\n"
            "    // Reject steep walls and nearly level surfaces (pools and flat props).\n"
            "    bottom=vec2(d,n.y);\n"
            "    shelf=10.;\n"
            "    if(n.y>.72 && n.y<.99995)shelf=max(0.,-d*dot(n,D)/n.y);\n"
            "    vec3 result=waterColumn(P,D,N,L,direct,d,n,rho,footprint);\n"
            "    // Cosine-weighted one-point quadrature for the diffuse sky irradiance.\n"
            "    if(waterSky())result+=waterColumn(P,D,N,N,pi*skySample(P,N,L),d,n,rho,-1.);\n"
            "    return result;\n"
            "}\n"
            WORLD_CAPTURED_WATER
            "vec3 foamLight(vec3 P,vec3 N,vec3 L){\n"
            "    vec3 pt=P+.015*N;\n"
            "    vec3 incident=pc.dims.rgb*(max(dot(N,L),0.)*sunlit(pt,L)*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            // Sample the same cloudy sky as the water column. Keep the
            // overhead scattering term for aerated water on vertical faces.
            "    vec3 overhead=vec3(0);\n"
            "    if(waterSky()){\n"
            "        vec3 up=vec3(0,1,0);\n"
            "        vec3 skyDir=normalize(N+up);\n"
            "        float w=.5*(1.+N.y)*sunlit(pt,skyDir);\n"
            "        if(w>0.)incident+=skySample(pt,skyDir,L)*w;\n"
            "        float visible=sunlit(pt,up);\n"
            "        if(visible>0.)overhead=skySample(pt,up,L)*visible;\n"
            "    }\n"
            // Advect density downwards and suppress subpixel streaks at range.
            "    float footprint=distance(P,pc.eye.xyz)/float(textureSize(surface,0).y);\n"
            "    vec3 q=vec3(P.x,P.y+pc.opts.y*6.,P.z)*vec3(.8,.12,.8);\n"
            "    float coarse=cloudNoise(q);\n"
            "    float fine=cloudNoise(q*3.1+vec3(0,pc.opts.y*.25,0));\n"
            "    float density=mix(coarse,fine,.35*(1.-smoothstep(.1,.45,footprint)));\n"
            "    float foam=mix(.5,smoothstep(.22,.74,density),1.-smoothstep(.4,1.4,footprint));\n"
            "    return mix(vec3(.18,.4,.52),vec3(.82,.94,.98),foam)*mix(incident,overhead,.4);\n"
            "}\n"
            "// Only a candidate bank requests a short normal-to-water depth ray.\n"
            "// Refracted triangle normals are not a stable shoreline coordinate.\n"
            "// Integer lattice addressing makes adjacent cells share exact corners,\n"
            "// even far from the origin. Keep the 24 most significant bits.\n"
            "vec4 shoreCorners(uint cell){\n"
            "    const uint X=0x9e3779b9u,Y=0x68bc21ebu;\n"
            "    uvec4 h=cell+uvec4(0u,X,Y,X+Y);\n"
            "    h=(h^(h>>16))*0x7feb352du;\n"
            "    h=(h^(h>>15))*0x846ca68bu;\n"
            "    return vec4((h^(h>>16))>>8)*(1./16777216.);\n"
            "}\n"
            "float shoreNoise(vec3 p){\n"
            "    uvec3 i=uvec3(ivec3(floor(p)));\n"
            "    const uint Z=0x02e5be93u;\n"
            "    uint cell=i.x*0x9e3779b9u+i.y*0x68bc21ebu+i.z*Z;\n"
            "    vec3 u=fract(p);u=u*u*(3.-2.*u);\n"
            "    vec4 h=mix(shoreCorners(cell),shoreCorners(cell+Z),u.z);\n"
            "    return mix(mix(h.r,h.g,u.x),mix(h.b,h.a,u.x),u.y);\n"
            "}\n"
            "vec2 shoreWind(vec2 xz){return mat2(.8,.6,-.6,.8)*xz;}\n"
            "float shoreSet(vec2 q,float t){return shoreNoise(vec3(q*.68,.095*t));}\n"
            "float shorePhase(float wash,float t){return fract(t*.245+.62*wash);}\n"
            "float breakerCover(vec3 P,vec2 bed,float footprint,out float damp){damp=0.;\n"
            "    if(footprint>=.24)return 0.;\n"
            "    const vec3 up=vec3(0,1,0);\n"
            "    uint id;float dist,visibility;\n"
            "    float contact=(1.-smoothstep(.015,.095,bed.x))*(1.-smoothstep(.3,.72,bed.y));\n"
            "    // An oblique refracted ray can pass beside a shallow lip.\n"
            "    // Probe vertically before any noise work, even over a drop-off.\n"
            "    bool bankHit=trace(P+.012*up,-up,.466,false,id,dist,visibility);\n"
            "    if(!bankHit && contact<=0.)return 0.;\n"
            "    float t=pc.opts.y;\n"
            "    vec2 q=shoreWind(P.xz);\n"
            "    float wash=shoreSet(q,t);\n"
            "    float eddy=shoreNoise(vec3(q*3.1+vec2(.10*t,1.35*wash),.47*t));\n"
            "    float activity=smoothstep(.32,.61,.77*wash+.23*eddy);\n"
            "    float reach=1.-smoothstep(.095,.24,footprint);\n"
            "    float wall=.24*contact*activity*reach;\n"
            "    if(!bankHit)return wall;\n"
            "    float h=max(dist-.012,0.);\n"
            "    if(h>=.45)return wall;\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    vec3 a=uintBitsToFloat(mesh.v[id].xyz);\n"
            "    vec3 fn=cross(uintBitsToFloat(mesh.v[id+1].xyz)-a,uintBitsToFloat(mesh.v[id+2].xyz)-a);\n"
            "    float ny=abs(fn.y)*inversesqrt(max(dot(fn,fn),1e-20));\n"
            "    // Keep prop tops and nearly vertical walls out of the breaking wave.\n"
            "    float slope=smoothstep(.40,.70,ny)*(1.-smoothstep(.9995,.99998,ny));\n"
            "    if(slope<=0.)return wall;\n"
            "    float phase=shorePhase(wash,t);\n"
            "    float front=.274-.293*phase+.181*(eddy-.5);\n"
            "    float spread=min(.070,footprint*.48);\n"
            "    float x=h-front;\n"
            "    float crest=1.-smoothstep(.007,.062+spread,abs(x));\n"
            "    float tail=smoothstep(-.02,.04,x)*(1.-smoothstep(.06,.19,x));\n"
            "    float detail=1.-smoothstep(.018,.070,footprint);\n"
            "    vec2 spun=mat2(.28,.96,-.96,.28)*q;\n"
            "    float curl=eddy,grain=eddy;\n"
            "    if(detail>0.){\n"
            "        curl=mix(eddy,shoreNoise(vec3(spun*5.45+vec2(.73*wash,1.47*eddy),.38*t)),detail);\n"
            "        grain=mix(eddy,shoreNoise(vec3(q*11.3+vec2(2.5*curl-.94*eddy,1.8*eddy+wash),.57*t)),detail);\n"
            "    }\n"
            "    float fine=1.-smoothstep(.007,.021,footprint);\n"
            "    float bubbles=grain;\n"
            "    if(fine>0.)bubbles=mix(grain,shoreNoise(vec3(spun*27.+vec2(1.7*grain,.86*eddy),.59*t)),fine);\n"
            "    float fray=mix(grain,bubbles,.25);\n"
            "    float set=shoreNoise(vec3(q*1.48+23.,t*.38));\n"
            "    float openPatch=smoothstep(.32,.68,.44*set+.31*eddy+.25*curl);\n"
            "    float holes=smoothstep(.15,.55,mix(curl,fray,.74));\n"
            "    float lace=1.-smoothstep(.020,.127+.030*(1.-detail),abs(mix(curl,fray,.83)-.53));\n"
            "    float lobe=smoothstep(.22,.56,.41*wash+.35*eddy+.24*curl)*smoothstep(.14,.49,set);\n"
            "    float broken=smoothstep(.00,.14,phase)*(1.-smoothstep(.80,1.,phase))*crest*(.015+.985*lobe)*(.19+.81*holes)*(.84+.16*smoothstep(.18,.67,bubbles));\n"
            "    float froth=.67*tail*lace*(.12+.88*activity)*smoothstep(.00,.14,phase)*(1.-smoothstep(.84,1.,phase))+.18*(1.-smoothstep(.0,.13,h))*holes*activity;\n"
            "    float swash=1.-smoothstep(.0,.178,h);\n"
            "    // Previous foamy wash recedes toward the next advancing crest.\n"
            "    float back=1.-smoothstep(.025,.155,abs(h-.020-.104*phase+.065*(grain-.5)));\n"
            "    float dissipate=smoothstep(0.,.20,phase)*(1.-smoothstep(.68,1.,phase));\n"
            "    froth+=.48*back*dissipate*lace*(.18+.82*activity);\n"
            "    froth+=.25*swash*lace*(.20+.80*holes);\n"
            "    // The top of the wet bed loses diffuse return as it does above the waterline.\n"
            "    // Preserve Fresnel reflection of sky and lamps at the interface.\n"
            "    damp=(.38+.17*wash)*(1.-smoothstep(.015,.245,h))*slope*reach;\n"
            "    float breakup=(1.-smoothstep(.36,.45,h))*smoothstep(.001,.025+.5*spread,h);\n"
            "    return max(wall,clamp((broken+froth*(.26+.74*openPatch))*slope*reach*breakup,0.,.94));\n"
            "}\n"
            "vec3 breakerLight(vec3 P,vec3 L){\n"
            "    vec3 up=vec3(0,1,0),pt=P+.015*up;\n"
            "    vec3 light=pc.dims.rgb*(max(L.y,0.)*sunlit(pt,L)*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            "    if(waterSky()){\n"
            "        float visible=sunlit(pt,up);\n"
            "        if(visible>0.)light+=visible*skySample(pt,up,L);\n"
            "    }\n"
            "    return vec3(.90,.95,.97)*light;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    float dz=z-texelFetch(dep,p,0).r;if(!(dz>0.))discard;\n"
            "    vec3 P=positionAt(p);\n"
            "    ivec2 x=ivec2(1,0),y=ivec2(0,1);\n"
            "    vec3 a=P-positionAt(p-x),b=positionAt(p+x)-P;\n"
            "    vec3 c=P-positionAt(p-y),d=positionAt(p+y)-P;\n"
            "    vec3 g=cross(dot(a,a)<dot(b,b)?a:b,dot(c,c)<dot(d,d)?c:d);\n"
            "    vec3 N=vec3(0,1,0);\n"
            "    vec3 V=normalize(pc.eye.xyz-P),L=normalize(pc.sun.xyz);\n"
            "    float nv=dot(N,V);\n"
            "    float bankFirst=texelFetch(weather,ivec2(3,0),0).x;\n"
            "    if(bankFirst>0.)retainedStart=3u*uint(bankFirst);\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            // At a shoreline the water and terrain may differ by just one
            // reversed depth step. Confirm the triangle instead of dropping
            // those samples or treating a discontinuity as a waterfall.
            "    if(dz<=1e-7||nv<=0.||!(g.y*g.y>.96*dot(g,g))){\n"
            "        vec3 face;\n"
            "        if(!capturedWater(P,V,face))discard;\n"
            "        if(face.y*face.y<=.96){color=vec4(foamLight(P,face,L),1.);return;}\n"
            "        if(nv<=0.)discard;\n"
            "    }\n"
            "    vec3 H=waterNormal(P.xz,(dot(a,a)<dot(b,b)?a:b).xz,(dot(c,c)<dot(d,d)?c:d).xz,V);\n"
            "    bool hit;\n"
            "    vec3 reflected=mirror(P+.008*N,reflect(-V,H),L,hit);\n"
            "    float footprint=sqrt(max(min(dot(a,a),dot(b,b)),min(dot(c,c),dot(d,d))));\n"
            "    float shelf;vec2 bed;\n"
            "    vec3 through=submerged(P,refract(-V,H,eta),N,L,footprint,shelf,bed);\n"
            "    vec3 combined=mix(through,reflected,dielectric(clamp(dot(H,V),0.,1.)));\n"
            "    if(fract(pc.dims.w*4.)>.25 && (int(pc.dims.w)&2)!=0){\n"
            "        float damp;\n"
            "        float cover=breakerCover(P,bed,footprint,damp);\n"
            "        combined=mix(through*(1.-damp),reflected,dielectric(clamp(dot(H,V),0.,1.)));\n"
            "        if(cover>.008){\n"
            "            vec3 lit=breakerLight(P,L);\n"
            "            combined=mix(combined,lit,cover);\n"
            "        }\n"
            "    }\n"
            "    color=vec4(combined,1.);\n"
            "}\n";
    }
    if (!strcmp(name, "sea_sky.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
             \
            "float cloudRand(vec3 p){\n" \
            "    p=fract(p*vec3(.1031,.1030,.0973));\n" \
            "    p+=dot(p,p.yzx+33.33);\n" \
            "    return fract((p.x+p.y)*p.z);\n" \
            "}\n" \
            "float cloudNoise(vec3 p){\n" \
            "    vec3 i=floor(p),u=fract(p);\n" \
            "    u=u*u*(3.-2.*u);\n" \
            "    vec4 a=vec4(cloudRand(i),cloudRand(i+vec3(1,0,0)),cloudRand(i+vec3(0,1,0)),cloudRand(i+vec3(1,1,0)));\n" \
            "    i.z+=1.;\n" \
            "    vec4 b=vec4(cloudRand(i),cloudRand(i+vec3(1,0,0)),cloudRand(i+vec3(0,1,0)),cloudRand(i+vec3(1,1,0)));\n" \
            "    vec4 t=mix(a,b,u.z);\n" \
            "    return mix(mix(t.x,t.y,u.x),mix(t.z,t.w,u.x),u.y);\n" \
            "}\n" \
            "const float cloudBase=980.,cloudDepth=420.;\n" \
            "// A lattice of offset, round lobes. Radius plus jitter is below one\n" \
            "// cell so the same four neighbors suffice across cell boundaries.\n" \
            "float cloudLobes(vec2 p,float h){\n" \
            "    vec2 cell=floor(p),uv=fract(p);\n" \
            "    float field=0.;\n" \
            "    for(int i=0;i<4;i++){\n" \
            "        vec2 corner=vec2(i&1,i>>1);\n" \
            "        vec2 id=cell+corner;\n" \
            "        vec2 shift=vec2(cloudRand(vec3(id,9.)),cloudRand(vec3(id,17.)))-.5;\n" \
            "        float seed=cloudRand(vec3(id,31.));\n" \
            "        vec2 d=uv-corner-shift*.48;\n" \
            "        float dy=(h-.30-.32*seed)*1.45;\n" \
            "        float cap=max(0.,1.-(dot(d,d)+dy*dy)/(.32+.23*seed));\n" \
            "        // Round the saddle where billows meet, without inflating the\n" \
            "        // footprint at a cell boundary or lifting an empty parcel.\n" \
            "        float hi=max(field,cap),lo=min(field,cap);\n" \
            "        field=hi+.18*lo*(1.-hi)*(1.-smoothstep(0.,.34,hi-lo));\n" \
            "    }\n" \
            "    return field;\n" \
            "}\n" \
            "float cloudMass(vec3 p,vec2 cfg,float span){\n" \
            "    float h=(p.y-cloudBase)/cloudDepth;\n" \
            "    if(h<=0.||h>=1.)return 0.;\n" \
            "    vec3 q=vec3(p.x+cfg.y*6.,p.y,p.z+cfg.y*2.)/vec3(710.,580.,710.);\n" \
            "    vec3 r=vec3(.8*q.x+.6*q.z,q.y,.8*q.z-.6*q.x);\n" \
            "    // Two scales of organization leave clear lanes between cloud banks.\n" \
            "    float bank=cloudNoise(q*.33);\n" \
            "    float broad=.49*bank+.27*cloudNoise(q*.91);\n" \
            "    float resolved=1.-smoothstep(12.,64.,span);\n" \
            "    float edge=.15*pow(abs(2.*h-1.),2.)+.018*h;\n" \
            "    float bias=.42*(cfg.x-.5)-.604-edge;\n" \
            "    // Maximum possible density variation at this footprint, padded for rounding.\n" \
            "    float bound=.0161+.009+.03*(1.-resolved)+.0235;\n" \
            "    float base=broad+bias;\n" \
            "    if(base+.3821 < -bound)return 0.;\n" \
            "    if(base>bound)return smoothstep(0.,.11,h)*(1.-smoothstep(.88,1.,h));\n" \
            "    float puff=cloudNoise(r.zxy*6.8+17.);\n" \
            "    float rim=.5;\n" \
            "    if(resolved>0.)rim=mix(.5,cloudNoise((q.yzx+.042*puff)*19.4+3.),resolved);\n" \
            "    float cap=cloudLobes(r.xz*1.03+.072*(puff-.5),h);\n" \
            "    float middle=base+.205*cap+.054*puff+.024*rim;\n" \
            "    if(middle+.0991 < -bound)return 0.;\n" \
            "    if(middle>bound)return smoothstep(0.,.11,h)*(1.-smoothstep(.88,1.,h));\n" \
            "    // Large lobes share a bank. Smaller lobes interrupt the contour.\n" \
            "    float shoulder=cloudLobes(r.xz*2.85+vec2(.71,.34),h);\n" \
            "    float shape=broad+.205*cap+.099*shoulder+.054*puff+.024*rim;\n" \
            "    // Stretch small scallops vertically to resolve overhead silhouettes.\n" \
            "    float detail=1.-smoothstep(5.,29.,span);\n" \
            "    if(detail>0. && abs(shape+.42*(cfg.x-.5)-.604-edge)<.08){\n" \
            "        vec3 st=r*vec3(46.,12.,46.)+vec3(rim,-puff,rim)*.85;\n" \
            "        float flake=cloudNoise(st);\n" \
            "        shape+=detail*(.026*(flake-.5)+.021*(rim-.5));\n" \
            "    }\n" \
            "    float width=.016+.009*(1.-detail)+.03*(1.-resolved);\n" \
            "    float body=smoothstep(-width,width,shape+.42*(cfg.x-.5)-.604-edge);\n" \
            "    return body*smoothstep(0.,.11,h)*(1.-smoothstep(.88,1.,h));\n" \
            "}\n" \
            "float cloudDensity(vec3 p,vec2 cfg){return cloudMass(p,cfg,0.);}\n" \
            "float cloudLight(vec3 p,vec3 l,vec2 cfg,int taps){\n" \
            "    if(cfg.x<=0.||l.y<.015||p.y>=cloudBase+cloudDepth)return 1.;\n" \
            "    p+=l*max(0.,(cloudBase-p.y)/l.y);\n" \
            "    // At low elevations three fixed taps produce stripes on cloud walls.\n" \
            "    // Add fractional intervals so the last sample enters continuously.\n" \
            "    float path=max(0.,cloudBase+cloudDepth-p.y)/l.y;\n" \
            "    float intervals=float(taps)+min(15.,max(0.,path-860.)/130.);\n" \
            "    float stepLen=path/intervals;\n" \
            "    float optical=0.;\n" \
            "    for(int j=0;j<int(ceil(intervals));j++){\n" \
            "        float span=min(1.,intervals-float(j));\n" \
            "        vec3 q=p+l*((float(j)+.5*span)*stepLen);\n" \
            "        optical+=cloudDensity(q,cfg)*stepLen*span*.009;\n" \
            "        if(optical>8.)break;\n" \
            "    }\n" \
            "    return exp(-optical);\n" \
            "}\n" \
            "float cloudShadow(vec3 p,vec3 l,vec2 cfg){return cloudLight(p,l,cfg,6);}\n"
            "layout(binding=0) uniform sampler2D weather;\n"
            "layout(binding=1) uniform sampler2D scattered;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            WORLD_SKY_GLSL
             \
            "vec4 cloudSky(vec3 p,vec3 d,vec3 l,vec3 beam,vec3 skyRGB,vec2 cfg,int steps){\n" \
            "    if(cfg.x<=0.||d.y<=.01||p.y>=cloudBase+cloudDepth)return vec4(0.,0.,0.,1.);\n" \
            "    // Oblique primary rays traverse several kilometers of the slab.\n" \
            "    // Keep sample counts continuous across the horizon transition.\n" \
            "    float intervals=float(steps);\n" \
            "    if(steps>=28)intervals*=1.5+1.3*(1.-smoothstep(.06,.64,d.y));\n" \
            "    float start=max(0.,(cloudBase-p.y)/d.y);\n" \
            "    float stepLen=((cloudBase+cloudDepth-p.y)/d.y-start)/intervals;\n" \
            "    float mu=clamp(dot(d,l),-1.,1.);\n" \
            "    float phase=.055+.035/pow(1.25-mu,1.5);\n" \
            "    vec3 ambient=airLight(vec3(0,1,0),l)*.72+airLight(vec3(.8,.6,0),l)*.26;\n" \
            "    float visibility=1.;\n" \
            "    vec3 result=vec3(0);\n" \
            "    for(int j=0;j<int(ceil(intervals));j++){\n" \
            "        float span=min(1.,intervals-float(j));\n" \
            "        vec3 q=p+d*(start+(float(j)+.5*span)*stepLen);\n" \
            "        float density=cloudMass(q,cfg,stepLen*length(d.xz));\n" \
            "        if(density<.001)continue;\n" \
            "        float scatter=1.-exp(-density*stepLen*span*.009);\n" \
            "        float sun=cloudLight(q,l,cfg,3);\n" \
            "        float altitude=clamp((q.y-cloudBase)/cloudDepth,0.,1.);\n" \
            "        float skyAccess=mix(1.,.58+.42*altitude,density);\n" \
            "        // Shape the direct lobe without introducing an unlit emission term.\n" \
            "        float lit=smoothstep(.18,.69,sun);\n" \
            "        // Cool lower, sheltered parcels. Tint the transmitted beam at\n" \
            "        // thin sunward edges using only quantities shared by all rays.\n" \
            "        float shelter=(1.-lit)*(1.-smoothstep(.15,.72,altitude));\n" \
            "        vec3 tint=mix(vec3(.67,.98,1.31),vec3(1.,.99,.91),lit);\n" \
            "        tint*=mix(vec3(1),vec3(.95,.94,1.03),shelter);\n" \
            "        vec3 lighting=ambient*tint*(1.55*skyAccess);\n" \
            "        float key=mix(sun,lit,.64);\n" \
            "        float fringe=smoothstep(.42,.91,sun)*(1.-smoothstep(.16,.88,density));\n" \
            "        float warmth=fringe*(.55+.45*smoothstep(-.4,.85,mu));\n" \
            "        vec3 direct=mix(vec3(1.,.975,.90),vec3(1.13,.97,.72),warmth);\n" \
            "        lighting+=beam*direct*(phase*key+.053*sqrt(sun));\n" \
            "        result+=visibility*scatter*lighting;\n" \
            "        visibility*=1.-scatter;\n" \
            "        if(visibility<.005)break;\n" \
            "    }\n" \
            "    return vec4(result,visibility);\n" \
            "}\n"
            "void main(){\n"
            "    // One wrap sample at each azimuth seam. Store radiance and transmission\n"
            "    // separately so exact sky and any sun disk can pass through at read time.\n"
            "    float phi=(gl_FragCoord.x-1.)*(6.28318530718/1536.);\n"
            "    float sy=gl_FragCoord.y*(.55/256.);\n"
            "    vec2 h=vec2(cos(phi),sin(phi))*sqrt(1.-sy*sy);\n"
            "    vec3 dir=vec3(h.x,sy,h.y);\n"
            "    color=cloudSky(pc.eye.xyz,dir,normalize(pc.sun.xyz),pc.dims.rgb,vec3(0),texelFetch(weather,ivec2(0),0).yz,16);\n"
            "}\n";
    }
    if (!strcmp(name, "sea_filtered.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D surface;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D scattered;\n"
            "layout(binding=3) uniform sampler2D weather;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_PROXY_DEPTH\n"
            "#define WORLD_IGNORE_WATER\n"
            "#define WORLD_RETAINED_BANKS\n"
            WORLD_QUERY
            "layout(binding=4) uniform sampler2D emitters;\n"
            "layout(binding=6) uniform sampler2D reflectedCloud;\n"
            "#define WORLD_LIGHT_COUNT (int(pc.dims.w)>>3)\n"
            WORLD_BRDF_GLSL
            WORLD_SKY_GLSL
            WORLD_CLOUD_VIEW
            "const float eta=1./1.333;\n"
            "const float pi=3.14159265;\n"
            "vec3 positionAt(ivec2 p){\n"
            "    ivec2 size=textureSize(surface,0);\n"
            "    p=clamp(p,ivec2(0),size-1);\n"
            "    vec2 uv=(vec2(p)+.5)/vec2(size);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "    return h.xyz/max(1e-8,h.w);\n"
            "}\n"
            "float dielectric(float c){\n"
            "    float t=sqrt(1.-eta*eta*(1.-c*c));\n"
            "    float rs=(eta*c-t)/(eta*c+t),rp=(c-eta*t)/(c+eta*t);\n"
            "    return .5*(rs*rs+rp*rp);\n"
            "}\n"
            "vec3 sky(vec3 D,vec3 L){\n"
            "    if((int(pc.dims.w)&1)==0||D.y<=0.)return vec3(0);\n"
            "    return airLight(D,L);\n"
            "}\n"
            "// The same filtered surface drives reflection, refraction and focusing.\n"
            "// The slope derivative is the Hessian of the wave height in world metres.\n"
            "vec2 waveSlope(vec2 P,vec2 dx,vec2 dy,float time,out mat2 curvature){\n"
            "    vec2 slope=vec2(0),dir=vec2(.8,.6);\n"
            "    curvature=mat2(0.);\n"
            "    // Interleave independent wave directions at half the former\n"
            "    // logarithmic spacing. A small phase detune keeps the crests\n"
            "    // from locking into a repeating diamond pattern in shallow water.\n"
            "    float k=.62;\n"
            "    for(int j=0;j<24;j++){\n"
            "        vec2 K=dir*k;\n"
            "        vec2 w=vec2(dot(K,dx),dot(K,dy));\n"
            "        float amp=exp(-dot(w,w)*.125)*(.01768/(1.+.045*float(j)));\n"
            "        // Bend the shorter crests with a travelling transverse phase.\n"
            "        // Its first and second spatial derivatives enter both normals\n"
            "        // and the footprint so focusing follows the visible ripples.\n"
            "        vec2 side=vec2(-dir.y,dir.x);\n"
            "        float w0=sqrt(9.81*k);\n"
            "        float crossPhase=dot(side,P)*(.23*k)-.32*w0*time;\n"
            "        float bend=smoothstep(.8,6.,k)*1.8;\n"
            "        float phase=dot(K,P)-w0*time+float(j*j)*.736+bend*sin(crossPhase);\n"
            "        vec2 grad=dir+side*(.23*bend*cos(crossPhase));\n"
            "        slope+=grad*cos(phase)*amp;\n"
            "        curvature-=outerProduct(grad,grad)*(sin(phase)*amp*k);\n"
            "        curvature-=outerProduct(side,side)*(.23*.23*bend*sin(crossPhase)*cos(phase)*amp*k);\n"
            "        dir=mat2(-.269601,.962972,-.962972,-.269601)*dir;\n"
            "        k*=1.23693;\n"
            "    }\n"
            "    return slope;\n"
            "}\n"
            "// Linearize Snell refraction around a horizontal interface. A ray bundle\n"
            "// at depth h covers the surface area times det(I + h*A*curvature).\n"
            "// Estimate the entry point once, then soften poorly resolved folds.\n"
            "float waveFocus(vec2 entry,vec3 sunDir,float depth,float footprint,float time){\n"
            "    float fade=smoothstep(.04,.28,depth)*(1.-smoothstep(3.,7.,depth))\n"
            "              *smoothstep(.09,.32,sunDir.y)*(1.-smoothstep(.09,.28,footprint));\n"
            "    if(fade<=0.)return 1.;\n"
            "    float ct=sqrt(1.-eta*eta*(1.-sunDir.y*sunDir.y));\n"
            "    vec2 r=sunDir.xz*(eta/ct);\n"
            "    mat2 shift=(mat2(1.)+outerProduct(r,r))*(depth*(1.-eta*sunDir.y/ct));\n"
            "    float sigma=sqrt(footprint*footprint+.0009+.0004*depth*depth);\n"
            "    vec2 dx=vec2(sigma,0),dy=dx.yx;\n"
            "    mat2 curvature;\n"
            "    vec2 slope=waveSlope(entry,dx,dy,time,curvature);\n"
            "    waveSlope(entry-shift*slope,dx,dy,time,curvature);\n"
            "    float area=abs(determinant(mat2(1.)+shift*curvature));\n"
            "    return mix(1.,clamp(1.04/sqrt(area*area+.08),.45,2.4),.75*fade);\n"
            "}\n"
            "// Jacobi-Anger expansion of sin(phase+beta*sin(crossPhase)).\n"
            "// The nth sideband has wave vector k*(dir+.23*n*side).\n"
            "// Filter each component in the actual screen-space footprint.\n"
            "// At beta <= 1.8, orders beyond four carry < .009% of slope energy.\n"
            "vec4 seaTransfer(vec4 a,vec4 b){\n"
            "    return exp(-.125*(a*a+b*b))*(1.-smoothstep(vec4(.72*pi),vec4(pi),max(abs(a),abs(b))));\n"
            "}\n"
            "vec2 bandSlope(vec2 P,vec2 dx,vec2 dy,float time){\n"
            "    const float center[24]=float[24](1.7680000000e-02,1.6918660287e-02,1.6220107610e-02,1.5574357013e-02,1.4960473783e-02,1.4325411079e-02,1.3545719591e-02,1.2382443678e-02,1.0504801316e-02,7.7805461107e-03,4.9598180117e-03,4.0207088610e-03,3.9032206151e-03,3.7924036260e-03,3.6877053664e-03,3.5886326849e-03,3.4947440391e-03,3.4056429163e-03,3.3209722360e-03,3.2404095672e-03,3.1636630249e-03,3.0904677364e-03,3.0205827876e-03,2.9537885736e-03);\n"
            "    const vec4 bands[24]=vec4[24](vec4(0.0000000000e+00,0.0000000000e+00,0.0000000000e+00,0.0000000000e+00),vec4(0.0000000000e+00,0.0000000000e+00,0.0000000000e+00,0.0000000000e+00),vec4(3.5081710702e-05,3.7938234946e-08,2.7351556902e-11,1.4789319061e-14),vec4(2.0641099261e-04,1.3677291323e-06,6.0418474734e-09,2.0016960779e-11),vec4(5.8128394349e-04,1.1287114029e-05,1.4609375926e-07,1.4181424365e-09),vec4(1.2406296293e-03,5.3587705895e-05,1.5421514146e-06,3.3276853102e-08),vec4(2.2632440800e-03,1.8734417772e-04,1.0314978005e-05,4.2556213299e-07),vec4(3.6659031251e-03,5.2761813759e-04,5.0279511823e-05,3.5837928807e-06),vec4(5.2711973867e-03,1.2262500958e-03,1.8684254734e-04,2.1204344628e-05),vec4(6.5782842907e-03,2.3134488522e-03,5.2142135554e-04,8.6823454609e-05),vec4(7.0333817497e-03,3.3895077158e-03,1.0139857850e-03,2.2159910441e-04),vec4(6.8770700379e-03,3.6204800699e-03,1.1684412287e-03,2.7432402559e-04),vec4(6.6761166926e-03,3.5146868211e-03,1.1342984655e-03,2.6630806381e-04),vec4(6.4865739474e-03,3.4149007600e-03,1.1020944081e-03,2.5874726704e-04),vec4(6.3074967525e-03,3.3206243586e-03,1.0716684889e-03,2.5160393758e-04),vec4(6.1380416159e-03,3.2314135550e-03,1.0428773951e-03,2.4484442881e-04),vec4(5.9774533178e-03,3.1468707585e-03,1.0155928121e-03,2.3843861527e-04),vec4(5.8250536581e-03,3.0666389261e-03,9.8969951096e-04,2.3235944377e-04),vec4(5.6802318821e-03,2.9903965219e-03,9.6509372201e-04,2.2658255153e-04),vec4(5.5424364995e-03,2.9178532100e-03,9.4168174493e-04,2.2108593976e-04),vec4(5.4111682666e-03,2.8487461603e-03,9.1937875623e-04,2.1584969382e-04),vec4(5.2859741422e-03,2.7828368661e-03,8.9810778244e-04,2.1085574204e-04),vec4(5.1664420636e-03,2.7199083942e-03,8.7779881248e-04,2.0608764737e-04),vec4(5.0521964160e-03,2.6597629998e-03,8.5838802793e-04,2.0153042666e-04));\n"
            "    vec2 dir=vec2(.8,.6),slope=vec2(0);\n"
            "    float k=.62;\n"
            "    // Lower bound on the shortest singular value of the projected footprint.\n"
            "    // Once even this frequency lies outside the square passband all later\n"
            "    // carriers and sidebands must be outside too.\n"
            "    float minor=abs(dx.x*dy.y-dx.y*dy.x)*inversesqrt(max(1e-14,dot(dx,dx)+dot(dy,dy)));\n"
            "    const vec4 shift=vec4(.23,.46,.69,.92);\n"
            "    for(int j=0;j<24;j++){\n"
            "        if(k*minor>1.414214*pi)break;\n"
            "        vec2 side=vec2(-dir.y,dir.x);\n"
            "        vec2 base=k*vec2(dot(dir,dx),dot(dir,dy));\n"
            "        vec2 crossK=k*vec2(dot(side,dx),dot(side,dy));\n"
            "        float w0=sqrt(9.81*k);\n"
            "        float phase=dot(dir*k,P)-w0*time+float(j*j)*.736;\n"
            "        float C=cos(phase);\n"
            "        slope+=dir*(C*center[j]*exp(-.125*dot(base,base))*(1.-smoothstep(.72*pi,pi,max(abs(base.x),abs(base.y)))));\n"
            "        if(j>=2){\n"
            "            float phi=dot(side,P)*(.23*k)-.32*w0*time;\n"
            "            float S=sin(phase),c=cos(phi),s=sin(phi);\n"
            "            float c2=2.*c*c-1.,s2=2.*s*c;\n"
            "            vec4 cp=vec4(c,c2,c*c2-s*s2,2.*c2*c2-1.);\n"
            "            vec4 sp=vec4(s,s2,c*s2+s*c2,2.*s2*c2);\n"
            "            vec4 plus=(C*cp-S*sp)*bands[j]*seaTransfer(base.x+shift*crossK.x,base.y+shift*crossK.y);\n"
            "            vec4 minus=(C*cp+S*sp)*bands[j]*vec4(-1.,1.,-1.,1.)*seaTransfer(base.x-shift*crossK.x,base.y-shift*crossK.y);\n"
            "            slope+=dir*dot(plus+minus,vec4(1))+side*dot(plus-minus,shift);\n"
            "        }\n"
            "        dir=mat2(-.269601,.962972,-.962972,-.269601)*dir;\n"
            "        k*=1.23693;\n"
            "    }\n"
            "    return slope;\n"
            "}\n"
            "vec3 waterNormal(vec2 P,vec2 dx,vec2 dy,vec3 V){\n"
            "    vec3 up=vec3(0,1,0);\n"
            "    if((int(pc.dims.w)&2)==0)return up;\n"
            "    mat2 unused;\n"
            "    float footprint=sqrt(max(dot(dx,dx),dot(dy,dy)));\n"
            "    float fade=smoothstep(85.,150.,distance(pc.eye.xz,P))*smoothstep(.28,.80,footprint);\n"
            "    vec2 slope=vec2(0);\n"
            "    if(fade<1.)slope=waveSlope(P,dx,dy,pc.opts.y,unused);\n"
            "    if(fade>0.)slope=mix(slope,bandSlope(P,dx,dy,pc.opts.y),fade);\n"
            "    // A flat depth mesh cannot represent self-masking at grazing angles.\n"
            "    float limit=max(1.,dot(slope,V.xz)/(.45*V.y));\n"
            "    return normalize(vec3(-slope.x,limit,-slope.y));\n"
            "}\n"
            "// The fractional flag selects the comparison draw without diffuse sky.\n"
            "bool waterSky(){return (int(pc.dims.w)&1)!=0&&fract(pc.dims.w)<.5;}\n"
            "vec3 skySample(vec3 P,vec3 D,vec3 L){\n"
            "    return cloudSky(P,D,L,pc.dims.rgb,sky(D,L),texelFetch(weather,ivec2(0),0).yz,8);\n"
            "}\n"
            "// Integrate a delta reflection against finite light sources. Under the\n"
            "// same normalization as sphereSample, irradiance E on an aligned plane\n"
            "// is pi * sin(theta)^2 * radiance. A point has no visible solid angle.\n"
            "vec3 reflectedSources(vec3 P,vec3 D,float distanceToHit){\n"
            "    float radius=texelFetch(weather,ivec2(2,0),0).z;\n"
            "    vec3 sum=vec3(0);\n"
            "    if(!(radius>0.))return sum;\n"
            "    for(int i=0;i<WORLD_LIGHT_COUNT;i++){\n"
            "        vec4 pt=texelFetch(emitters,ivec2(0,i),0);\n"
            "        if(pt.w<0.){\n"
            "            vec3 hi=texelFetch(emitters,ivec2(1,i),0).xyz;\n"
            "            if(any(lessThan(P,pt.xyz))||any(greaterThan(P,hi)))i=int(-pt.w)-1;\n"
            "            continue;\n"
            "        }\n"
            "        vec3 delta=pt.xyz-P;\n"
            "        float d2=dot(delta,delta);\n"
            "        if(d2>=pt.w*pt.w||d2<.0004)continue;\n"
            "        float projected=dot(delta,D), r2=min(.9801*d2,radius*radius);\n"
            "        vec3 off=delta-projected*D;\n"
            "        float h=r2-dot(off,off);\n"
            "        if(projected<=0.||h<=0.||projected-sqrt(h)>=distanceToHit)continue;\n"
            "        vec4 power=texelFetch(emitters,ivec2(1,i),0);\n"
            "        float falloff=power.w>0.?min(1.,power.w*power.w/d2):1./d2;\n"
            "        sum+=power.rgb*((1.-sqrt(d2)/pt.w)*falloff*d2/(pi*r2));\n"
            "    }\n"
            "    return sum;\n"
            "}\n"
            "vec3 mirror(vec3 P,vec3 D,vec3 L,out bool hit){\n"
            "    uint i;float t,vis;\n"
            "    hit=trace(P,D,3000.,false,i,t,vis);\n"
            "    vec3 sources=reflectedSources(P,D,hit?t:3000.);\n"
            "    if(!hit){\n"
            "        float r=pc.opts.x;\n"
            "        vec3 disk=dot(D,L)>1.-.5*r*r?pc.dims.rgb/(pi*r*r):vec3(0);\n"
            "        vec2 cfg=texelFetch(weather,ivec2(0),0).yz;\n"
            "        vec3 light=sky(D,L)+disk;\n"
            "        if(D.y<=.01 || cfg.x<=0.)return light+sources;\n"
            "        if(pc.eye.y>=cloudBase || P.y>=cloudBase)\n"
            "            return cloudSky(P,D,L,pc.dims.rgb,light,cfg,16)+sources;\n"
            "        // Reproject to the centre of the first optically dense cloud layer.\n"
            "        vec3 dir=normalize((P-pc.eye.xyz)+D*((cloudBase+cloudDepth*.38-P.y)/D.y));\n"
            "        if(dir.y>.54 || dir.y<.011)\n"
            "            return cloudSky(P,D,L,pc.dims.rgb,light,cfg,16)+sources;\n"
            "        float u=(1.+fract(atan(dir.z,dir.x)/6.28318530718+1.)*1536.)/1538.;\n"
            "        vec2 uv=vec2(u,dir.y/.55);\n"
            "        vec4 q=textureLod(reflectedCloud,uv,0.);\n"
            "        float spread=smoothstep(12.,45.,distance(P.xz,pc.eye.xz));\n"
            "        vec2 dy=vec2(0,1./256.);\n"
            "        vec4 sides=(textureLod(reflectedCloud,uv+dy,0.)+textureLod(reflectedCloud,uv-dy,0.))*.5;\n"
            "        // Moderate diffusion only in the reflected clouds. Recover some\n"
            "        // contrast on soft gradients. Do not ring across a cloud boundary.\n"
            "        vec4 diff=q-sides;\n"
            "        float gate=1.-smoothstep(.10,.30,abs(diff.a));\n"
            "        vec4 limited=clamp(diff*.21,vec4(-.022),vec4(.022));\n"
            "        q=max(vec4(0.),q+gate*spread*limited);\n"
            "        q.a=min(1.,q.a);\n"
            "        return mix(light,q.rgb+q.a*light,smoothstep(.01,.18,D.y))+sources;\n"
            "    }\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 N=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "    if(dot(N,D)>0.)N=-N;\n"
            "    vec3 point=P+t*D+.008*N;\n"
            "    float nl=max(0.,dot(N,L));\n"
            "    vec3 result=vec3(0);\n"
            "    vec3 albedo=unpackUnorm4x8(mesh.v[i].w).rgb;\n"
            "    if(nl>0.)result=albedo*pc.dims.rgb*(nl*sunlit(point,L)*cloudShadow(point,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            "    // One deterministic direction within the visible sky hemisphere.\n"
            "    // The projected sky fraction for a diffuse plane is (1+N.y)/2.\n"
            "    if(waterSky()&&N.y>-.999){\n"
            "        vec3 wi=normalize(N+vec3(0,1,0));\n"
            "        float w=.5*(1.+N.y)*sunlit(point,wi);\n"
            "        if(w>0.)result+=albedo*skySample(point,wi,L)*w;\n"
            "    }\n"
            "    uint seed=i;\n"
            "    result+=localLight(point,N,albedo,-D,vec3(0),0.,0.,seed);\n"
            "    if((int(pc.dims.w)&4)!=0&&(mesh.v[i].w>>24)==254u){\n"
            "        uvec4 parts=uvec4(max(vec4(0.),texelFetch(weather,ivec2(1,0),0)));\n"
            "        uvec2 addr=parts.xz|(parts.yw<<16);\n"
            "        uint g=(mesh.v[i+2].w&0x800000u)!=0u?0u:hitGlow(mesh,i,addr);\n"
            "        result+=vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
            "    }\n"
            "    if((int(pc.dims.w)&1)!=0){\n"
            "        float fog=reflectedHaze(P-pc.eye.xyz,D,t);\n"
            "        if(fog>0.)result=mix(result,airHorizon(D,L),fog);\n"
            "    }\n"
            "    return result+sources;\n"
            "}\n"
            "// Integrate a single incident direction through a homogeneous water column.\n"
            "// The refracted view ray and its first bottom hit are shared by both sources.\n"
            "vec3 waterColumn(vec3 P,vec3 D,vec3 N,vec3 wi,vec3 irradiance,float d,vec3 n,vec3 rho,float footprint){\n"
            "    float above=dot(wi,N);\n"
            "    if(above<=0.)return vec3(0.);\n"
            "    vec3 S=-refract(-wi,N,eta);\n"
            "    float below=dot(S,N);\n"
            "    vec3 incident=irradiance*((1.-dielectric(above))*above/below);\n"
            "    vec3 sigmaS=vec3(.012,.025,.032);\n"
            "    vec3 sigma=vec3(.38,.09,.055)+sigmaS;\n"
            "    vec3 k=sigma*(1.+abs(dot(N,D))/below);\n"
            "    vec3 T=exp(-d*k);\n"
            "    float t=min(.5*d,1./k.y);\n"
            "    vec3 sampleP=P+t*D;\n"
            "    float lengthToAir=-t*dot(N,D)/below;\n"
            "    uint i_dummy;float d_dummy;float transmission=1.;\n"
            "    if(lengthToAir>.008)trace(sampleP,S,lengthToAir,true,i_dummy,d_dummy,transmission);\n"
            "    float visibility=transmission*sunlit(sampleP+S*lengthToAir+.005*N,wi);\n"
            "    vec3 result=incident*(1.-T)*sigmaS/k*(visibility/(4.*pi));\n"
            "    float nl=dot(n,S);\n"
            "    if(nl>0.){\n"
            "        vec3 bottom=P+d*D+.006*n;\n"
            "        float path=-d*dot(N,D)/below;\n"
            "        float v=1.;\n"
            "        if(path>.008)trace(bottom,S,path,true,i_dummy,d_dummy,v);\n"
            "        vec3 entry=bottom+S*path;\n"
            "        float focus=1.;\n"
            "        if(footprint>=0.&&(int(pc.dims.w)&2)!=0&&fract(pc.dims.w*2.)>.25)\n"
            "            focus=waveFocus(entry.xz,wi,path*below,footprint,pc.opts.y);\n"
            "        result+=T*incident*rho*(focus*v*nl*sunlit(entry+.005*N,wi)/pi);\n"
            "    }\n"
            "    return result;\n"
            "}\n"
            "vec3 submerged(vec3 P,vec3 D,vec3 N,vec3 L,float footprint,out float shelf,out vec2 bottom){\n"
            "    uint i;float d,vis;\n"
            "    vec3 n=vec3(0),rho=vec3(0);\n"
            "// Water is excluded from trace(). Start just above the interface\n"
            "// along the same ray so the 3 mm query minimum cannot skip wet sand.\n"
            "    const float lead=.012;\n"
            "    if(trace(P-lead*D,D,150.+lead,false,i,d,vis)){\n"
            "        d=max(0.,d-lead);\n"
            "        Mesh mesh=Mesh(WORLD_MESH);\n"
            "        vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "        n=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "        if(dot(n,D)>0.)n=-n;\n"
            "        rho=unpackUnorm4x8(mesh.v[i].w).rgb;\n"
            "    }else d=150.;\n"
            "    vec3 direct=pc.dims.rgb*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz);\n"
            "    // Estimate vertical depth from the hit plane, independent of view slant.\n"
            "    // Reject steep walls and nearly level surfaces (pools and flat props).\n"
            "    bottom=vec2(d,n.y);\n"
            "    shelf=10.;\n"
            "    if(n.y>.72 && n.y<.99995)shelf=max(0.,-d*dot(n,D)/n.y);\n"
            "    vec3 result=waterColumn(P,D,N,L,direct,d,n,rho,footprint);\n"
            "    // Cosine-weighted one-point quadrature for the diffuse sky irradiance.\n"
            "    if(waterSky())result+=waterColumn(P,D,N,N,pi*skySample(P,N,L),d,n,rho,-1.);\n"
            "    return result;\n"
            "}\n"
            WORLD_CAPTURED_WATER
            "vec3 foamLight(vec3 P,vec3 N,vec3 L){\n"
            "    vec3 pt=P+.015*N;\n"
            "    vec3 incident=pc.dims.rgb*(max(dot(N,L),0.)*sunlit(pt,L)*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            // Sample the same cloudy sky as the water column. Keep the
            // overhead scattering term for aerated water on vertical faces.
            "    vec3 overhead=vec3(0);\n"
            "    if(waterSky()){\n"
            "        vec3 up=vec3(0,1,0);\n"
            "        vec3 skyDir=normalize(N+up);\n"
            "        float w=.5*(1.+N.y)*sunlit(pt,skyDir);\n"
            "        if(w>0.)incident+=skySample(pt,skyDir,L)*w;\n"
            "        float visible=sunlit(pt,up);\n"
            "        if(visible>0.)overhead=skySample(pt,up,L)*visible;\n"
            "    }\n"
            // Advect density downwards and suppress subpixel streaks at range.
            "    float footprint=distance(P,pc.eye.xyz)/float(textureSize(surface,0).y);\n"
            "    vec3 q=vec3(P.x,P.y+pc.opts.y*6.,P.z)*vec3(.8,.12,.8);\n"
            "    float coarse=cloudNoise(q);\n"
            "    float fine=cloudNoise(q*3.1+vec3(0,pc.opts.y*.25,0));\n"
            "    float density=mix(coarse,fine,.35*(1.-smoothstep(.1,.45,footprint)));\n"
            "    float foam=mix(.5,smoothstep(.22,.74,density),1.-smoothstep(.4,1.4,footprint));\n"
            "    return mix(vec3(.18,.4,.52),vec3(.82,.94,.98),foam)*mix(incident,overhead,.4);\n"
            "}\n"
            "// Only a candidate bank requests a short normal-to-water depth ray.\n"
            "// Refracted triangle normals are not a stable shoreline coordinate.\n"
            "// Integer lattice addressing makes adjacent cells share exact corners,\n"
            "// even far from the origin. Keep the 24 most significant bits.\n"
            "vec4 shoreCorners(uint cell){\n"
            "    const uint X=0x9e3779b9u,Y=0x68bc21ebu;\n"
            "    uvec4 h=cell+uvec4(0u,X,Y,X+Y);\n"
            "    h=(h^(h>>16))*0x7feb352du;\n"
            "    h=(h^(h>>15))*0x846ca68bu;\n"
            "    return vec4((h^(h>>16))>>8)*(1./16777216.);\n"
            "}\n"
            "float shoreNoise(vec3 p){\n"
            "    uvec3 i=uvec3(ivec3(floor(p)));\n"
            "    const uint Z=0x02e5be93u;\n"
            "    uint cell=i.x*0x9e3779b9u+i.y*0x68bc21ebu+i.z*Z;\n"
            "    vec3 u=fract(p);u=u*u*(3.-2.*u);\n"
            "    vec4 h=mix(shoreCorners(cell),shoreCorners(cell+Z),u.z);\n"
            "    return mix(mix(h.r,h.g,u.x),mix(h.b,h.a,u.x),u.y);\n"
            "}\n"
            "vec2 shoreWind(vec2 xz){return mat2(.8,.6,-.6,.8)*xz;}\n"
            "float shoreSet(vec2 q,float t){return shoreNoise(vec3(q*.68,.095*t));}\n"
            "float shorePhase(float wash,float t){return fract(t*.245+.62*wash);}\n"
            "float breakerCover(vec3 P,vec2 bed,float footprint,out float damp){damp=0.;\n"
            "    if(footprint>=.24)return 0.;\n"
            "    const vec3 up=vec3(0,1,0);\n"
            "    uint id;float dist,visibility;\n"
            "    float contact=(1.-smoothstep(.015,.095,bed.x))*(1.-smoothstep(.3,.72,bed.y));\n"
            "    // An oblique refracted ray can pass beside a shallow lip.\n"
            "    // Probe vertically before any noise work, even over a drop-off.\n"
            "    bool bankHit=trace(P+.012*up,-up,.466,false,id,dist,visibility);\n"
            "    if(!bankHit && contact<=0.)return 0.;\n"
            "    float t=pc.opts.y;\n"
            "    vec2 q=shoreWind(P.xz);\n"
            "    float wash=shoreSet(q,t);\n"
            "    float eddy=shoreNoise(vec3(q*3.1+vec2(.10*t,1.35*wash),.47*t));\n"
            "    float activity=smoothstep(.32,.61,.77*wash+.23*eddy);\n"
            "    float reach=1.-smoothstep(.095,.24,footprint);\n"
            "    float wall=.24*contact*activity*reach;\n"
            "    if(!bankHit)return wall;\n"
            "    float h=max(dist-.012,0.);\n"
            "    if(h>=.45)return wall;\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    vec3 a=uintBitsToFloat(mesh.v[id].xyz);\n"
            "    vec3 fn=cross(uintBitsToFloat(mesh.v[id+1].xyz)-a,uintBitsToFloat(mesh.v[id+2].xyz)-a);\n"
            "    float ny=abs(fn.y)*inversesqrt(max(dot(fn,fn),1e-20));\n"
            "    // Keep prop tops and nearly vertical walls out of the breaking wave.\n"
            "    float slope=smoothstep(.40,.70,ny)*(1.-smoothstep(.9995,.99998,ny));\n"
            "    if(slope<=0.)return wall;\n"
            "    float phase=shorePhase(wash,t);\n"
            "    float front=.274-.293*phase+.181*(eddy-.5);\n"
            "    float spread=min(.070,footprint*.48);\n"
            "    float x=h-front;\n"
            "    float crest=1.-smoothstep(.007,.062+spread,abs(x));\n"
            "    float tail=smoothstep(-.02,.04,x)*(1.-smoothstep(.06,.19,x));\n"
            "    float detail=1.-smoothstep(.018,.070,footprint);\n"
            "    vec2 spun=mat2(.28,.96,-.96,.28)*q;\n"
            "    float curl=eddy,grain=eddy;\n"
            "    if(detail>0.){\n"
            "        curl=mix(eddy,shoreNoise(vec3(spun*5.45+vec2(.73*wash,1.47*eddy),.38*t)),detail);\n"
            "        grain=mix(eddy,shoreNoise(vec3(q*11.3+vec2(2.5*curl-.94*eddy,1.8*eddy+wash),.57*t)),detail);\n"
            "    }\n"
            "    float fine=1.-smoothstep(.007,.021,footprint);\n"
            "    float bubbles=grain;\n"
            "    if(fine>0.)bubbles=mix(grain,shoreNoise(vec3(spun*27.+vec2(1.7*grain,.86*eddy),.59*t)),fine);\n"
            "    float fray=mix(grain,bubbles,.25);\n"
            "    float set=shoreNoise(vec3(q*1.48+23.,t*.38));\n"
            "    float openPatch=smoothstep(.32,.68,.44*set+.31*eddy+.25*curl);\n"
            "    float holes=smoothstep(.15,.55,mix(curl,fray,.74));\n"
            "    float lace=1.-smoothstep(.020,.127+.030*(1.-detail),abs(mix(curl,fray,.83)-.53));\n"
            "    float lobe=smoothstep(.22,.56,.41*wash+.35*eddy+.24*curl)*smoothstep(.14,.49,set);\n"
            "    float broken=smoothstep(.00,.14,phase)*(1.-smoothstep(.80,1.,phase))*crest*(.015+.985*lobe)*(.19+.81*holes)*(.84+.16*smoothstep(.18,.67,bubbles));\n"
            "    float froth=.67*tail*lace*(.12+.88*activity)*smoothstep(.00,.14,phase)*(1.-smoothstep(.84,1.,phase))+.18*(1.-smoothstep(.0,.13,h))*holes*activity;\n"
            "    float swash=1.-smoothstep(.0,.178,h);\n"
            "    // Previous foamy wash recedes toward the next advancing crest.\n"
            "    float back=1.-smoothstep(.025,.155,abs(h-.020-.104*phase+.065*(grain-.5)));\n"
            "    float dissipate=smoothstep(0.,.20,phase)*(1.-smoothstep(.68,1.,phase));\n"
            "    froth+=.48*back*dissipate*lace*(.18+.82*activity);\n"
            "    froth+=.25*swash*lace*(.20+.80*holes);\n"
            "    // The top of the wet bed loses diffuse return as it does above the waterline.\n"
            "    // Preserve Fresnel reflection of sky and lamps at the interface.\n"
            "    damp=(.38+.17*wash)*(1.-smoothstep(.015,.245,h))*slope*reach;\n"
            "    float breakup=(1.-smoothstep(.36,.45,h))*smoothstep(.001,.025+.5*spread,h);\n"
            "    return max(wall,clamp((broken+froth*(.26+.74*openPatch))*slope*reach*breakup,0.,.94));\n"
            "}\n"
            "vec3 breakerLight(vec3 P,vec3 L){\n"
            "    vec3 up=vec3(0,1,0),pt=P+.015*up;\n"
            "    vec3 light=pc.dims.rgb*(max(L.y,0.)*sunlit(pt,L)*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            "    if(waterSky()){\n"
            "        float visible=sunlit(pt,up);\n"
            "        if(visible>0.)light+=visible*skySample(pt,up,L);\n"
            "    }\n"
            "    return vec3(.90,.95,.97)*light;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    float dz=z-texelFetch(dep,p,0).r;if(!(dz>0.))discard;\n"
            "    vec3 P=positionAt(p);\n"
            "    ivec2 x=ivec2(1,0),y=ivec2(0,1);\n"
            "    vec3 a=P-positionAt(p-x),b=positionAt(p+x)-P;\n"
            "    vec3 c=P-positionAt(p-y),d=positionAt(p+y)-P;\n"
            "    vec3 g=cross(dot(a,a)<dot(b,b)?a:b,dot(c,c)<dot(d,d)?c:d);\n"
            "    vec3 N=vec3(0,1,0);\n"
            "    vec3 V=normalize(pc.eye.xyz-P),L=normalize(pc.sun.xyz);\n"
            "    float nv=dot(N,V);\n"
            "    float bankFirst=texelFetch(weather,ivec2(3,0),0).x;\n"
            "    if(bankFirst>0.)retainedStart=3u*uint(bankFirst);\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            // At a shoreline the water and terrain may differ by just one
            // reversed depth step. Confirm the triangle instead of dropping
            // those samples or treating a discontinuity as a waterfall.
            "    if(dz<=1e-7||nv<=0.||!(g.y*g.y>.96*dot(g,g))){\n"
            "        vec3 face;\n"
            "        if(!capturedWater(P,V,face))discard;\n"
            "        if(face.y*face.y<=.96){color=vec4(foamLight(P,face,L),1.);return;}\n"
            "        if(nv<=0.)discard;\n"
            "    }\n"
            "    vec3 H=waterNormal(P.xz,(dot(a,a)<dot(b,b)?a:b).xz,(dot(c,c)<dot(d,d)?c:d).xz,V);\n"
            "    bool hit;\n"
            "    vec3 reflected=mirror(P+.008*N,reflect(-V,H),L,hit);\n"
            "    float footprint=sqrt(max(min(dot(a,a),dot(b,b)),min(dot(c,c),dot(d,d))));\n"
            "    float shelf;vec2 bed;\n"
            "    vec3 through=submerged(P,refract(-V,H,eta),N,L,footprint,shelf,bed);\n"
            "    vec3 combined=mix(through,reflected,dielectric(clamp(dot(H,V),0.,1.)));\n"
            "    if(fract(pc.dims.w*4.)>.25 && (int(pc.dims.w)&2)!=0){\n"
            "        float damp;\n"
            "        float cover=breakerCover(P,bed,footprint,damp);\n"
            "        combined=mix(through*(1.-damp),reflected,dielectric(clamp(dot(H,V),0.,1.)));\n"
            "        if(cover>.008){\n"
            "            vec3 lit=breakerLight(P,L);\n"
            "            combined=mix(combined,lit,cover);\n"
            "        }\n"
            "    }\n"
            "    color=vec4(combined,1.);\n"
            "}\n";
    }
    if (!strcmp(name, "world_water.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D surface;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D scattered;\n"
            "layout(binding=3) uniform sampler2D weather;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_PROXY_DEPTH\n"
            "#define WORLD_IGNORE_WATER\n"
            "#define WORLD_RETAINED_BANKS\n"
            WORLD_QUERY
            "layout(binding=4) uniform sampler2D emitters;\n"
            "layout(binding=6) uniform sampler2D reflectedCloud;\n"
            "#define WORLD_LIGHT_COUNT (int(pc.dims.w)>>3)\n"
            WORLD_BRDF_GLSL
            WORLD_SKY_GLSL
            WORLD_CLOUD_VIEW
            "const float eta=1./1.333;\n"
            "const float pi=3.14159265;\n"
            "vec3 positionAt(ivec2 p){\n"
            "    ivec2 size=textureSize(surface,0);\n"
            "    p=clamp(p,ivec2(0),size-1);\n"
            "    vec2 uv=(vec2(p)+.5)/vec2(size);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "    return h.xyz/max(1e-8,h.w);\n"
            "}\n"
            "float dielectric(float c){\n"
            "    float t=sqrt(1.-eta*eta*(1.-c*c));\n"
            "    float rs=(eta*c-t)/(eta*c+t),rp=(c-eta*t)/(c+eta*t);\n"
            "    return .5*(rs*rs+rp*rp);\n"
            "}\n"
            "vec3 sky(vec3 D,vec3 L){\n"
            "    if((int(pc.dims.w)&1)==0||D.y<=0.)return vec3(0);\n"
            "    return airLight(D,L);\n"
            "}\n"
            "// The same filtered surface drives reflection, refraction and focusing.\n"
            "// The slope derivative is the Hessian of the wave height in world metres.\n"
            "vec2 waveSlope(vec2 P,vec2 dx,vec2 dy,float time,out mat2 curvature){\n"
            "    vec2 slope=vec2(0),dir=vec2(.8,.6);\n"
            "    curvature=mat2(0.);\n"
            "    // Interleave independent wave directions at half the former\n"
            "    // logarithmic spacing. A small phase detune keeps the crests\n"
            "    // from locking into a repeating diamond pattern in shallow water.\n"
            "    float k=.62;\n"
            "    for(int j=0;j<24;j++){\n"
            "        vec2 K=dir*k;\n"
            "        vec2 w=vec2(dot(K,dx),dot(K,dy));\n"
            "        float amp=exp(-dot(w,w)*.125)*(.01768/(1.+.045*float(j)));\n"
            "        // Bend the shorter crests with a travelling transverse phase.\n"
            "        // Its first and second spatial derivatives enter both normals\n"
            "        // and the footprint so focusing follows the visible ripples.\n"
            "        vec2 side=vec2(-dir.y,dir.x);\n"
            "        float w0=sqrt(9.81*k);\n"
            "        float crossPhase=dot(side,P)*(.23*k)-.32*w0*time;\n"
            "        float bend=smoothstep(.8,6.,k)*1.8;\n"
            "        float phase=dot(K,P)-w0*time+float(j*j)*.736+bend*sin(crossPhase);\n"
            "        vec2 grad=dir+side*(.23*bend*cos(crossPhase));\n"
            "        slope+=grad*cos(phase)*amp;\n"
            "        curvature-=outerProduct(grad,grad)*(sin(phase)*amp*k);\n"
            "        curvature-=outerProduct(side,side)*(.23*.23*bend*sin(crossPhase)*cos(phase)*amp*k);\n"
            "        dir=mat2(-.269601,.962972,-.962972,-.269601)*dir;\n"
            "        k*=1.23693;\n"
            "    }\n"
            "    return slope;\n"
            "}\n"
            "// Linearize Snell refraction around a horizontal interface. A ray bundle\n"
            "// at depth h covers the surface area times det(I + h*A*curvature).\n"
            "// Estimate the entry point once, then soften poorly resolved folds.\n"
            "float waveFocus(vec2 entry,vec3 sunDir,float depth,float footprint,float time){\n"
            "    float fade=smoothstep(.04,.28,depth)*(1.-smoothstep(3.,7.,depth))\n"
            "              *smoothstep(.09,.32,sunDir.y)*(1.-smoothstep(.09,.28,footprint));\n"
            "    if(fade<=0.)return 1.;\n"
            "    float ct=sqrt(1.-eta*eta*(1.-sunDir.y*sunDir.y));\n"
            "    vec2 r=sunDir.xz*(eta/ct);\n"
            "    mat2 shift=(mat2(1.)+outerProduct(r,r))*(depth*(1.-eta*sunDir.y/ct));\n"
            "    float sigma=sqrt(footprint*footprint+.0009+.0004*depth*depth);\n"
            "    vec2 dx=vec2(sigma,0),dy=dx.yx;\n"
            "    mat2 curvature;\n"
            "    vec2 slope=waveSlope(entry,dx,dy,time,curvature);\n"
            "    waveSlope(entry-shift*slope,dx,dy,time,curvature);\n"
            "    float area=abs(determinant(mat2(1.)+shift*curvature));\n"
            "    return mix(1.,clamp(1.04/sqrt(area*area+.08),.45,2.4),.75*fade);\n"
            "}\n"
            "// Jacobi-Anger expansion of sin(phase+beta*sin(crossPhase)).\n"
            "// The nth sideband has wave vector k*(dir+.23*n*side).\n"
            "// Filter each component in the actual screen-space footprint.\n"
            "// At beta <= 1.8, orders beyond four carry < .009% of slope energy.\n"
            "vec4 seaTransfer(vec4 a,vec4 b){\n"
            "    return exp(-.125*(a*a+b*b))*(1.-smoothstep(vec4(.72*pi),vec4(pi),max(abs(a),abs(b))));\n"
            "}\n"
            "vec2 bandSlope(vec2 P,vec2 dx,vec2 dy,float time){\n"
            "    const float center[24]=float[24](1.7680000000e-02,1.6918660287e-02,1.6220107610e-02,1.5574357013e-02,1.4960473783e-02,1.4325411079e-02,1.3545719591e-02,1.2382443678e-02,1.0504801316e-02,7.7805461107e-03,4.9598180117e-03,4.0207088610e-03,3.9032206151e-03,3.7924036260e-03,3.6877053664e-03,3.5886326849e-03,3.4947440391e-03,3.4056429163e-03,3.3209722360e-03,3.2404095672e-03,3.1636630249e-03,3.0904677364e-03,3.0205827876e-03,2.9537885736e-03);\n"
            "    const vec4 bands[24]=vec4[24](vec4(0.0000000000e+00,0.0000000000e+00,0.0000000000e+00,0.0000000000e+00),vec4(0.0000000000e+00,0.0000000000e+00,0.0000000000e+00,0.0000000000e+00),vec4(3.5081710702e-05,3.7938234946e-08,2.7351556902e-11,1.4789319061e-14),vec4(2.0641099261e-04,1.3677291323e-06,6.0418474734e-09,2.0016960779e-11),vec4(5.8128394349e-04,1.1287114029e-05,1.4609375926e-07,1.4181424365e-09),vec4(1.2406296293e-03,5.3587705895e-05,1.5421514146e-06,3.3276853102e-08),vec4(2.2632440800e-03,1.8734417772e-04,1.0314978005e-05,4.2556213299e-07),vec4(3.6659031251e-03,5.2761813759e-04,5.0279511823e-05,3.5837928807e-06),vec4(5.2711973867e-03,1.2262500958e-03,1.8684254734e-04,2.1204344628e-05),vec4(6.5782842907e-03,2.3134488522e-03,5.2142135554e-04,8.6823454609e-05),vec4(7.0333817497e-03,3.3895077158e-03,1.0139857850e-03,2.2159910441e-04),vec4(6.8770700379e-03,3.6204800699e-03,1.1684412287e-03,2.7432402559e-04),vec4(6.6761166926e-03,3.5146868211e-03,1.1342984655e-03,2.6630806381e-04),vec4(6.4865739474e-03,3.4149007600e-03,1.1020944081e-03,2.5874726704e-04),vec4(6.3074967525e-03,3.3206243586e-03,1.0716684889e-03,2.5160393758e-04),vec4(6.1380416159e-03,3.2314135550e-03,1.0428773951e-03,2.4484442881e-04),vec4(5.9774533178e-03,3.1468707585e-03,1.0155928121e-03,2.3843861527e-04),vec4(5.8250536581e-03,3.0666389261e-03,9.8969951096e-04,2.3235944377e-04),vec4(5.6802318821e-03,2.9903965219e-03,9.6509372201e-04,2.2658255153e-04),vec4(5.5424364995e-03,2.9178532100e-03,9.4168174493e-04,2.2108593976e-04),vec4(5.4111682666e-03,2.8487461603e-03,9.1937875623e-04,2.1584969382e-04),vec4(5.2859741422e-03,2.7828368661e-03,8.9810778244e-04,2.1085574204e-04),vec4(5.1664420636e-03,2.7199083942e-03,8.7779881248e-04,2.0608764737e-04),vec4(5.0521964160e-03,2.6597629998e-03,8.5838802793e-04,2.0153042666e-04));\n"
            "    vec2 dir=vec2(.8,.6),slope=vec2(0);\n"
            "    float k=.62;\n"
            "    // Lower bound on the shortest singular value of the projected footprint.\n"
            "    // Once even this frequency lies outside the square passband all later\n"
            "    // carriers and sidebands must be outside too.\n"
            "    float minor=abs(dx.x*dy.y-dx.y*dy.x)*inversesqrt(max(1e-14,dot(dx,dx)+dot(dy,dy)));\n"
            "    const vec4 shift=vec4(.23,.46,.69,.92);\n"
            "    for(int j=0;j<24;j++){\n"
            "        if(k*minor>1.414214*pi)break;\n"
            "        vec2 side=vec2(-dir.y,dir.x);\n"
            "        vec2 base=k*vec2(dot(dir,dx),dot(dir,dy));\n"
            "        vec2 crossK=k*vec2(dot(side,dx),dot(side,dy));\n"
            "        float w0=sqrt(9.81*k);\n"
            "        float phase=dot(dir*k,P)-w0*time+float(j*j)*.736;\n"
            "        float C=cos(phase);\n"
            "        slope+=dir*(C*center[j]*exp(-.125*dot(base,base))*(1.-smoothstep(.72*pi,pi,max(abs(base.x),abs(base.y)))));\n"
            "        if(j>=2){\n"
            "            float phi=dot(side,P)*(.23*k)-.32*w0*time;\n"
            "            float S=sin(phase),c=cos(phi),s=sin(phi);\n"
            "            float c2=2.*c*c-1.,s2=2.*s*c;\n"
            "            vec4 cp=vec4(c,c2,c*c2-s*s2,2.*c2*c2-1.);\n"
            "            vec4 sp=vec4(s,s2,c*s2+s*c2,2.*s2*c2);\n"
            "            vec4 plus=(C*cp-S*sp)*bands[j]*seaTransfer(base.x+shift*crossK.x,base.y+shift*crossK.y);\n"
            "            vec4 minus=(C*cp+S*sp)*bands[j]*vec4(-1.,1.,-1.,1.)*seaTransfer(base.x-shift*crossK.x,base.y-shift*crossK.y);\n"
            "            slope+=dir*dot(plus+minus,vec4(1))+side*dot(plus-minus,shift);\n"
            "        }\n"
            "        dir=mat2(-.269601,.962972,-.962972,-.269601)*dir;\n"
            "        k*=1.23693;\n"
            "    }\n"
            "    return slope;\n"
            "}\n"
            "vec3 waterNormal(vec2 P,vec2 dx,vec2 dy,vec3 V){\n"
            "    vec3 up=vec3(0,1,0);\n"
            "    if((int(pc.dims.w)&2)==0)return up;\n"
            "    mat2 unused;\n"
            "    float footprint=sqrt(max(dot(dx,dx),dot(dy,dy)));\n"
            "    float fade=smoothstep(85.,150.,distance(pc.eye.xz,P))*smoothstep(.28,.80,footprint);\n"
            "    vec2 slope=vec2(0);\n"
            "    if(fade<1.)slope=waveSlope(P,dx,dy,pc.opts.y,unused);\n"
            "    if(fade>0.)slope=mix(slope,bandSlope(P,dx,dy,pc.opts.y),fade);\n"
            "    // A flat depth mesh cannot represent self-masking at grazing angles.\n"
            "    float limit=max(1.,dot(slope,V.xz)/(.45*V.y));\n"
            "    return normalize(vec3(-slope.x,limit,-slope.y));\n"
            "}\n"
            "// The fractional flag selects the comparison draw without diffuse sky.\n"
            "bool waterSky(){return (int(pc.dims.w)&1)!=0&&fract(pc.dims.w)<.5;}\n"
            "vec3 skySample(vec3 P,vec3 D,vec3 L){\n"
            "    return cloudSky(P,D,L,pc.dims.rgb,sky(D,L),texelFetch(weather,ivec2(0),0).yz,8);\n"
            "}\n"
            "// Integrate a delta reflection against finite light sources. Under the\n"
            "// same normalization as sphereSample, irradiance E on an aligned plane\n"
            "// is pi * sin(theta)^2 * radiance. A point has no visible solid angle.\n"
            "vec3 reflectedSources(vec3 P,vec3 D,float distanceToHit){\n"
            "    float radius=texelFetch(weather,ivec2(2,0),0).z;\n"
            "    vec3 sum=vec3(0);\n"
            "    if(!(radius>0.))return sum;\n"
            "    for(int i=0;i<WORLD_LIGHT_COUNT;i++){\n"
            "        vec4 pt=texelFetch(emitters,ivec2(0,i),0);\n"
            "        if(pt.w<0.){\n"
            "            vec3 hi=texelFetch(emitters,ivec2(1,i),0).xyz;\n"
            "            if(any(lessThan(P,pt.xyz))||any(greaterThan(P,hi)))i=int(-pt.w)-1;\n"
            "            continue;\n"
            "        }\n"
            "        vec3 delta=pt.xyz-P;\n"
            "        float d2=dot(delta,delta);\n"
            "        if(d2>=pt.w*pt.w||d2<.0004)continue;\n"
            "        float projected=dot(delta,D), r2=min(.9801*d2,radius*radius);\n"
            "        vec3 off=delta-projected*D;\n"
            "        float h=r2-dot(off,off);\n"
            "        if(projected<=0.||h<=0.||projected-sqrt(h)>=distanceToHit)continue;\n"
            "        vec4 power=texelFetch(emitters,ivec2(1,i),0);\n"
            "        float falloff=power.w>0.?min(1.,power.w*power.w/d2):1./d2;\n"
            "        sum+=power.rgb*((1.-sqrt(d2)/pt.w)*falloff*d2/(pi*r2));\n"
            "    }\n"
            "    return sum;\n"
            "}\n"
            "vec3 mirror(vec3 P,vec3 D,vec3 L,out bool hit){\n"
            "    uint i;float t,vis;\n"
            "    hit=trace(P,D,3000.,false,i,t,vis);\n"
            "    vec3 sources=reflectedSources(P,D,hit?t:3000.);\n"
            "    if(!hit){\n"
            "        float r=pc.opts.x;\n"
            "        vec3 disk=dot(D,L)>1.-.5*r*r?pc.dims.rgb/(pi*r*r):vec3(0);\n"
            "        vec2 cfg=texelFetch(weather,ivec2(0),0).yz;\n"
            "        vec3 light=sky(D,L)+disk;\n"
            "        if(D.y<=.01 || cfg.x<=0.)return light+sources;\n"
            "        if(pc.eye.y>=cloudBase || P.y>=cloudBase)\n"
            "            return cloudSky(P,D,L,pc.dims.rgb,light,cfg,16)+sources;\n"
            "        // Reproject to the centre of the first optically dense cloud layer.\n"
            "        vec3 dir=normalize((P-pc.eye.xyz)+D*((cloudBase+cloudDepth*.38-P.y)/D.y));\n"
            "        if(dir.y>.54 || dir.y<.011)\n"
            "            return cloudSky(P,D,L,pc.dims.rgb,light,cfg,16)+sources;\n"
            "        float u=(1.+fract(atan(dir.z,dir.x)/6.28318530718+1.)*1536.)/1538.;\n"
            "        vec2 uv=vec2(u,dir.y/.55);\n"
            "        vec4 q=textureLod(reflectedCloud,uv,0.);\n"
            "        return mix(light,q.rgb+q.a*light,smoothstep(.01,.18,D.y))+sources;\n"
            "    }\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 N=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "    if(dot(N,D)>0.)N=-N;\n"
            "    vec3 point=P+t*D+.008*N;\n"
            "    float nl=max(0.,dot(N,L));\n"
            "    vec3 result=vec3(0);\n"
            "    vec3 albedo=unpackUnorm4x8(mesh.v[i].w).rgb;\n"
            "    if(nl>0.)result=albedo*pc.dims.rgb*(nl*sunlit(point,L)*cloudShadow(point,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            "    // One deterministic direction within the visible sky hemisphere.\n"
            "    // The projected sky fraction for a diffuse plane is (1+N.y)/2.\n"
            "    if(waterSky()&&N.y>-.999){\n"
            "        vec3 wi=normalize(N+vec3(0,1,0));\n"
            "        float w=.5*(1.+N.y)*sunlit(point,wi);\n"
            "        if(w>0.)result+=albedo*skySample(point,wi,L)*w;\n"
            "    }\n"
            "    uint seed=i;\n"
            "    result+=localLight(point,N,albedo,-D,vec3(0),0.,0.,seed);\n"
            "    if((int(pc.dims.w)&4)!=0&&(mesh.v[i].w>>24)==254u){\n"
            "        uvec4 parts=uvec4(max(vec4(0.),texelFetch(weather,ivec2(1,0),0)));\n"
            "        uvec2 addr=parts.xz|(parts.yw<<16);\n"
            "        uint g=(mesh.v[i+2].w&0x800000u)!=0u?0u:hitGlow(mesh,i,addr);\n"
            "        result+=vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
            "    }\n"
            "    if((int(pc.dims.w)&1)!=0){\n"
            "        float fog=reflectedHaze(P-pc.eye.xyz,D,t);\n"
            "        if(fog>0.)result=mix(result,airHorizon(D,L),fog);\n"
            "    }\n"
            "    return result+sources;\n"
            "}\n"
            "// Integrate a single incident direction through a homogeneous water column.\n"
            "// The refracted view ray and its first bottom hit are shared by both sources.\n"
            "vec3 waterColumn(vec3 P,vec3 D,vec3 N,vec3 wi,vec3 irradiance,float d,vec3 n,vec3 rho,float footprint){\n"
            "    float above=dot(wi,N);\n"
            "    if(above<=0.)return vec3(0.);\n"
            "    vec3 S=-refract(-wi,N,eta);\n"
            "    float below=dot(S,N);\n"
            "    vec3 incident=irradiance*((1.-dielectric(above))*above/below);\n"
            "    vec3 sigmaS=vec3(.012,.025,.032);\n"
            "    vec3 sigma=vec3(.38,.09,.055)+sigmaS;\n"
            "    vec3 k=sigma*(1.+abs(dot(N,D))/below);\n"
            "    vec3 T=exp(-d*k);\n"
            "    float t=min(.5*d,1./k.y);\n"
            "    vec3 sampleP=P+t*D;\n"
            "    float lengthToAir=-t*dot(N,D)/below;\n"
            "    uint i_dummy;float d_dummy;float transmission=1.;\n"
            "    if(lengthToAir>.008)trace(sampleP,S,lengthToAir,true,i_dummy,d_dummy,transmission);\n"
            "    float visibility=transmission*sunlit(sampleP+S*lengthToAir+.005*N,wi);\n"
            "    vec3 result=incident*(1.-T)*sigmaS/k*(visibility/(4.*pi));\n"
            "    float nl=dot(n,S);\n"
            "    if(nl>0.){\n"
            "        vec3 bottom=P+d*D+.006*n;\n"
            "        float path=-d*dot(N,D)/below;\n"
            "        float v=1.;\n"
            "        if(path>.008)trace(bottom,S,path,true,i_dummy,d_dummy,v);\n"
            "        vec3 entry=bottom+S*path;\n"
            "        float focus=1.;\n"
            "        if(footprint>=0.&&(int(pc.dims.w)&2)!=0&&fract(pc.dims.w*2.)>.25)\n"
            "            focus=waveFocus(entry.xz,wi,path*below,footprint,pc.opts.y);\n"
            "        result+=T*incident*rho*(focus*v*nl*sunlit(entry+.005*N,wi)/pi);\n"
            "    }\n"
            "    return result;\n"
            "}\n"
            "vec3 submerged(vec3 P,vec3 D,vec3 N,vec3 L,float footprint,out float shelf,out vec2 bottom){\n"
            "    uint i;float d,vis;\n"
            "    vec3 n=vec3(0),rho=vec3(0);\n"
            "// Water is excluded from trace(). Start just above the interface\n"
            "// along the same ray so the 3 mm query minimum cannot skip wet sand.\n"
            "    const float lead=.012;\n"
            "    if(trace(P-lead*D,D,150.+lead,false,i,d,vis)){\n"
            "        d=max(0.,d-lead);\n"
            "        Mesh mesh=Mesh(WORLD_MESH);\n"
            "        vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "        n=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "        if(dot(n,D)>0.)n=-n;\n"
            "        rho=unpackUnorm4x8(mesh.v[i].w).rgb;\n"
            "    }else d=150.;\n"
            "    vec3 direct=pc.dims.rgb*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz);\n"
            "    // Estimate vertical depth from the hit plane, independent of view slant.\n"
            "    // Reject steep walls and nearly level surfaces (pools and flat props).\n"
            "    bottom=vec2(d,n.y);\n"
            "    shelf=10.;\n"
            "    if(n.y>.72 && n.y<.99995)shelf=max(0.,-d*dot(n,D)/n.y);\n"
            "    vec3 result=waterColumn(P,D,N,L,direct,d,n,rho,footprint);\n"
            "    // Cosine-weighted one-point quadrature for the diffuse sky irradiance.\n"
            "    if(waterSky())result+=waterColumn(P,D,N,N,pi*skySample(P,N,L),d,n,rho,-1.);\n"
            "    return result;\n"
            "}\n"
            WORLD_CAPTURED_WATER
            "vec3 foamLight(vec3 P,vec3 N,vec3 L){\n"
            "    vec3 pt=P+.015*N;\n"
            "    vec3 incident=pc.dims.rgb*(max(dot(N,L),0.)*sunlit(pt,L)*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            // Sample the same cloudy sky as the water column. Keep the
            // overhead scattering term for aerated water on vertical faces.
            "    vec3 overhead=vec3(0);\n"
            "    if(waterSky()){\n"
            "        vec3 up=vec3(0,1,0);\n"
            "        vec3 skyDir=normalize(N+up);\n"
            "        float w=.5*(1.+N.y)*sunlit(pt,skyDir);\n"
            "        if(w>0.)incident+=skySample(pt,skyDir,L)*w;\n"
            "        float visible=sunlit(pt,up);\n"
            "        if(visible>0.)overhead=skySample(pt,up,L)*visible;\n"
            "    }\n"
            // Advect density downwards and suppress subpixel streaks at range.
            "    float footprint=distance(P,pc.eye.xyz)/float(textureSize(surface,0).y);\n"
            "    vec3 q=vec3(P.x,P.y+pc.opts.y*6.,P.z)*vec3(.8,.12,.8);\n"
            "    float coarse=cloudNoise(q);\n"
            "    float fine=cloudNoise(q*3.1+vec3(0,pc.opts.y*.25,0));\n"
            "    float density=mix(coarse,fine,.35*(1.-smoothstep(.1,.45,footprint)));\n"
            "    float foam=mix(.5,smoothstep(.22,.74,density),1.-smoothstep(.4,1.4,footprint));\n"
            "    return mix(vec3(.18,.4,.52),vec3(.82,.94,.98),foam)*mix(incident,overhead,.4);\n"
            "}\n"
            "// Only a candidate bank requests a short normal-to-water depth ray.\n"
            "// Refracted triangle normals are not a stable shoreline coordinate.\n"
            "// Integer lattice addressing makes adjacent cells share exact corners,\n"
            "// even far from the origin. Keep the 24 most significant bits.\n"
            "vec4 shoreCorners(uint cell){\n"
            "    const uint X=0x9e3779b9u,Y=0x68bc21ebu;\n"
            "    uvec4 h=cell+uvec4(0u,X,Y,X+Y);\n"
            "    h=(h^(h>>16))*0x7feb352du;\n"
            "    h=(h^(h>>15))*0x846ca68bu;\n"
            "    return vec4((h^(h>>16))>>8)*(1./16777216.);\n"
            "}\n"
            "float shoreNoise(vec3 p){\n"
            "    uvec3 i=uvec3(ivec3(floor(p)));\n"
            "    const uint Z=0x02e5be93u;\n"
            "    uint cell=i.x*0x9e3779b9u+i.y*0x68bc21ebu+i.z*Z;\n"
            "    vec3 u=fract(p);u=u*u*(3.-2.*u);\n"
            "    vec4 h=mix(shoreCorners(cell),shoreCorners(cell+Z),u.z);\n"
            "    return mix(mix(h.r,h.g,u.x),mix(h.b,h.a,u.x),u.y);\n"
            "}\n"
            "vec2 shoreWind(vec2 xz){return mat2(.8,.6,-.6,.8)*xz;}\n"
            "float shoreSet(vec2 q,float t){return shoreNoise(vec3(q*.68,.095*t));}\n"
            "float shorePhase(float wash,float t){return fract(t*.245+.62*wash);}\n"
            "float breakerCover(vec3 P,vec2 bed,float footprint,out float damp){damp=0.;\n"
            "    if(footprint>=.24)return 0.;\n"
            "    const vec3 up=vec3(0,1,0);\n"
            "    uint id;float dist,visibility;\n"
            "    float contact=(1.-smoothstep(.015,.095,bed.x))*(1.-smoothstep(.3,.72,bed.y));\n"
            "    // An oblique refracted ray can pass beside a shallow lip.\n"
            "    // Probe vertically before any noise work, even over a drop-off.\n"
            "    bool bankHit=trace(P+.012*up,-up,.466,false,id,dist,visibility);\n"
            "    if(!bankHit && contact<=0.)return 0.;\n"
            "    float t=pc.opts.y;\n"
            "    vec2 q=shoreWind(P.xz);\n"
            "    float wash=shoreSet(q,t);\n"
            "    float eddy=shoreNoise(vec3(q*3.1+vec2(.10*t,1.35*wash),.47*t));\n"
            "    float activity=smoothstep(.32,.61,.77*wash+.23*eddy);\n"
            "    float reach=1.-smoothstep(.095,.24,footprint);\n"
            "    float wall=.24*contact*activity*reach;\n"
            "    if(!bankHit)return wall;\n"
            "    float h=max(dist-.012,0.);\n"
            "    if(h>=.45)return wall;\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    vec3 a=uintBitsToFloat(mesh.v[id].xyz);\n"
            "    vec3 fn=cross(uintBitsToFloat(mesh.v[id+1].xyz)-a,uintBitsToFloat(mesh.v[id+2].xyz)-a);\n"
            "    float ny=abs(fn.y)*inversesqrt(max(dot(fn,fn),1e-20));\n"
            "    // Keep prop tops and nearly vertical walls out of the breaking wave.\n"
            "    float slope=smoothstep(.40,.70,ny)*(1.-smoothstep(.9995,.99998,ny));\n"
            "    if(slope<=0.)return wall;\n"
            "    float phase=shorePhase(wash,t);\n"
            "    float front=.274-.293*phase+.181*(eddy-.5);\n"
            "    float spread=min(.070,footprint*.48);\n"
            "    float x=h-front;\n"
            "    float crest=1.-smoothstep(.007,.062+spread,abs(x));\n"
            "    float tail=smoothstep(-.02,.04,x)*(1.-smoothstep(.06,.19,x));\n"
            "    float detail=1.-smoothstep(.018,.070,footprint);\n"
            "    vec2 spun=mat2(.28,.96,-.96,.28)*q;\n"
            "    float curl=eddy,grain=eddy;\n"
            "    if(detail>0.){\n"
            "        curl=mix(eddy,shoreNoise(vec3(spun*5.45+vec2(.73*wash,1.47*eddy),.38*t)),detail);\n"
            "        grain=mix(eddy,shoreNoise(vec3(q*11.3+vec2(2.5*curl-.94*eddy,1.8*eddy+wash),.57*t)),detail);\n"
            "    }\n"
            "    float fine=1.-smoothstep(.007,.021,footprint);\n"
            "    float bubbles=grain;\n"
            "    if(fine>0.)bubbles=mix(grain,shoreNoise(vec3(spun*27.+vec2(1.7*grain,.86*eddy),.59*t)),fine);\n"
            "    float fray=mix(grain,bubbles,.25);\n"
            "    float set=shoreNoise(vec3(q*1.48+23.,t*.38));\n"
            "    float openPatch=smoothstep(.32,.68,.44*set+.31*eddy+.25*curl);\n"
            "    float holes=smoothstep(.15,.55,mix(curl,fray,.74));\n"
            "    float lace=1.-smoothstep(.020,.127+.030*(1.-detail),abs(mix(curl,fray,.83)-.53));\n"
            "    float lobe=smoothstep(.22,.56,.41*wash+.35*eddy+.24*curl)*smoothstep(.14,.49,set);\n"
            "    float broken=smoothstep(.00,.14,phase)*(1.-smoothstep(.80,1.,phase))*crest*(.015+.985*lobe)*(.19+.81*holes)*(.84+.16*smoothstep(.18,.67,bubbles));\n"
            "    float froth=.67*tail*lace*(.12+.88*activity)*smoothstep(.00,.14,phase)*(1.-smoothstep(.84,1.,phase))+.18*(1.-smoothstep(.0,.13,h))*holes*activity;\n"
            "    float swash=1.-smoothstep(.0,.178,h);\n"
            "    // Previous foamy wash recedes toward the next advancing crest.\n"
            "    float back=1.-smoothstep(.025,.155,abs(h-.020-.104*phase+.065*(grain-.5)));\n"
            "    float dissipate=smoothstep(0.,.20,phase)*(1.-smoothstep(.68,1.,phase));\n"
            "    froth+=.48*back*dissipate*lace*(.18+.82*activity);\n"
            "    froth+=.25*swash*lace*(.20+.80*holes);\n"
            "    // The top of the wet bed loses diffuse return as it does above the waterline.\n"
            "    // Preserve Fresnel reflection of sky and lamps at the interface.\n"
            "    damp=(.38+.17*wash)*(1.-smoothstep(.015,.245,h))*slope*reach;\n"
            "    float breakup=(1.-smoothstep(.36,.45,h))*smoothstep(.001,.025+.5*spread,h);\n"
            "    return max(wall,clamp((broken+froth*(.26+.74*openPatch))*slope*reach*breakup,0.,.94));\n"
            "}\n"
            "vec3 breakerLight(vec3 P,vec3 L){\n"
            "    vec3 up=vec3(0,1,0),pt=P+.015*up;\n"
            "    vec3 light=pc.dims.rgb*(max(L.y,0.)*sunlit(pt,L)*cloudShadow(P,L,texelFetch(weather,ivec2(0),0).yz)/pi);\n"
            "    if(waterSky()){\n"
            "        float visible=sunlit(pt,up);\n"
            "        if(visible>0.)light+=visible*skySample(pt,up,L);\n"
            "    }\n"
            "    return vec3(.90,.95,.97)*light;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    float dz=z-texelFetch(dep,p,0).r;if(!(dz>0.))discard;\n"
            "    vec3 P=positionAt(p);\n"
            "    ivec2 x=ivec2(1,0),y=ivec2(0,1);\n"
            "    vec3 a=P-positionAt(p-x),b=positionAt(p+x)-P;\n"
            "    vec3 c=P-positionAt(p-y),d=positionAt(p+y)-P;\n"
            "    vec3 g=cross(dot(a,a)<dot(b,b)?a:b,dot(c,c)<dot(d,d)?c:d);\n"
            "    vec3 N=vec3(0,1,0);\n"
            "    vec3 V=normalize(pc.eye.xyz-P),L=normalize(pc.sun.xyz);\n"
            "    float nv=dot(N,V);\n"
            "    float bankFirst=texelFetch(weather,ivec2(3,0),0).x;\n"
            "    if(bankFirst>0.)retainedStart=3u*uint(bankFirst);\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            // At a shoreline the water and terrain may differ by just one
            // reversed depth step. Confirm the triangle instead of dropping
            // those samples or treating a discontinuity as a waterfall.
            "    if(dz<=1e-7||nv<=0.||!(g.y*g.y>.96*dot(g,g))){\n"
            "        vec3 face;\n"
            "        if(!capturedWater(P,V,face))discard;\n"
            "        if(face.y*face.y<=.96){color=vec4(foamLight(P,face,L),1.);return;}\n"
            "        if(nv<=0.)discard;\n"
            "    }\n"
            "    vec3 H=waterNormal(P.xz,(dot(a,a)<dot(b,b)?a:b).xz,(dot(c,c)<dot(d,d)?c:d).xz,V);\n"
            "    bool hit;\n"
            "    vec3 reflected=mirror(P+.008*N,reflect(-V,H),L,hit);\n"
            "    float footprint=sqrt(max(min(dot(a,a),dot(b,b)),min(dot(c,c),dot(d,d))));\n"
            "    float shelf;vec2 bed;\n"
            "    vec3 through=submerged(P,refract(-V,H,eta),N,L,footprint,shelf,bed);\n"
            "    vec3 combined=mix(through,reflected,dielectric(clamp(dot(H,V),0.,1.)));\n"
            "    if(fract(pc.dims.w*4.)>.25 && (int(pc.dims.w)&2)!=0){\n"
            "        float damp;\n"
            "        float cover=breakerCover(P,bed,footprint,damp);\n"
            "        combined=mix(through*(1.-damp),reflected,dielectric(clamp(dot(H,V),0.,1.)));\n"
            "        if(cover>.008){\n"
            "            vec3 lit=breakerLight(P,L);\n"
            "            combined=mix(combined,lit,cover);\n"
            "        }\n"
            "    }\n"
            "    color=vec4(combined,1.);\n"
            "}\n";
    }
    if (!strcmp(name, "world.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_LIVE_ONLY\n"
            "uint lastTriangle=0xffffffffu;\n"
            "#define WORLD_PROXY_DEPTH\n"
            "#define WORLD_RETAINED_BANKS\n"
            WORLD_QUERY
            "layout(binding=3) uniform sampler2D clouds;\n"
            "layout(binding=4) uniform sampler2D weather;\n"
            "int apertures(){\n"
            "    return texelFetch(weather,ivec2(3,0),0).z>0.?int(texelFetch(weather,ivec2(2,0),0).w):0;\n"
            "}\n"
            "bool outside(vec3 P, vec3 D, int count){\n"
            "    for(int i=0;i<count;i++){\n"
            "        vec4 c=texelFetch(clouds,ivec2(0,i),0);\n"
            "        int a=int(c.w);\n"
            "        if(abs(D[a])<1e-6)continue;\n"
            "        float t=(c[a]-P[a])/D[a];\n"
            "        vec3 q=abs(P+D*t-c.xyz);\n"
            "        vec3 h=texelFetch(clouds,ivec2(1,i),0).xyz;\n"
            "        if(t>0.&&q.y<h.y&&q[2-a]<h[2-a])return true;\n"
            "    }\n"
            "    return count==0;\n"
            "}\n"
            "float transmittance(vec3 P){\n"
            "    vec4 tr=texelFetch(weather,ivec2(0),0);\n"
            "    if(tr.x==0.)return cloudShadow(P,normalize(pc.sun.xyz),tr.yz);\n"
            "    vec2 fade=texelFetch(weather,ivec2(1,0),0).xy;\n"
            "    float amount=texelFetch(weather,ivec2(2,0),0).x;\n"
            "    vec2 uv=fract(P.xz*tr.xy+tr.zw);\n"
            "    float t=textureLod(clouds,uv,0.).r;\n"
            "    float d=distance(P,pc.eye.xyz);\n"
            "    float a=clamp((fade.y-d)/max(.001,fade.y-fade.x),0.,1.);\n"
            "    return mix(1.,t,clamp(amount*a,0.,1.));\n"
            "}\n"
            "void main(){\n"
            "    ivec2 pixel=ivec2(gl_FragCoord.xy);\n"
            "    color=vec4(1.);\n"
            "    ivec2 p=clamp(ivec2(gl_FragCoord.xy*pc.dims.zw/pc.dims.xy),ivec2(0),textureSize(dep,0)-1);\n"
            "    vec2 uv=(vec2(p)+.5)/pc.dims.zw;\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1.,-1.),z,1.);\n"
            "    bool contact=(int(abs(pc.opts.y))&64)!=0;\n"
            "    vec3 P=h.xyz/(abs(h.w)<1e-6?1.:h.w);\n"
            "    vec3 dx=vec3(0),dy=vec3(0);\n"
            "    // Evaluate the derivatives before any lanes leave on sky pixels.\n"
            "    if(contact){dx=dFdxFine(P);dy=dFdyFine(P);}\n"
            "    if(z<=0.||abs(h.w)<1e-6)return;\n"
            "    float dist=length(P-pc.eye.xyz);\n"
            "    \n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.) n.xy=(1.-abs(e.yx))*sign(e.xy);\n"
            "    n=normalize(n);\n"
            "    vec3 L=normalize(pc.sun.xyz);\n"
            "    if(dot(n,L)<0.)n=-n;\n"
            "    vec3 origin=P+n*(.008+.00035*dist)+L*.005;\n"
            "    if(contact){\n"
            "        // Use the geometric plane only for a continuous patch. The\n"
            "        // shading normal can be tilted substantially by normal maps.\n"
            "        float span=.02+.007*dist;\n"
            "        vec3 face=cross(dx,dy);\n"
            "        if(dot(face,face)>1e-18&&max(dot(dx,dx),dot(dy,dy))<span*span){\n"
            "            face=normalize(face);\n"
            "            if(dot(face,L)<0.)face=-face;\n"
            "            if(dot(face,n)>.55){\n"
            "                float scale=max(max(abs(P.x),abs(P.y)),abs(P.z));\n"
            "                float bias=max(.0015+.000065*dist,scale*7.2e-7);\n"
            "                origin=P+face*bias+L*.001;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    // Move to the near side of the reversed D24 quantization interval.\n"
            "    // The projected depth step grows quadratically with view distance.\n"
            "    if((int(abs(pc.opts.y))&128)!=0&&dist>70.){\n"
            "        vec4 nearH=h+pc.invVP[2]*(.5/16777215.);\n"
            "        if(abs(nearH.w)>1e-6){\n"
            "            vec3 delta=nearH.xyz/nearH.w-P;\n"
            "            origin+=delta*(smoothstep(70.,130.,dist)*min(1.,.003*dist/max(length(delta),1e-7)));\n"
            "        }\n"
            "    }\n"
            "    vec3 T=normalize(cross(L,abs(L.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "    vec3 B=cross(L,T);\n"
            "    float phase=6.283185*fract(fract(abs(pc.opts.y))+52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n"
            "    float hits=0.;\n"
            "    float bankFirst=texelFetch(weather,ivec2(3,0),0).x;\n"
            "    if(bankFirst>0.)retainedStart=3u*uint(bankFirst);\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            "    if(pc.opts.y<0.)lastTriangle=retainedStart;\n"
            "    int taps=clamp(int(abs(pc.opts.y))&63,1,32);\n"
            "    for(int i=0;i<taps;i++){\n"
            "        float theta=phase+float(i)*2.39996323;\n"
            "        vec3 dir=L+abs(pc.opts.x)*sqrt((float(i)+.5)/float(taps))*(cos(theta)*T+sin(theta)*B);\n"
            "        hits+=outside(origin,dir,apertures())?1.-sunlit(origin,dir):1.;\n"
            "    }\n"
            "    float visibility=(1.-hits/float(taps))*transmittance(P);\n"
            "    color=vec4(vec3(visibility),1.);\n"
            "}\n";
    }
    if (!strcmp(name, "bounce.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            WORLD_CLOUD_DENSITY
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_PROXY_DEPTH\n"
            "#define WORLD_LANTERN\n"
            "#define WORLD_RETAINED_BANKS\n"
            WORLD_QUERY
            "layout(binding=3) uniform sampler2D clouds;\n"
            "layout(binding=4) uniform sampler2D weather;\n"
            "int apertures(){\n"
            "    return texelFetch(weather,ivec2(3,0),0).z>0.?int(texelFetch(weather,ivec2(2,0),0).w):0;\n"
            "}\n"
            "bool outside(vec3 P, vec3 D, int count){\n"
            "    for(int i=0;i<count;i++){\n"
            "        vec4 c=texelFetch(clouds,ivec2(0,i),0);\n"
            "        int a=int(c.w);\n"
            "        if(abs(D[a])<1e-6)continue;\n"
            "        float t=(c[a]-P[a])/D[a];\n"
            "        vec3 q=abs(P+D*t-c.xyz);\n"
            "        vec3 h=texelFetch(clouds,ivec2(1,i),0).xyz;\n"
            "        if(t>0.&&q.y<h.y&&q[2-a]<h[2-a])return true;\n"
            "    }\n"
            "    return count==0;\n"
            "}\n"
            "float transmittance(vec3 P){\n"
            "    vec4 tr=texelFetch(weather,ivec2(0),0);\n"
            "    if(tr.x==0.)return cloudShadow(P,normalize(pc.sun.xyz),tr.yz);\n"
            "    vec2 fade=texelFetch(weather,ivec2(1,0),0).xy;\n"
            "    float amount=texelFetch(weather,ivec2(2,0),0).x;\n"
            "    vec2 uv=fract(P.xz*tr.xy+tr.zw);\n"
            "    float t=textureLod(clouds,uv,0.).r;\n"
            "    float d=distance(P,pc.eye.xyz);\n"
            "    float a=clamp((fade.y-d)/max(.001,fade.y-fade.x),0.,1.);\n"
            "    return mix(1.,t,clamp(amount*a,0.,1.));\n"
            "}\n"
            "layout(binding=2) uniform sampler2D albedo;\n"
            "layout(binding=5) uniform sampler2D scattered;\n"
            "layout(binding=6) uniform sampler2D emitters;\n"
            "layout(binding=7) uniform sampler2D radiance;\n"
            "#define WORLD_LIGHT_COUNT ((int(pc.opts.y)&65535)>>5)\n"
            WORLD_BRDF_GLSL
            WORLD_SKY_GLSL
            WORLD_CLOUD_VIEW
            "// Balance the diffuse and rectangular sampling densities in solid angle.\n"
            "// The squared heuristic bounds weights even when the surface touches glass.\n"
            "// Both samplers must evaluate every rectangle covering this direction.\n"
            "float portalDensity(vec3 P,vec3 D,int count,int selected,float selectedPdf){\n"
            "    float pdf=selectedPdf;\n"
            "    for(int i=0;i<count;i++){\n"
            "        if(i==selected)continue;\n"
            "        vec4 c=texelFetch(clouds,ivec2(0,i),0);\n"
            "        int a=int(c.w);\n"
            "        if(abs(D[a])<1e-6)continue;\n"
            "        float t=(c[a]-P[a])/D[a];\n"
            "        vec3 q=abs(P+D*t-c.xyz);\n"
            "        vec4 h=texelFetch(clouds,ivec2(1,i),0);\n"
            "        if(t>0.&&q.y<h.y&&q[2-a]<h[2-a])pdf+=t*t/(abs(D[a])*h.w);\n"
            "    }\n"
            "    return pdf/float(count);\n"
            "}\n"
            "float portalMIS(vec3 P,vec3 D,float density,int count){\n"
            "    if(count==0)return 1.;\n"
            "    float pdf=portalDensity(P,D,count,-1,0.);\n"
            "    if(pdf<=0.)return 0.;\n"
            "    return density*density/max(1e-15,density*density+pdf*pdf);\n"
            "}\n"
            "float glossPdf(vec3 N,vec3 V,vec3 D,float alpha){\n"
            "    float nh=clamp(dot(N,normalize(D+V)),0.,1.);\n"
            "    float nv=max(0.,dot(N,V)),a2=alpha*alpha;\n"
            "    float den=(1.-nh*nh)+nh*nh*a2;\n"
            "    return a2/(6.2831853*den*den*(nv+smithRoot(nv,a2)));\n"
            "}\n"
            "vec3 decodeGlow(uint g){\n"
            "    return vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
            "}\n"
            "int glossySamples(int count,int flags,float rough,float metal){\n"
            "    bool polished=rough<.25 || (metal>.50 && rough<.50);\n"
            "    return (flags&512)!=0 && count==1 && polished ? 2 : count;\n"
            "}\n"
            "float emitterPick(vec2 band,float xi,float total){\n"
            "    return (band.x+xi)*band.y*total;\n"
            "}\n"
            "float lightPdf(uvec4 entry,float total,float d2,float cosine){\n"
            "    float projected=uintBitsToFloat(entry.y)*cosine;\n"
            "    return uintBitsToFloat(entry.z)*d2/max(1e-20,total*projected);\n"
            "}\n"
            "float emitterWeight(float pdf,float bsdf){\n"
            "    return pdf/max(1e-20,pdf*pdf+bsdf*bsdf);\n"
            "}\n"
            "float hitWeight(float pdf,float bsdf){\n"
            "    return bsdf*bsdf/max(1e-20,bsdf*bsdf+pdf*pdf);\n"
            "}\n"
            "// Keep the spiral's angular offset independent of the radial strata.\n"
            "// Use a separate stream per path so branching on one path cannot\n"
            "// shift the diffuse directions sampled by its neighbors.\n"
            "float radialShift(uint key){\n"
            "    uint state=key^0x21f0aaadu;\n"
            "    return min(random01(state),.99999994);\n"
            "}\n"
            "vec2 diffuseStep(inout uint state){\n"
            "    float angle=random01(state);\n"
            "    float radius=random01(state);\n"
            "    return min(vec2(angle,radius),vec2(.99999994));\n"
            "}\n"
            "float continuationWeight(float peak,float threshold,float xi){\n"
            "    if(!(peak>0.))return 0.;\n"
            "    float survive=clamp(peak/threshold,.25,1.);\n"
            "    return xi<survive?1./survive:0.;\n"
            "}\n"
            "// Next-event estimation for triangles whose intrinsic emission was observed.\n"
            "// The static cache supplies the proposal, never the lit scene color.\n"
            "vec2 emitterBand=vec2(0.,1.);\n"
            "bool useLampShell=false, fabricSources=false;\n"
            "float proposalPeak;\n"
            "uint proposalTable(Mesh lights,vec3 p,inout float total){\n"
            "    if((lights.v[1].w&0x80000000u)==0u)return 2u;\n"
            "    bool fine=(lights.v[1].w&0x40000000u)!=0u;\n"
            "    float size=fine?2.:6.;\n"
            "    int side=fine?16:8;\n"
            "    ivec2 tile=ivec2(floor(p.xz/size)-floor(pc.eye.xz/size))+side/2;\n"
            "    if(any(lessThan(tile,ivec2(0)))||any(greaterThanEqual(tile,ivec2(side))))return 2u;\n"
            "    uint row=268290u+uint(tile.x+side*tile.y)*(fine?1024u:14337u);\n"
            "    float localPower=uintBitsToFloat(lights.v[row].z);\n"
            "    if(!(localPower>0.))return 2u;\n"
            "    total=localPower;\n"
            "    return row+1u;\n"
            "}\n"
            "uvec4 sampledEntry(Mesh lights,uint start,uint id){\n"
            "    uvec4 e=lights.v[start+id];\n"
            "    // Use the interval actually searched, including quantization of\n"
            "    // very dim sources. Both MIS techniques need the same probability.\n"
            "    float lower=id==0u?0.:uintBitsToFloat(lights.v[start+id-1u].w);\n"
            "    e.z=floatBitsToUint(max(0.,uintBitsToFloat(e.w)-lower));\n"
            "    return e;\n"
            "}\n"
            "vec3 proposeEmitter(Mesh mesh,Mesh lights,uint count,float total,vec3 P,vec3 N,\n"
            "                    vec3 V,vec3 f,float width,inout uint rng,out vec4 ray){\n"
            "    ray=vec4(0);\n"
            "    uint tableStart=proposalTable(lights,P,total);\n"
            "    float pick=emitterPick(emitterBand,random01(rng),total);\n"
            "    uint lo=0u,hi=count-1u;\n"
            "    while(lo<hi){\n"
            "        uint mid=(lo+hi)>>1;\n"
            "        if(uintBitsToFloat(lights.v[tableStart+mid].w)<=pick)lo=mid+1u;\n"
            "        else hi=mid;\n"
            "    }\n"
            "    uvec4 entry=sampledEntry(lights,tableStart,lo);\n"
            "    uint i=entry.x;\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 b=uintBitsToFloat(mesh.v[i+1].xyz)-a,c=uintBitsToFloat(mesh.v[i+2].xyz)-a;\n"
            "    float u=sqrt(random01(rng)),v=random01(rng);\n"
            "    vec2 sampleUV=u*vec2(1.-v,v);\n"
            "    uint cells=glowCells(mesh,i);\n"
            "    if((mesh.v[i+2].w&0x400000u)!=0u){\n"
            "        uint offset=43010u+2u*lo;\n"
            "        uvec4 m0=lights.v[offset],m1=lights.v[offset+1u];\n"
            "        ivec4 c0=bitCount(m0),c1=bitCount(m1);\n"
            "        ivec4 bins=c0+c1;\n"
            "        int n=bins.x+bins.y+bins.z+bins.w;\n"
            "        int rank=min(n-1,int(random01(rng)*float(n)));\n"
            "        int word=0;\n"
            "        for(;word<7;word++){\n"
            "            int length=word<4?c0[word]:c1[word-4];\n"
            "            if(rank<length)break;\n"
            "            rank-=length;\n"
            "        }\n"
            "        uint bits=word<4?m0[word]:m1[word-4];\n"
            "        for(int j=0;j<rank;j++)bits&=bits-1u;\n"
            "        int k=word*32+findLSB(bits);\n"
            "        vec2 cell=vec2(k&15,k>>4);\n"
            "        sampleUV+=cell;\n"
            "        if(cell.x+cell.y>=16.)sampleUV=16.-sampleUV;\n"
            "        sampleUV/=16.;\n"
            "    }else if(cells!=0u){\n"
            "        // Uniform point on the occupied fraction. The PDF uses its area.\n"
            "        int n=bitCount(cells);\n"
            "        int selectCell=min(n-1,int(random01(rng)*float(n)));\n"
            "        for(int j=0;j<selectCell;j++)cells&=cells-1u;\n"
            "        int k=findLSB(cells);\n"
            "        vec2 cell=vec2(k&3,k>>2);\n"
            "        sampleUV+=cell;\n"
            "        if(cell.x+cell.y>=4.)sampleUV=4.-sampleUV;\n"
            "        sampleUV*=.25;\n"
            "    }\n"
            "    vec3 hit=a+b*sampleUV.x+c*sampleUV.y;\n"
            "    vec3 delta=hit-P;\n"
            "    float r2=dot(delta,delta);\n"
            "    if(!(r2>.0004)||dot(N,delta)<=0.)return vec3(0);\n"
            "    float d=sqrt(r2);\n"
            "    vec3 L=delta/d;\n"
            "    float cosine=abs(dot(normalize(cross(b,c)),L));\n"
            "    if(cosine<1e-5)return vec3(0);\n"
            "    float pdf=lightPdf(entry,total,r2,cosine);\n"
            "    if(!(pdf>0.))return vec3(0);\n"
            "    float nl=dot(N,L);\n"
            "    float bsdf=width>0.?glossPdf(N,V,L,width):nl/3.14159265;\n"
            "    vec3 brdf=width>0.?microfacet(N,V,L,f,width):vec3(1./3.14159265);\n"
            "    // Large, partially visible surfaces must pass a second material\n"
            "    // test at the chosen point. The mask only proposes an area to sample.\n"
            "    bool screenOnly=(mesh.v[i+2].w&0x800000u)!=0u;\n"
            "    vec3 E=screenOnly?vec3(0):decodeGlow(mesh.v[i+1].w&0xffffffu);\n"
            "    vec4 clip=proxyVP*vec4(hit-pc.eye.xyz,1.);\n"
            "    vec2 st=clip.xy/max(clip.w,1e-6)*vec2(.5,-.5)+.5;\n"
            "    // Geometry-calibrated shades already carry their emitted radiance.\n"
            "    if(!fabricSources&&clip.w>0.&&all(greaterThan(st,vec2(0)))&&all(lessThan(st,vec2(1)))){\n"
            "        vec4 h=pc.invVP*vec4(clip.xy/clip.w,textureLod(dep,st,0.).r,1.);\n"
            "        if(abs(h.w)>1e-6&&distance(h.xyz/h.w,hit)<(screenOnly?.012+.001*clip.w:.04+.003*clip.w))\n"
            "            E=texelFetch(radiance,ivec2(st*vec2(textureSize(dep,0))),0).rgb;\n"
            "    }\n"
            "    proposalPeak=max(E.r,max(E.g,E.b));\n"
            "    ray=vec4(L,d-.004);\n"
            "    return E*brdf*(nl*emitterWeight(pdf,bsdf));\n"
            "}\n"
            "// Resample several unoccluded estimates before tracing one shadow ray.\n"
            "// Conditional on this set, the weighted selection recovers its average,\n"
            "// so the original pointwise MIS weights remain paired with BRDF hits.\n"
            "vec3 sampleEmitter(Mesh mesh,Mesh lights,uint count,float total,vec3 P,vec3 N,\n"
            "                   vec3 V,vec3 f,float width,inout uint rng,int candidates){\n"
            "    vec4 chosen=vec4(0);\n"
            "    vec3 contribution=vec3(0);\n"
            "    float sum=0.,selected=0.;\n"
            "    bool compactSource=false;\n"
            "    for(int k=0;k<candidates;k++){\n"
            "        vec4 ray;\n"
            "        vec3 estimate=proposeEmitter(mesh,lights,count,total,P,N,V,f,width,rng,ray);\n"
            "        float weight=dot(estimate,vec3(.2126,.7152,.0722));\n"
            "        if(!(weight>0.)||isinf(weight))continue;\n"
            "        sum+=weight;\n"
            "        if(selected==0.||random01(rng)*sum<weight){\n"
            "            selected=weight;\n"
            "#ifdef WORLD_LANTERN\n"
            "            compactSource=useLampShell&&proposalPeak>10.;\n"
            "#endif\n"
            "            chosen=ray;\n"
            "            contribution=estimate;\n"
            "        }\n"
            "    }\n"
            "    if(!(selected>0.))return vec3(0);\n"
            "    uint id;float dist,visible;\n"
            "#ifdef WORLD_LANTERN\n"
            "    lampConnection=compactSource;\n"
            "#endif\n"
            "    trace(P,chosen.xyz,chosen.w,true,id,dist,visible);\n"
            "#ifdef WORLD_LANTERN\n"
            "    lampConnection=false;\n"
            "#endif\n"
            "    return contribution*(visible*(sum/selected)/float(candidates));\n"
            "}\n"
            "vec3 incoming(vec3 P,vec3 N,vec3 L,int count,vec3 xi,vec3 V,vec3 f,float alpha){\n"
            "    int i=min(count-1,int(xi.z*count));\n"
            "    vec4 c=texelFetch(clouds,ivec2(0,i),0),a=texelFetch(clouds,ivec2(1,i),0);\n"
            "    vec3 delta=c.xyz+a.xyz*(2.*xi.xyx-1.)-P;\n"
            "    float r2=dot(delta,delta);\n"
            "    if(r2<1e-5||delta.y<=0.||dot(N,delta)<=0.)return vec3(0);\n"
            "    vec3 D=delta*inversesqrt(r2);\n"
            "    // Include the sampled rectangle analytically, even at a rounded edge.\n"
            "    float cosine=abs(D[int(c.w)]);\n"
            "    if(cosine<1e-6)return vec3(0);\n"
            "    float inversePdf=1./portalDensity(P,D,count,i,r2/(cosine*a.w));\n"
            "    float nl=max(dot(N,D),0.);\n"
            "    float ratio=nl*inversePdf/3.14159265;\n"
            "    vec3 contribution=vec3(ratio);\n"
            "    if(alpha>0.){\n"
            "        vec3 H=normalize(V+D);\n"
            "        float nv=max(0.,dot(N,V)),nh=clamp(dot(N,H),0.,1.);\n"
            "        float a2=alpha*alpha,b=(1.-nh*nh)+nh*nh*a2;\n"
            "        float sv=smithRoot(nv,a2);\n"
            "        float ndf=a2/(3.14159265*b*b);\n"
            "        ratio=ndf*inversePdf/(2.*(nv+sv));\n"
            "        contribution=fresnel(f,dot(V,H))*(.5*nl*ndf*inversePdf/max(1e-8,nl*sv+nv*smithRoot(nl,a2)));\n"
            "    }\n"
            "    return cloudSky(P,D,L,pc.dims.rgb,airLight(D,L),texelFetch(weather,ivec2(0),0).yz,8)*contribution/(1.+ratio*ratio)*sunlit(P,D);\n"
            "}\n"
            "void main(){\n"
            "    ivec2 pixel=ivec2(gl_FragCoord.xy);\n"
            "    color=vec4(0.);\n"
            "    ivec2 p=clamp(ivec2(gl_FragCoord.xy*((int(pc.opts.y)&1048576)!=0?1.:2.)),ivec2(0),textureSize(dep,0)-1);\n"
            "    vec2 uv=(vec2(p)+.5)/vec2(textureSize(dep,0));\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1.,-1.),z,1.);\n"
            "    if(z<=0.||abs(h.w)<1e-6)return;\n"
            "    vec3 P=h.xyz/h.w;\n"
            "    float dist=length(P-pc.eye.xyz);\n"
            "    \n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.) n.xy=(1.-abs(e.yx))*sign(e.xy);\n"
            "    n=normalize(n);\n"
            "    vec3 L=normalize(pc.sun.xyz);\n"
            "    if(dot(n,pc.eye.xyz-P)<0.)n=-n;\n"
            "    vec3 T=normalize(cross(n,abs(n.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "    vec3 B=cross(n,T);\n"
            "    vec3 origin=P+n*(.006+.00025*dist);\n"
            "    vec3 sum=vec3(0);\n"
            "    float occlusion=0., firstHit=0.;\n"
            "    Mesh mesh=Mesh(floatBitsToUint(pc.opts.zw));\n"
            "    mat4 vp=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            "    float bankFirst=texelFetch(weather,ivec2(3,0),0).x;\n"
            "    if(bankFirst>0.)retainedStart=3u*uint(bankFirst);\n"
            "    proxyVP=vp;\n"
            "    // A coprime stride preserves the phase set without near-repeating every second frame.\n"
            "    float phase=fract(pc.dims.w);\n"
            "    float anglePhase=pc.dims.w>=1.?fract(5.*phase):phase;\n"
            "    float seed=fract(anglePhase+52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n"
            "    float daylight=clamp(dot(pc.dims.xyz,vec3(.2126,.7152,.0722))/6.,0.,1.);\n"
            "    vec3 sky=mix(vec3(.006,.009,.018),vec3(.12,.17,.26),daylight);\n"
            "    float replaceSky=texelFetch(weather,ivec2(3,0),0).y;\n"
            "    vec3 environment=mix(vec3(.012,.018,.036),vec3(.46,.64,.92),daylight);\n"
            "    bool isolated=texelFetch(weather,ivec2(3,0),0).z>0.;\n"
            "    int windows=apertures();\n"
            "    bool air=isolated&&texelFetch(weather,ivec2(3,0),0).w>0.;\n"
            "    sky=mix(sky,environment,replaceSky);\n"
            "    int taps=clamp(int(pc.opts.y)&31,1,24);\n"
            "    uint rng=(uint(pixel.y)*65537u+uint(pixel.x))^uint(phase*4294967040.);\n"
            "    uint directionKey=rng^0x64fc29e1u;\n"
            "    float shift=isolated?radialShift(rng):fract(17.37*seed);\n"
            "    bool emission=(int(pc.opts.y)&65536)!=0;\n"
            "    bool secondary=(int(pc.opts.y)&2097152)!=0;\n"
            "    uvec4 parts=uvec4(max(vec4(0.),texelFetch(weather,ivec2(1,0),0)));\n"
            "    uvec2 addr=parts.xz|(parts.yw<<16);\n"
            "    Mesh lights=Mesh(addr);\n"
            "    uint lightCount=0u;\n"
            "    float lightPower=0.;\n"
            "    bool meshSources=emission&&isolated&&any(notEqual(addr,uvec2(0)));\n"
            "    if(meshSources){\n"
            "        lightCount=lights.v[1].y;\n"
            "        lightPower=uintBitsToFloat(lights.v[1].z);\n"
            "    }\n"
            "    bool meshLight=lightCount>0u&&lightPower>0.;\n"
            "    bool terminalLights=meshLight&&(int(pc.opts.y)&8388608)!=0;\n"
            "    int sampling=isolated?int(texelFetch(weather,ivec2(2,0),0).y):1;\n"
            "    useLampShell=(sampling&256)!=0;fabricSources=windows>0&&meshLight;\n"
            "    int candidates=clamp(sampling&15,1,8),connections=1+((sampling>>4)&15);\n"
            "    uint lightRng=rng^0xba34e159u;\n"
            "    int glossy=(int(pc.opts.y)>>17)&7;\n"
            "    vec3 V=normalize(pc.eye.xyz-P);\n"
            "    vec3 f=vec3(0);\n"
            "    float alpha=0.;\n"
            "    if(glossy>0){\n"
            "        vec4 mat=texelFetch(radiance,p,0);\n"
            "        float metal=clamp(emission?mat.a:mat.g,0.,1.);\n"
            "        vec4 base=texelFetch(albedo,p,0);\n"
            "        float rough=clamp(base.a,.045,1.);\n"
            "        alpha=rough*rough;\n"
            "        f=mix(vec3(.04*texelFetch(norms,p,0).a),base.rgb,metal);\n"
            // Spend a second sample on narrow lobes and polished metals.
            // Use the effective count for both stratification and averaging.
            "        glossy=glossySamples(glossy,sampling,rough,metal);\n"
            "        taps=glossy;\n"
            "    }\n"
            "    if((int(pc.opts.y)&4194304)!=0){\n"
            "        // Audit a separate set of primary diffuse connections. Classify\n"
            "        // by peak radiance, not by position or distance to the camera.\n"
            "        vec3 energy=vec3(0);\n"
            "        if(meshLight)for(int j=0;j<16;j++){\n"
            "            vec4 r;\n"
            "            vec3 c=proposeEmitter(mesh,lights,lightCount,lightPower,origin,n,V,vec3(0),0.,lightRng,r);\n"
            "            float y=dot(c,vec3(.2126,.7152,.0722));\n"
            "            if(!(y>0.)||isinf(y))continue;\n"
            "            uint id;float dist,visible;\n"
            "            lampConnection=useLampShell&&proposalPeak>10.;\n"
            "            bool hit=trace(origin,r.xyz,r.w,true,id,dist,visible);\n"
            "            lampConnection=false;\n"
            "            if(pc.opts.x==4.){\n"
            "                // Restore the endpoint offset used by the shadow ray.\n"
            "                vec3 endpoint=origin+(r.w+.004)*r.xyz;\n"
            "                vec4 clip=proxyVP*vec4(endpoint-pc.eye.xyz,1.);\n"
            "                bool outside=clip.w<=0.||any(greaterThan(abs(clip.xy),vec2(clip.w)));\n"
            "                if(outside)energy.rg+=y*vec2(1.-visible,visible);\n"
            "                else energy.b+=y*visible;\n"
            "            }else if(pc.opts.x>=2.){\n"
            "                if(!hit||proposalPeak<=10.)continue;\n"
            "                // The visibility query terminates at the first accepted\n"
            "                // blocker in traversal order. It may not be the closest.\n"
            "                uint tag=mesh.v[id].w>>24;\n"
            "                float gap=max(0.,r.w-dist);\n"
            "                int channel=pc.opts.x<3. ? (gap<.02?0:gap<.25?1:2) :\n"
            "                    (tag==253u?0:tag==254u&&(mesh.v[id+1].w&0xffffffu)!=0u?1:2);\n"
            "                energy[channel]+=y*(1.-visible);\n"
            "            }else if(proposalPeak>10.)energy.rg+=y*vec2(1.-visible,visible);\n"
            "            else energy.b+=y*visible;\n"
            "        }\n"
            "        energy/=16.;\n"
            "        color=vec4(pow(energy/(1.+energy),vec3(1./2.2)),1.);\n"
            "        return;\n"
            "    }\n"
            "    uint sourceRng=rng^0x75a8fc83u;\n"
            "    float radius=isolated?texelFetch(weather,ivec2(2,0),0).z:0.;\n"
            "    if(isolated){\n"
            "        int count=radius>0.?min(4,taps):1;\n"
            "        for(int i=0;i<count;i++)\n"
            "            sum+=localLight(origin,n,glossy>0?vec3(0):vec3(1),V,f,alpha,radius,sourceRng)*float(taps)/float(count);\n"
            "    }\n"
            "    for(int s=0;s<taps;s++){\n"
            "        float theta=6.283185*seed+float(s)*2.39996323;\n"
            "        float r=min(.99999994,(float(s)+shift)/float(taps));\n"
            "        uint directionState=directionKey+uint(s)*0x9e3779b9u;\n"
            "        vec3 D=n*sqrt(1.-r)+sqrt(r)*(cos(theta)*T+sin(theta)*B);\n"
            "        float density=max(dot(n,D),0.)/3.14159265;\n"
            "        vec3 xi=vec3(0);\n"
            "        vec3 throughput=vec3(1);\n"
            "        bool specular=glossy>0;\n"
            "        if(specular){\n"
            "            float q=(float(s)+random01(rng))/float(glossy);\n"
            "            D=glossyDirection(mat3(T,B,n),V,alpha,f,vec2(q,random01(rng)),throughput);\n"
            "        }\n"
            "        if(windows>0&&air){\n"
            "            xi.x=random01(rng);xi.y=random01(rng);xi.z=(float(s)+random01(rng))/float(taps);\n"
            "            sum+=incoming(origin,n,L,windows,xi,V,f,alpha);\n"
            "        }\n"
            "        if(meshLight){\n"
            "            // Average independent stratified estimates. A band's probability\n"
            "            // under the full emitter PDF is 1/N. The BRDF partner therefore\n"
            "            // keeps the original unstratified MIS weight, including for hits.\n"
            "            vec3 direct=vec3(0);\n"
            "            for(int j=0;j<connections;j++){\n"
            "                emitterBand=vec2(float(j),1./float(connections));\n"
            "                direct+=sampleEmitter(mesh,lights,lightCount,lightPower,origin,n,V,f,alpha,lightRng,candidates);\n"
            "            }\n"
            "            emitterBand=vec2(0.,1.);\n"
            "            sum+=direct/float(connections);\n"
            "        }\n"
            "        if(specular&&dot(D,n)<=0.)continue;\n"
            "        if((windows>0||meshLight)&&specular)density=glossPdf(n,V,D,alpha);\n"
            "        vec3 start=origin;\n"
            "        int bounces=clamp(int(pc.opts.x),1,6);\n"
            "        for(int b=0;b<=bounces;b++){\n"
            "            if(b==bounces&&!terminalLights){\n"
            "                if(air&&D.y>0.)sum+=throughput*cloudSky(start,D,L,pc.dims.rgb,airLight(D,L),texelFetch(weather,ivec2(0),0).yz,specular?14:6)*portalMIS(start,D,density,windows)*sunlit(start,D);\n"
            "                if(!isolated&&D.y>0.)sum+=throughput*sky*(.55+.45*D.y)*sunlit(start,D);\n"
            "                break;\n"
            "            }\n"
            "            uint i;float d,unused;\n"
            "            if(!trace(start,D,b==bounces?3000.:300.,false,i,d,unused)){\n"
            "                if(air&&D.y>0.){\n"
            "                    sum+=throughput*cloudSky(start,D,L,pc.dims.rgb,airLight(D,L),texelFetch(weather,ivec2(0),0).yz,specular?14:6)*portalMIS(start,D,density,windows);\n"
            "                }\n"
            "                if(!isolated&&b>0&&D.y>0.)sum+=throughput*sky*(.55+.45*D.y);\n"
            "                if(!isolated&&b==0&&D.y>0.)sum+=replaceSky*environment*(.55+.45*D.y);\n"
            "                break;\n"
            "            }\n"
            "            if(b==0){\n"
            "                if(!specular)occlusion+=exp(-d*2.5);\n"
            "                else if(firstHit==0.)firstHit=d;\n"
            "                if(specular&&air&&windows==0){\n"
            "                    float fog=reflectedHaze(start-pc.eye.xyz,D,d);\n"
            "                    if(fog>0.)sum+=throughput*airHorizon(D,L)*fog;\n"
            "                    throughput*=1.-fog;\n"
            "                }\n"
            "            }\n"
            "            vec3 hit=start+d*D;\n"
            "            vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "            vec3 hN=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "            if(dot(hN,D)>0.)hN=-hN;\n"
            "            vec3 rho=unpackUnorm4x8(mesh.v[i].w).rgb;\n"
            "            vec3 emitted=vec3(0);\n"
            "            float rough=0.,metal=0.,level=0.;\n"
            "            bool packed=(mesh.v[i].w>>24)==254u;\n"
            "            if(secondary&&packed){\n"
            "                uint code=mesh.v[i+2].w;\n"
            "                if((code&15u)>=2u){\n"
            "                    rough=max(.045,float((code&15u)-2u)/13.);\n"
            "                    metal=float((code>>4)&3u)/3.;\n"
            "                    level=float((code>>6)&3u)/3.;\n"
            "                }\n"
            "            }\n"
            "            bool requireProjection=packed&&(mesh.v[i+2].w&0x800000u)!=0u;\n"
            "            bool matched=false;\n"
            "            if(emission&&packed){\n"
            "                uint g=hitGlow(mesh,i,addr);\n"
            "                emitted=decodeGlow(g);\n"
            "            }\n"
            "            vec4 clip=vp*vec4(hit-pc.eye.xyz,1.);\n"
            "            vec2 st=clip.xy/max(clip.w,1e-6)*vec2(.5,-.5)+.5;\n"
            "            if(clip.w>0.&&all(greaterThan(st,vec2(0)))&&all(lessThan(st,vec2(1)))){\n"
            "                vec4 h2=pc.invVP*vec4(clip.xy/clip.w,textureLod(dep,st,0.).r,1.);\n"
            "                if(abs(h2.w)>1e-6&&distance(h2.xyz/h2.w,hit)<.04+.003*clip.w){\n"
            "                    ivec2 q=ivec2(st*vec2(textureSize(dep,0)));\n"
            "                    vec4 base=texelFetch(albedo,q,0);\n"
            "                    rho=base.rgb;\n"
            "                    // A nearby screen pixel can refine an observed emitter, but\n"
            "                    // must not light an unrelated triangle with no sampling PDF.\n"
            "                    matched=!requireProjection||distance(h2.xyz/h2.w,hit)<.012+.001*clip.w;\n"
            "                    if(emission&&!fabricSources&&matched&&(!meshSources||any(greaterThan(emitted,vec3(0)))))\n"
            "                        emitted=texelFetch(radiance,q,0).rgb;\n"
            "                    if(secondary){\n"
            "                        vec4 mat=texelFetch(radiance,q,0);\n"
            "                        metal=clamp(emission?mat.a:mat.g,0.,1.);\n"
            "                        rough=clamp(base.a,.045,1.);\n"
            "                        level=texelFetch(norms,q,0).a;\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "            if(requireProjection&&!matched)emitted=vec3(0);\n"
            "            if(meshLight&&packed){\n"
            "                uint lightId=(mesh.v[i+2].w>>8)&16383u;\n"
            "                if(lightId>0u&&lightId<=lightCount){\n"
            "                    float proposalSum=lightPower;\n"
            "                    uint tableStart=proposalTable(lights,start,proposalSum);\n"
            "                    uvec4 entry=sampledEntry(lights,tableStart,lightId-1u);\n"
            "                    float pdf=lightPdf(entry,proposalSum,d*d,abs(dot(hN,D)));\n"
            "                    emitted*=hitWeight(pdf,density);\n"
            "                }\n"
            "            }\n"
            "            sum+=throughput*emitted;\n"
            "            // The final segment can see both a lamp and the sky. Stop\n"
            "            // after its emitted radiance, before scattering another time.\n"
            "            if(b==bounces)break;\n"
            "            float nl=max(0.,dot(hN,L));\n"
            "            start=hit+.006*hN;\n"
            "            if(nl>0.)nl*=outside(start,L,windows)?sunlit(start,L)*transmittance(hit):0.;\n"
            "            vec3 wo=-D;\n"
            "            float width=rough*rough;\n"
            "            vec3 F0=mix(vec3(.04*level),rho,metal);\n"
            "            vec3 diffuse=rough>0.?rho*(1.-metal)*(1.-F0):clamp(rho,vec3(0),vec3(.85));\n"
            "            vec3 brdf=diffuse/3.141593;\n"
            "            if(nl>0.&&rough>0.)brdf+=microfacet(hN,wo,L,F0,width);\n"
            "            sum+=throughput*pc.dims.xyz*(nl*brdf);\n"
            "            if(isolated)sum+=throughput*localLight(start,hN,diffuse,wo,F0,width,radius,sourceRng);\n"
            "            // Select a continuation lobe once, then condition both window\n"
            "            // sampling and BRDF sampling on that same lobe.\n"
            "            bool shiny=false;\n"
            "            if(rough>0.){\n"
            "                vec3 r=fresnel(F0,dot(hN,wo));\n"
            "                float a=max(r.x,max(r.y,r.z)),broad=max(diffuse.x,max(diffuse.y,diffuse.z));\n"
            "                float prob=clamp(a/max(1.e-6,a+broad),.08,.95);\n"
            "                shiny=random01(rng)<prob;\n"
            "                throughput*=shiny?vec3(1./prob):diffuse/(1.-prob);\n"
            "            }else throughput*=diffuse;\n"
            "            if(windows>0&&air){\n"
            "                xi.x=random01(rng);xi.y=random01(rng);xi.z=random01(rng);\n"
            "                sum+=throughput*incoming(start,hN,L,windows,xi,wo,F0,shiny?width:0.);\n"
            "            }\n"
            "            if(meshLight&&(b+1<bounces||terminalLights)){\n"
            "                // Keep later primary paths identical in comparison runs.\n"
            "                // Give the terminal connection its own random sequence.\n"
            "                bool last=b+1==bounces;\n"
            "                uint state=last?(lightRng^0x9e3779b9u):lightRng;\n"
            "                sum+=throughput*sampleEmitter(mesh,lights,lightCount,lightPower,start,hN,wo,F0,shiny?width:0.,state,1);\n"
            "                if(!last)lightRng=state;\n"
            "            }\n"
            "            if(shiny){\n"
            "                vec3 tangent=normalize(cross(hN,abs(hN.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "                vec3 weight;\n"
            "                vec2 sampleUV;\n"
            "                sampleUV.x=random01(rng); sampleUV.y=random01(rng);\n"
            "                D=glossyDirection(mat3(tangent,cross(hN,tangent),hN),wo,width,F0,sampleUV,weight);\n"
            "                if(dot(hN,D)<=0.)break;\n"
            "                if(windows>0||meshLight)density=glossPdf(hN,wo,D,width);\n"
            "                throughput*=weight;\n"
            "                continue;\n"
            "            }\n"
            "            // A dim diffuse continuation can still see a very bright\n"
            "            // source. Dropping every such path loses its share of MIS.\n"
            "            float peak=max(max(throughput.r,throughput.g),throughput.b);\n"
            "            float threshold=glossy>0?.0001:.02;\n"
            "            if(peak<threshold){\n"
            "                if(!isolated||peak<=0.)break;\n"
            "                float scale=continuationWeight(peak,threshold,random01(rng));\n"
            "                if(scale==0.)break;\n"
            "                throughput*=scale;\n"
            "            }\n"
            "            vec3 u=normalize(cross(hN,abs(hN.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "            float a2=6.283185*fract(53.13*seed+float(b)*.43+float(s)*.61);\n"
            "            float r2=fract(37.19*seed+float(b)*.73+float(s)*.39);\n"
            "            if(isolated){\n"
            "                vec2 stepUV=diffuseStep(directionState);\n"
            "                a2=6.283185*stepUV.x;r2=stepUV.y;\n"
            "            }else if(windows>0){a2=random01(rng)*6.283185;r2=random01(rng);}\n"
            "            D=hN*sqrt(1.-r2)+sqrt(r2)*(cos(a2)*u+sin(a2)*cross(hN,u));\n"
            "            density=max(dot(hN,D),0.)/3.14159265;\n"
            "        }\n"
            "    }\n"
            "    color=vec4(sum/float(taps),glossy>0?firstHit:occlusion/float(taps));\n"
            "}\n";
    }
    if (!strcmp(name, "bounce_view.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(location=0) out vec4 color;\n"
            "void main(){\n"
            "    vec3 v=texelFetch(light,ivec2(gl_FragCoord.xy),0).rgb;\n"
            "    color=vec4(pow(max(v/(1.+v),vec3(0)),vec3(1./2.2)),1.);\n"
            "}\n";
    }
    if (!strcmp(name, "world_surface.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "layout(binding=2) uniform sampler2D albedo;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 prm;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 meta;\n"
            "void main(){\n"
            "    ivec2 p=min(ivec2(gl_FragCoord.xy*(all(equal(pc.dims.xy,pc.dims.zw))?1.:2.)),textureSize(dep,0)-1);\n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    float luma=dot(texelFetch(albedo,p,0).rgb,vec3(.2126,.7152,.0722));\n"
            "    meta=vec4(e,sqrt(max(luma,0.)),texelFetch(dep,p,0).r);\n"
            "}\n";
    }
    if (!strcmp(name, "world_finish.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D albedo;\n"
            "layout(binding=1) uniform sampler2D properties;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 prm;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 guide;\n"
            "void main(){\n"
            "    ivec2 p=min(ivec2(gl_FragCoord.xy*(all(equal(pc.dims.xy,pc.dims.zw))?1.:2.)),textureSize(albedo,0)-1);\n"
            "    vec4 a=texelFetch(albedo,p,0);\n"
            "    float metal=texelFetch(properties,p,0).g;\n"
            "    // The surface guide already stores luminance. Retain metallic chroma.\n"
            "    guide=vec4(a.a,metal,.5+.5*metal*(a.rb-a.gg));\n"
            "}\n";
    }
    if (!strcmp(name, "world_temporal.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(binding=1) uniform sampler2D surface;\n"
            "layout(binding=2) uniform sampler2D previous;\n"
            "layout(binding=3) uniform sampler2D oldSurface;\n"
            "layout(binding=4) uniform sampler2D finish;\n"
            "layout(binding=5) uniform sampler2D oldFinish;\n"
            "layout(push_constant) uniform Reprojection {mat4 toPrevious;vec4 dims;vec4 rayX,rayY,rayZ;} pc;\n"
            WORLD_NORMAL_GLSL
            WORLD_FINISH_GLSL
            "layout(location=0) out vec4 color;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy), size=textureSize(light,0);\n"
            "    color=texelFetch(light,p,0);\n"
            "    // Isolated transport has no AO multiplier. Reuse alpha for temporal\n"
            "    // luminance variance, keeping diffuse and glossy estimates separate.\n"
            "    bool moments=pc.dims.w<0.;\n"
            "    const vec3 Y=vec3(.2126,.7152,.0722);\n"
            "    if(moments)color.a=0.;\n"
            "    vec4 meta=texelFetch(surface,p,0);\n"
            "    if(meta.w<=0.||pc.dims.z==0.)return;\n"
            "    vec3 N=normalOf(meta.xy);\n"
            "    bool glossy=pc.dims.z>1.;\n"
            "    vec4 receiver=glossy?texelFetch(finish,p,0):vec4(0);\n"
            "    bool full=all(equal(size,ivec2(pc.dims.xy)));\n"
            "    vec2 uv=full?(vec2(p)+.5)/pc.dims.xy:min(vec2(p)*2.+1.5,pc.dims.xy-.5)/pc.dims.xy;\n"
            "    vec4 clip=pc.toPrevious*vec4((uv*2.-1.)*vec2(1,-1),meta.w,1);\n"
            "    if(clip.w<=0.)return;\n"
            "    vec3 ndc=clip.xyz/clip.w;\n"
            "    if(!(ndc.z>0.&&ndc.z<=1.))return;\n"
            "    vec2 prev=(ndc.xy*vec2(.5,-.5)+.5)*pc.dims.xy;\n"
            "    if(any(lessThan(prev,vec2(0)))||any(greaterThanEqual(prev,pc.dims.xy)))return;\n"
            "    // At odd extents the last two ray origins are one texel apart.\n"
            "    vec2 q=max(vec2(0),max(prev*.5-.75,prev-pc.dims.xy+.5+vec2(size-1)));\n"
            "    q=clamp(full?prev-.5:q,vec2(0),vec2(size-1));\n"
            "    // Reprojecting the receiver is insufficient when the reflected\n"
            "    // direction moves beyond the GGX lobe. Camera rotation alone does\n"
            "    // not change the view direction at a fixed point on the receiver.\n"
            "    float turn=0.;\n"
            "    if(glossy){\n"
            "        vec2 xy=(uv*2.-1.)*vec2(1.,-1.);\n"
            "        vec3 ray=pc.rayX.xyz*xy.x+pc.rayY.xyz*xy.y+pc.rayZ.xyz;\n"
            "        vec3 lastRay=ray+meta.w*vec3(pc.rayX.w,pc.rayY.w,pc.rayZ.w);\n"
            "        float width=max(.006,receiver.x*receiver.x);\n"
            "        if(dot(lastRay,lastRay)>1e-10&&dot(ray,ray)>1e-10)\n"
            "            turn=smoothstep(.35,1.5,length(normalize(ray)-normalize(lastRay))/width);\n"
            "    }\n"
            "    vec4 old=vec4(0);\n"
            "    float weight=0.;\n"
            "    for(int i=0;i<4;i++){\n"
            "        ivec2 o=ivec2(i&1,i>>1), c=min(ivec2(q)+o,size-1);\n"
            "        vec4 m=texelFetch(oldSurface,c,0);\n"
            "        float dz=abs(m.w-ndc.z)/max(ndc.z,1e-6);\n"
            "        vec2 w=mix(1.-fract(q),fract(q),vec2(o));\n"
            "        float material=1.-smoothstep(.06,.22,abs(meta.z-m.z));\n"
            "        float a=w.x*w.y*material*smoothstep(.72,.97,dot(N,normalOf(m.xy)))*(1.-smoothstep(.002,.016,dz));\n"
            "        if(glossy)a*=finishMatch(receiver,texelFetch(oldFinish,c,0));\n"
            "        weight+=a;\n"
            "        vec4 prior=texelFetch(previous,c,0);\n"
            "        if(moments){\n"
            "            float mean=dot(Y,prior.rgb);\n"
            "            prior.a+=mean*mean;\n"
            "        }\n"
            "        old+=a*prior;\n"
            "    }\n"
            "    float confidence=weight*(1.-turn);\n"
            "    if(confidence<.02)return;\n"
            "    vec4 lo=color,hi=color;\n"
            "    for(int i=0;i<4;i++){\n"
            "        ivec2 o=(i&1)==0?ivec2(1,0):ivec2(0,1);\n"
            "        // A bright window across a silhouette must not enlarge the\n"
            "        // permitted history range of the foreground actor.\n"
            "        ivec2 c=clamp(p+(i<2?o:-o),ivec2(0),size-1);\n"
            "        vec4 m=texelFetch(surface,c,0);\n"
            "        float dz=abs(m.w-meta.w)/max(meta.w,1e-6);\n"
            "        float support=(1.-smoothstep(.006,.035,dz))*smoothstep(.65,.94,dot(N,normalOf(m.xy)));\n"
            "        support*=1.-smoothstep(.08,.24,abs(meta.z-m.z));\n"
            "        if(glossy)support*=finishMatch(receiver,texelFetch(finish,c,0));\n"
            "        vec4 v=mix(color,texelFetch(light,c,0),support);\n"
            "        lo=min(lo,v);hi=max(hi,v);\n"
            "    }\n"
            "    vec4 extent=(hi-lo)*.25+vec4(.018,.018,.018,.025);\n"
            "    if(moments){\n"
            "        old/=weight;\n"
            "        float center=dot(Y,color.rgb),mu=dot(Y,old.rgb);\n"
            "        float var=max(0.,old.a-mu*mu)*(1.-turn);\n"
            "        float diff=center-mu;\n"
            "        // A noisy history needs a wider clip box. Accelerate convergence\n"
            "        // after disocclusion and reduce lag when the lighting really changes.\n"
            "        float sigma=sqrt(var);\n"
            "        float cv=sigma/max(.0001,mu);\n"
            "        float range=dot(Y,hi.rgb-lo.rgb);\n"
            "        float change=smoothstep(.12,1.,max(0.,abs(diff)-3.*sigma-range)/max(.001,max(center,mu)));\n"
            "        float w=mix(-pc.dims.w,.965,smoothstep(.08,.55,cv));\n"
            "        w*=min(1.,weight*1.6)*(1.-turn)*(1.-.6*change);\n"
            "        vec3 span=extent.rgb+vec3(2.*sigma);\n"
            "        vec3 history=clamp(old.rgb,lo.rgb-span,hi.rgb+span);\n"
            "        color.rgb=mix(color.rgb,history,w);\n"
            "        // Accumulate the innovation actually accepted by the clamp.\n"
            "        // Rejected radiance must not widen the next frame's bounds.\n"
            "        float accepted=center-dot(Y,history);\n"
            "        color.a=min(65000.,w*(var+(1.-w)*accepted*accepted));\n"
            "    }else color=mix(color,clamp(old/weight,lo-extent,hi+extent),pc.dims.w*min(1.,weight*1.6)*(1.-turn));\n"
            "}\n";
    }
    if (!strcmp(name, "world_rr_hit.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D normals;\n"
            "layout(binding=2) uniform sampler2D guide;\n"
            "layout(binding=3) uniform sampler2D glossy;\n"
            "layout(binding=4) uniform sampler2D albedo;\n"
            "layout(location=0) out float hit;\n"
            WORLD_NORMAL_GLSL
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy), size=textureSize(guide,0);\n"
            "    hit=0.;\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    if(z<=0.)return;\n"
            "    if(all(equal(size,textureSize(dep,0)))){hit=texelFetch(glossy,p,0).a;return;}\n"
            "    uvec3 b=uvec3(round(texelFetch(normals,p,0).rgb*255.));\n"
            "    vec2 n=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    // Select one compatible receiver. Averaging distances across edges\n"
            "    // would invent an intermediate reflector and incorrect parallax.\n"
            "    float best=1.;\n"
            "    vec3 N=normalOf(n);\n"
            "    vec4 receiver=texelFetch(albedo,p,0);\n"
            "    ivec2 base=ivec2(floor((vec2(p)-1.)*.5));\n"
            "    for(int i=0;i<4;i++){\n"
            "        ivec2 q=clamp(base+ivec2(i&1,i>>1),ivec2(0),size-1);\n"
            "        vec4 m=texelFetch(guide,q,0);\n"
            "        // Compare directions in 3D across the octahedral fold. At odd\n"
            "        // extents the final ray was clamped to the last full-size texel.\n"
            "        ivec2 origin=min(q*2+1,textureSize(dep,0)-1);\n"
            "        float score=abs(m.w/z-1.)*100.+distance(N,normalOf(m.xy))*3.+length(vec2(origin-p))*.08;\n"
            "        if(score>=best)continue;\n"
            "        vec4 delta=abs(texelFetch(albedo,origin,0)-receiver);\n"
            "        score+=2.5*delta.a+length(delta.rgb);\n"
            "        if(score<best){best=score;hit=texelFetch(glossy,q,0).a;}\n"
            "    }\n"
            "}\n";
    }
    if (!strcmp(name, "world_rr.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D normals;\n"
            "layout(binding=2) uniform sampler2D albedo;\n"
            "layout(binding=3) uniform sampler2D materialTex;\n"
            "layout(push_constant) uniform Reprojection {mat4 prev;vec4 params;} pc;\n"
            "layout(location=0) out vec4 result;\n"
            WORLD_NORMAL_GLSL
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    result=vec4(0);\n"
            "    int layer=int(pc.params.x);\n"
            "    if(layer==3){\n"
            "        if(pc.params.y==0.)return;\n"
            "        vec2 dims=vec2(textureSize(dep,0)), uv=(gl_FragCoord.xy-pc.params.zw)/dims;\n"
            "        vec4 h=pc.prev*vec4((uv*2.-1.)*vec2(1,-1),z,1);\n"
            "        if(h.w>1.e-6)result.xy=clamp((h.xy/h.w*vec2(.5,-.5)+.5-uv)*dims,-dims,dims);\n"
            "        return;\n"
            "    }\n"
            "    if(z<=0.)return;\n"
            "    vec4 normal=texelFetch(normals,p,0), base=texelFetch(albedo,p,0);\n"
            "    if(layer==0){\n"
            "        uvec3 b=uvec3(round(normal.rgb*255.));\n"
            "        vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "        result=vec4(normalOf(e),clamp(base.a,.045,1.));\n"
            "    }else{\n"
            "        float m=clamp(texelFetch(materialTex,p,0).g,0.,1.);\n"
            "        result=vec4(layer==1?base.rgb*(1.-m):mix(vec3(.04*normal.a),base.rgb,m),1.);\n"
            "    }\n"
            "}\n";
    }
    if (!strcmp(name, "world_rr_copy.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D src;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(location=0) out vec4 result;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    result=texelFetch(dep,p,0).r>0.?vec4(texelFetch(src,p,0).rgb,0.):vec4(0,0,0,1);\n"
            "}\n";
    }
    if (!strcmp(name, "world_sun_view.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D shadow;\n"
            "layout(location=0) out vec4 result;\n"
            "void main(){ result=vec4(vec3(texelFetch(shadow,ivec2(gl_FragCoord.xy),0).r),1.); }\n";
    }
    if (!strcmp(name, "world_sun_history.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D visibility;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D normals;\n"
            "layout(binding=3) uniform sampler2D history;\n"
            "layout(push_constant) uniform Reprojection {mat4 prev;vec4 dims;} pc;\n"
            "layout(location=0) out vec4 result;\n"
            WORLD_NORMAL_GLSL
            "vec2 octAt(ivec2 p){\n"
            "    uvec3 b=uvec3(round(texelFetch(normals,p,0).rgb*255.));\n"
            "    return vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy), hi=ivec2(pc.dims.xy)-1;\n"
            "    float z=texelFetch(dep,p,0).r, v=texelFetch(visibility,p,0).r;\n"
            "    vec2 n=octAt(p);\n"
            "    vec3 receiver=normalOf(n);\n"
            "    result=vec4(v,n,z);\n"
            "    if(z<=0.||pc.dims.z==0.)return;\n"
            "    vec2 uv=gl_FragCoord.xy/pc.dims.xy;\n"
            "    vec4 h=pc.prev*vec4((uv*2.-1.)*vec2(1,-1),z,1);\n"
            "    if(h.w<=0.||h.z<=0.||h.z>h.w)return;\n"
            "    vec2 at=(h.xy/h.w*vec2(.5,-.5)+.5)*pc.dims.xy-.5;\n"
            "    ivec2 b=ivec2(floor(at));\n"
            "    vec2 f=fract(at);\n"
            "    float mass=0.,sum=0.;\n"
            "    for(int i=0;i<4;i++){\n"
            "        ivec2 d=ivec2(i&1,i>>1), q=b+d;\n"
            "        if(any(lessThan(q,ivec2(0)))||any(greaterThan(q,hi)))continue;\n"
            "        vec4 old=texelFetch(history,q,0);\n"
            "        if(abs(old.w-h.z/h.w)>.003*h.z/h.w||dot(receiver,normalOf(old.yz))<.99)continue;\n"
            "        vec2 weights=mix(1.-f,f,vec2(d));\n"
            "        mass+=weights.x*weights.y;\n"
            "        sum+=weights.x*weights.y*old.r;\n"
            "    }\n"
            "    if(mass<.25)return;\n"
            "    // Clip moving shadow history to the local visibility range on this receiver.\n"
            "    float low=v, high=v;\n"
            "    for(int i=0;i<4;i++){\n"
            "        ivec2 q=clamp(p+ivec2(i<2?2*i-1:0,i>=2?2*i-5:0),ivec2(0),hi);\n"
            "        if(abs(texelFetch(dep,q,0).r-z)>.004*z||dot(receiver,normalOf(octAt(q)))<.985)continue;\n"
            "        float a=texelFetch(visibility,q,0).r;\n"
            "        low=min(low,a);high=max(high,a);\n"
            "    }\n"
            "    float old=clamp(sum/mass,low,high);\n"
            "    result.r=mix(v,old,mass*mix(.86,.14,smoothstep(.35,.8,abs(old-v))));\n"
            "}\n";
    }
    if (!strcmp(name, "world_filter.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(binding=1) uniform sampler2D surface;\n"
            "layout(binding=2) uniform sampler2D finish;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 prm;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            WORLD_NORMAL_GLSL
            WORLD_FINISH_GLSL
            "void main(){\n"
            "    ivec2 c=ivec2(gl_FragCoord.xy), hi=textureSize(light,0)-1;\n"
            "    vec4 center=texelFetch(surface,c,0);\n"
            "    if(center.w<=0.){color=vec4(0);return;}\n"
            "    vec3 N=normalOf(center.xy);\n"
            "    bool glossy=pc.prm.y>0.;\n"
            "    vec4 receiver=glossy?texelFetch(finish,c,0):vec4(0);\n"
            "    bool adaptive=pc.prm.x<0.;\n"
            "    const vec3 Y=vec3(.2126,.7152,.0722);\n"
            "    vec4 ref=texelFetch(light,c,0);\n"
            "    float luma=dot(Y,ref.rgb);\n"
            "    float amount=adaptive?smoothstep(.08,.48,sqrt(max(ref.a,0.))/max(.0001,luma)):1.;\n"
            "    if(amount==0.){color=ref;return;}\n"
            "    vec4 sum=vec4(0);\n"
            "    float weight=0.;\n"
            "    for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){\n"
            "        ivec2 q=clamp(c+ivec2(x,y)*int(abs(pc.prm.x)),ivec2(0),hi);\n"
            "        vec4 m=texelFetch(surface,q,0);\n"
            "        float dz=abs(m.w-center.w)/max(center.w,.000001);\n"
            "        float a=max(0.,dot(N,normalOf(m.xy)));\n"
            "        float material=1.-.7*smoothstep(.08,.30,abs(m.z-center.z));\n"
            "        float w=exp(-dz*48.-float(x*x+y*y)*.24)*a*a*a*a*material;\n"
            "        if(glossy)w*=finishMatch(receiver,texelFetch(finish,q,0));\n"
            "        vec4 v=texelFetch(light,q,0);\n"
            "        if(adaptive){\n"
            "            float sigma=sqrt(max(0.,ref.a+v.a));\n"
            "            w*=exp(-abs(dot(Y,v.rgb)-luma)/max(.0001,sigma));\n"
            "        }\n"
            "        sum+=w*v;\n"
            "        weight+=w;\n"
            "    }\n"
            "    color=mix(ref,sum/max(.0001,weight),amount);\n"
            "}\n";
    }
    if (!strcmp(name, "world_gloss.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D reflection;\n"
            "layout(binding=1) uniform sampler2D visibility;\n"
            "layout(location=0) out vec4 packedLight;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    // Keep the reflection in its own pixel coordinates even when the sun\n"
            "    // mask has twice the width and height. Both consumers use texelFetch.\n"
            "    vec3 glossy=all(lessThan(p,textureSize(reflection,0)))?texelFetch(reflection,p,0).rgb:vec3(0);\n"
            "    packedLight=vec4(texelFetch(visibility,p,0).r,glossy);\n"
            "}\n";
    }
    if (!strcmp(name, "world_source_hits.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D light;\n"
            "layout(binding=2) uniform sampler2D params;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 debug;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_PROXY_DEPTH\n"
            WORLD_QUERY
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    debug=vec4(0,0,0,1);\n"
            "    if(!any(greaterThan(texelFetch(light,p,0).rgb,vec3(0))))return;\n"
            "    vec2 ndc=(gl_FragCoord.xy/vec2(textureSize(dep,0))-.5)*vec2(2,-2);\n"
            "    vec4 projected=pc.invVP*vec4(ndc,texelFetch(dep,p,0).r,1.);\n"
            "    vec3 pt=projected.xyz/projected.w;\n"
            "    vec3 D=normalize(pt-pc.eye.xyz);\n"
            "    proxyVP=inverse(pc.invVP)*mat4(1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,pc.eye.xyz,1.);\n"
            "    uint i;float d,vis;\n"
            "    float eps=.012+.001*distance(pt,pc.eye.xyz);\n"
            "    debug.r=1.;\n"
            "    if(pc.opts.x<0.){\n"
            "        // Locate geometric discrepancies along the primary camera ray.\n"
            "        // Red sits in front, blue behind, green matches the depth test.\n"
            "        float span=min(-pc.opts.x,.99*distance(pt,pc.eye.xyz));\n"
            "        if(!trace(pt-D*span,D,span*2.,false,i,d,vis)){\n"
            "            debug=vec4(1,0,1,1);\n"
            "            return;\n"
            "        }\n"
            "        float error=d-span;\n"
            "        float value=.1+.9*abs(error)/span;\n"
            "        debug=abs(error)<=eps?vec4(0,1,0,1):\n"
            "              error<0.?vec4(value,0,0,1):vec4(0,0,value,1);\n"
            "        return;\n"
            "    }\n"
            "    if(!trace(pt-D*eps,D,eps*2.,false,i,d,vis))return;\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    uint tag=mesh.v[i].w>>24;\n"
            "    uvec4 parts=uvec4(max(vec4(0.),texelFetch(params,ivec2(1,0),0)));\n"
            "    uvec2 address=parts.xz|(parts.yw<<16);\n"
            "    if(tag==254u){\n"
            "        uint id=(mesh.v[i+2].w>>8)&16383u;\n"
            "        bool sampled=id>0u&&id<=14336u;\n"
            "        debug=hitGlow(mesh,i,address)==0u?vec4(1,1,0,1):\n"
            "              sampled?vec4(0,1,0,1):vec4(1,.5,0,1);\n"
            "    }else debug=tag==255u?vec4(0,0,1,1):tag==253u?vec4(1,0,1,1):vec4(0,1,1,1);\n"
            "}\n";
    }
    if (!strcmp(name, "world_rejected.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D aux;\n"
            "layout(binding=1) uniform usampler2D stencilTex;\n"
            "layout(binding=2) uniform sampler2D base;\n"
            "layout(binding=3) uniform sampler2D mat;\n"
            "layout(binding=4) uniform sampler2D accepted;\n"
            "layout(push_constant) uniform Source {float mode;} pc;\n"
            "layout(location=0) out vec4 debug;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    vec3 raw=max(texelFetch(aux,p,0).rgb,vec3(0));\n"
            "    vec3 e=texelFetch(accepted,p,0).rgb;\n"
            "    debug=vec4(0,0,0,1);\n"
            "    if(any(greaterThan(e,vec3(0)))||!any(greaterThan(raw,vec3(0))))return;\n"
            "    if(pc.mode==0.)debug.rgb=raw/(1.+raw);\n"
            "    else debug.rgb=vec3(float(texelFetch(stencilTex,p,0).r)/255.,\n"
            "                        texelFetch(base,p,0).a,texelFetch(mat,p,0).g);\n"
            "}\n";
    }
    if (!strcmp(name, "world_facing.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            "layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer TerrainHit {uint z[];};\n"
            "layout(binding=3) uniform sampler2D faceBase;\n"
            "layout(binding=4) uniform sampler2D faceFinish;\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "layout(binding=2) uniform usampler2D stencilTex;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 result;\n"
            WORLD_NORMAL_GLSL
            "vec3 actorUnpack(vec3 data){\n"
            "    uvec3 b=uvec3(round(data*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    return normalOf(e);\n"
            "}\n"
            "vec3 actorPack(vec3 n){\n"
            "    vec2 e=n.xy/dot(abs(n),vec3(1));\n"
            "    if(n.z<0.)e=(1.-abs(e.yx))*mix(vec2(-1),vec2(1),greaterThanEqual(e,vec2(0)));\n"
            "    uvec2 b=uvec2(round(clamp(e*.5+.5,0.,1.)*4095.));\n"
            "    return vec3(b.x>>4,((b.x&15u)<<4)|(b.y>>8),b.y&255u)/255.;\n"
            "}\n"
            "bool actorFacingTag(uint tag){\n"
            "    return tag==4u||tag==21u||tag==22u||tag==31u;\n"
            "}\n"
            "float skinSpecular(uint tag,float level,float ior){\n"
            "    if(tag!=21u||ior<1.30||ior>1.50)return level;\n"
            "    // The existing dielectric path interprets level 1 as F0=0.04.\n"
            "    float ratio=(ior-1.)/(ior+1.);\n"
            "    return level*min(1.,25.*ratio*ratio);\n"
            "}\n"
            "vec3 actorFacing(vec3 data,vec3 v){\n"
            "    // Full negation reverses the tangent component on a grazing silhouette.\n"
            "    // Reflect only the view component, allowing for octahedral quantization.\n"
            "    vec3 n=actorUnpack(data);\n"
            "    float nv=dot(n,v);\n"
            "    if(nv>=0.)return data;\n"
            "    return actorPack(normalize(n+v*(max(.002,-nv)-nv)));\n"
            "}\n"
            "vec3 faceEdge(ivec2 p,ivec2 delta,vec3 point,uint tag){\n"
            "    ivec2 size=textureSize(dep,0);\n"
            "    ivec2 q=p+delta;\n"
            "    vec3 invalid=vec3(10000.);\n"
            "    if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,size)))return invalid;\n"
            "    if(texelFetch(stencilTex,q,0).r!=tag)return invalid;\n"
            "    float z=texelFetch(dep,q,0).r;\n"
            "    if(z<=0.)return invalid;\n"
            "    vec2 uv=(vec2(q)+.5)/vec2(size);\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "    return abs(h.w)>1e-6 ? h.xyz/h.w-point : invalid;\n"
            "}\n"
            "bool faceGround(ivec2 p,uint tag,vec3 point,vec3 V,vec3 normal,float z){\n"
            "    bool rock=false; if(dot(normal,V)>=0.||dot(normal,V)<-.6)return false;\n"
            "    if(texelFetch(faceFinish,p,0).g>.04||texelFetch(faceBase,p,0).a<.60)return false;\n"
            "    if(tag==1u){\n"
            "        uvec2 addr=floatBitsToUint(pc.dims.zw);\n"
            "        if(all(equal(addr,uvec2(0))))return false;\n"
            "        TerrainHit hit=TerrainHit(addr);\n"
            "        uint code=hit.z[p.y*textureSize(dep,0).x+p.x];\n"
            "        bool road=(int(pc.opts.z)&4)!=0 && (code&15u)==1u && code<=0x1f000001u && z>=1.e-6;\n"
            "        if(!road && (int(pc.opts.z)&2)==0)return false;\n"
            "        float mark=uintBitsToFloat(((code>>1u)&~7u)+(road?0x30000000u:0u));\n"
            "        if((code&1u)==0u || abs(mark-z)>max(1.e-8,z*2.e-6))return false;\n"
            "        uint weight=(code>>1u)&7u; rock=!road && weight==0u;\n"
            "        if(!road && !rock && weight<4u)return false;\n"
            "        if(rock && (dot(normal,V)<-.36 || abs(normal.y)>.96 || distance(point,pc.eye.xyz)>35.))return false;\n"
            "    }\n"
            "    if(!rock && normal.y<.32)return false;\n"
            "    vec3 ax=faceEdge(p,ivec2(2,0),point,tag),bx=-faceEdge(p,ivec2(-2,0),point,tag);\n"
            "    vec3 ay=faceEdge(p,ivec2(0,2),point,tag),by=-faceEdge(p,ivec2(0,-2),point,tag);\n"
            "    vec3 dx=dot(ax,ax)<dot(bx,bx)?ax:bx;\n"
            "    vec3 dy=dot(ay,ay)<dot(by,by)?ay:by;\n"
            "    if(max(dot(dx,dx),dot(dy,dy))>.25)return false;\n"
            "    vec3 face=cross(dx,dy);\n"
            "    if(dot(face,face)<1.e-16)return false;\n"
            "    face=normalize(face);\n"
            "    if(dot(face,V)<0.)face=-face;\n"
            "    if(rock)return abs(face.y)<.94 && dot(face,V)>.004 && dot(face,normal)>.45;\n"
            "    return face.y>.48 && dot(face,V)>.01 && dot(normal,face)>.42;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    result=texelFetch(norms,p,0);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    float marker=round(255.*result.a);\n"
            "    if((int(pc.opts.z)&8)!=0&&((tag==1u&&marker==254.)||((tag==0u||tag==1u)&&marker==253.)))result.a=1.;\n"
            "    if((int(pc.opts.z)&8)!=0&&(tag==0u||tag==1u)&&marker==252.)result.a=0.;\n"
            "    result.a=skinSpecular(tag,result.a,pc.opts.y);\n"
            "    bool actor=pc.opts.x>0. && actorFacingTag(tag);\n"
            "    bool ground=(tag==0u && (int(pc.opts.z)&1)!=0)||(tag==1u && (int(pc.opts.z)&6)!=0);\n"
            "    if(!actor && !ground)return;\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    if(z<=0.)return;\n"
            "    vec2 uv=gl_FragCoord.xy/vec2(textureSize(dep,0));\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "    if(abs(h.w)<1e-6)return;\n"
            "    vec3 point=h.xyz/h.w;\n"
            "    vec3 V=normalize(pc.eye.xyz-point);\n"
            "    if(ground && !faceGround(p,tag,point,V,actorUnpack(result.rgb),z))return;\n"
            "    result.rgb=actorFacing(result.rgb,V);\n"
            "}\n";
    }
    if (!strcmp(name, "world_wet.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "layout(binding=2) uniform sampler2D base;\n"
            "layout(binding=3) uniform sampler2D mat;\n"
            "layout(binding=4) uniform usampler2D stencilTex;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 surface;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_RAIN_SHELTER\n"
            WORLD_QUERY
            WORLD_NORMAL_GLSL
            "layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer LawnHit {uint z[];};\n"
            "float filmHash(vec2 c){\n"
            "    vec3 p=fract(c.xyx*vec3(.1031,.1030,.0973));\n"
            "    p+=dot(p,p.yzx+33.33);\n"
            "    return fract((p.x+p.y)*p.z);\n"
            "}\n"
            "float filmNoise(vec2 q){\n"
            "    vec2 i=floor(q),w=fract(q);\n"
            "    w=w*w*(3.-2.*w);\n"
            "    return mix(mix(filmHash(i),filmHash(i+vec2(1,0)),w.x),\n"
            "               mix(filmHash(i+vec2(0,1)),filmHash(i+1.),w.x),w.y);\n"
            "}\n"
            "// Only confirmed horizontal water immediately under exposed terrain.\n"
            "// Integer lattice addressing makes adjacent cells share exact corners,\n"
            "// even far from the origin. Keep the 24 most significant bits.\n"
            "vec4 shoreCorners(uint cell){\n"
            "    const uint X=0x9e3779b9u,Y=0x68bc21ebu;\n"
            "    uvec4 h=cell+uvec4(0u,X,Y,X+Y);\n"
            "    h=(h^(h>>16))*0x7feb352du;\n"
            "    h=(h^(h>>15))*0x846ca68bu;\n"
            "    return vec4((h^(h>>16))>>8)*(1./16777216.);\n"
            "}\n"
            "float shoreNoise(vec3 p){\n"
            "    uvec3 i=uvec3(ivec3(floor(p)));\n"
            "    const uint Z=0x02e5be93u;\n"
            "    uint cell=i.x*0x9e3779b9u+i.y*0x68bc21ebu+i.z*Z;\n"
            "    vec3 u=fract(p);u=u*u*(3.-2.*u);\n"
            "    vec4 h=mix(shoreCorners(cell),shoreCorners(cell+Z),u.z);\n"
            "    return mix(mix(h.r,h.g,u.x),mix(h.b,h.a,u.x),u.y);\n"
            "}\n"
            "vec2 shoreWind(vec2 xz){return mat2(.8,.6,-.6,.8)*xz;}\n"
            "float shoreSet(vec2 q,float t){return shoreNoise(vec3(q*.68,.095*t));}\n"
            "float shorePhase(float wash,float t){return fract(t*.245+.62*wash);}\n"
            "float beachContact(vec3 P,float range){\n"
            "    vec3 up=vec3(0,1,0);\n"
            "    rayQueryEXT query;\n"
            "    rayQueryInitializeEXT(query,accelerationStructureEXT(WORLD_SCENE),\n"
            "        gl_RayFlagsNoOpaqueEXT,255,P+.004*up,.001,-up,.54);\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    while(rayQueryProceedEXT(query)){\n"
            "        if(rayQueryGetIntersectionTypeEXT(query,false)!=gl_RayQueryCandidateIntersectionTriangleEXT)continue;\n"
            "        uint i=3u*uint(rayQueryGetIntersectionPrimitiveIndexEXT(query,false));\n"
            "        if((mesh.v[i].w>>24)==18u)rayQueryConfirmIntersectionEXT(query);\n"
            "    }\n"
            "    if(rayQueryGetIntersectionTypeEXT(query,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)return 0.;\n"
            "    uint i=3u*uint(rayQueryGetIntersectionPrimitiveIndexEXT(query,true));\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 face=cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a);\n"
            "    if(!(face.y*face.y>.985*dot(face,face)))return 0.;\n"
            "    float level=max(0.,rayQueryGetIntersectionTEXT(query,true)-.004);\n"
            "    float time=pc.dims.x;\n"
            "    float wash=shoreSet(shoreWind(P.xz),time);\n"
            "    float phase=shorePhase(wash,time);\n"
            "    // Wet sand lags the incoming crest. The upper damp band persists.\n"
            "    float uprush=1.-smoothstep(0.,.42,abs(fract(phase+.49)-.5));\n"
            "    float band=.162+.18*wash+.078*shoreNoise(vec3(P.xz*4.6,.18))+.168*uprush;\n"
            "    return (1.-smoothstep(.041,band,level))*(1.-smoothstep(24.,38.,range));\n"
            "}\n"
            "float exposureEligibility(float tag,float dryR,float normalLevel,float rawRGB,float rawA,\n"
            "                          float green,float flatness,float metal){\n"
            "    if(tag!=0. && tag!=1.)return 0.;\n"
            "    float stone=1.-smoothstep(.022,.285,metal);\n"
            "    if(tag==1.)return stone;\n"
            "    // Raw material slot 5 sampled on exposed terrain: peak near one, alpha zero.\n"
            "    // Keep this test independent of layer 50's edited roughness.\n"
            "    if(normalLevel<.995 || rawA>.004)return 0.;\n"
            "    // Shell roots are emitted at green excess >.035. Reject them and taper the margin.\n"
            "    float grass=1.-smoothstep(.004,.035,green);\n"
            "    float soil=smoothstep(.53,.69,dryR)*smoothstep(.68,.92,flatness);\n"
            "    return stone*grass*soil*smoothstep(.96,.995,rawRGB);\n"
            "}\n"
            "vec4 wetSurface(vec4 dry,float rain,float visibility){\n"
            "    float r=dry.a;\n"
            "    float wet=rain*visibility*smoothstep(.24,.38,r);\n"
            "    float porous=smoothstep(.55,1.,r);\n"
            "    return vec4(dry.rgb*(1.-wet*mix(.11,.29,porous)),mix(r,min(r,.19+.32*porous),wet));\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    surface=texelFetch(base,p,0);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    float storage=pc.opts.y;\n"
            "float z=texelFetch(dep,p,0).r;\n"
            "    vec2 uv=gl_FragCoord.xy/vec2(textureSize(dep,0));\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1.,-1.),z,1.);\n"
            "    vec3 P=h.xyz/(abs(h.w)<1e-6?1.:h.w);\n"
            "    vec3 face=cross(dFdx(P),dFdy(P));\n"
            "    float flatness=abs(face.y)*inversesqrt(max(1.e-24,dot(face,face)));\n"
            "    if(z<=0.||abs(h.w)<1e-6)return;\n"
            "vec4 raw=texelFetch(mat,p,0);\n"
            "    float green=surface.g-max(surface.r,surface.b);\n"
            "    float level=texelFetch(norms,p,0).a;\n"
            "    float mineral=exposureEligibility(float(tag),surface.a,level,max(raw.r,max(raw.g,raw.b)),raw.a,green,flatness,raw.g);\n"
            "    if(surface.a<=.24||mineral<=0.)return;\n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    vec3 n=normalOf(e);\n"
            "    float d=distance(P,pc.eye.xyz);\n"
            "    bool beach=pc.opts.x>=2.;\n"
            "    if(beach && tag==0u && d<38. && n.y>.55 && flatness>.55){\n"
            "        float saturation=beachContact(P,d)*mineral*smoothstep(.55,.78,n.y);\n"
            "        float contactR=.185+.19*(1.-saturation);\n"
            "        surface.rgb*=1.-saturation*.62;\n"
            "        surface.a=mix(surface.a,min(surface.a,contactR),saturation);\n"
            "    }\n"
            "    float rain=beach?pc.opts.x-2.:pc.opts.x;\n"
            "    float wet=rain*smoothstep(.62,.96,n.y)*(1.-smoothstep(24.,38.,d));\n"
            "    if(wet<=0.)return;\n"
            "    uint id;float dist,visibility;\n"
            "    if(trace(P+n*(.012+.0004*d),vec3(0,1,0),100.,true,id,dist,visibility))return;\n"
            "    vec4 dry=surface;\n"
            "    float original=surface.a; visibility=clamp(visibility,0.,1.);\n"
            "    surface=wetSurface(surface,wet,visibility);\n"
            "    // Flat surfaces fill low pockets first. Cover and material tests remain authoritative.\n"
            "    float capacity=storage*visibility*smoothstep(.988,.999,flatness)*smoothstep(.73,.93,n.y);\n"
            "    capacity*=smoothstep(.36,.58,original)*(1.-smoothstep(15.,29.,d));\n"
            "    uvec2 addr=floatBitsToUint(pc.dims.zw);\n"
            "    if(tag==1u && capacity>.05 && any(notEqual(addr,uvec2(0)))){\n"
            "        LawnHit hit=LawnHit(addr);\n"
            "        uint marked=hit.z[p.y*textureSize(dep,0).x+p.x];\n"
            "        float frag=uintBitsToFloat((marked>>1u)&~7u);\n"
            "        if((marked&1u)!=0u && abs(frag-z)<=max(1.e-8,z*2.e-6))\n"
            "            capacity*=1.-smoothstep(.15,.95,float((marked>>1u)&7u)/7.);\n"
            "    }\n"
            "    if(pc.dims.y>.5){\n"
            "        // Nonporous highlights and highly rough cutouts keep the existing response.\n"
            "        float coat=smoothstep(.38,.47,original)*(1.-smoothstep(.70,.92,original));\n"
            "        // Independent diffuse escape at the water interface. Internal\n"
            "        // hemispherical return of the water-air boundary is about 0.475.\n"
            "        vec4 sealed=surface;\n"
            "        float y=clamp(dot(dry.rgb,vec3(.2126,.7152,.0722)),0.,1.);\n"
            "        float escape=.525/(1.-.475*y);\n"
            "        float amount=wet*visibility;\n"
            "        float fill=amount*(1.60-.60*amount);\n"
            "        float absorb=mix(.14,1.-escape,.92*smoothstep(.35,.82,original));\n"
            "        float filmR=mix(.17,.335,smoothstep(.56,.90,original));\n"
            "        float delta=mix(original,filmR,fill)-.26;\n"
            "        // Smooth lower bound prevents the normal override on partially wet stone.\n"
            "        sealed.a=min(surface.a,.26+.5*(delta+sqrt(delta*delta+.001225)));\n"
            "        sealed.rgb=min(surface.rgb,dry.rgb*(1.-fill*absorb));\n"
            "        if(capacity>.05){\n"
            "            vec2 q=P.xz*1.17;\n"
            "            float basin=.67*filmNoise(q)+.23*filmNoise(q*3.1+3.7)+.10*filmNoise(q*9.3-7.9);\n"
            "            float extent=smoothstep(.06,.43,capacity);\n"
            "            float stock=smoothstep(.86-.36*capacity,.97-.36*capacity,basin)*extent;\n"
            "            float water=smoothstep(.843-.415*capacity,.965-.415*capacity,basin)*extent;\n"
            "            float poolR=.105+.070*smoothstep(8.,23.,d);\n"
            "            surface.a=mix(surface.a,.144+.052*smoothstep(9.,24.,d),stock);\n"
            "            surface.rgb*=1.-.085*stock;\n"
            "            sealed.rgb=mix(sealed.rgb,min(sealed.rgb,dry.rgb*escape),water);\n"
            "            sealed.a=mix(sealed.a,min(sealed.a,poolR),water);\n"
            "        }\n"
            "        surface=mix(dry,mix(surface,min(surface,sealed),coat),mineral);\n"
            "        return;\n"
            "    }\n"
            "    if(capacity<=.05){surface=mix(dry,surface,mineral);return;}\n"
            "    vec2 q=P.xz*1.17;\n"
            "    float basin=.67*filmNoise(q)+.23*filmNoise(q*3.1+3.7)+.10*filmNoise(q*9.3-7.9);\n"
            "    float water=smoothstep(.86-.36*capacity,.97-.36*capacity,basin)*smoothstep(.06,.43,capacity);\n"
            "    // Retain a rougher transition at the perimeter and at distance.\n"
            "    surface.a=mix(surface.a,.144+.052*smoothstep(9.,24.,d),water);\n"
            "    surface.rgb*=1.-.085*water; surface=mix(dry,surface,mineral);\n"
            "}\n";
    }
    if (!strcmp(name, "world_film.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D norms;\n"
            "layout(binding=1) uniform sampler2D dry;\n"
            "layout(binding=2) uniform sampler2D wet;\n"
            "layout(binding=3) uniform sampler2D dep;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 coated;\n"
            WORLD_NORMAL_GLSL
            "float filmHash(vec2 c){\n"
            "    vec3 p=fract(c.xyx*vec3(.1031,.1030,.0973));\n"
            "    p+=dot(p,p.yzx+33.33);\n"
            "    return fract((p.x+p.y)*p.z);\n"
            "}\n"
            "float filmNoise(vec2 q){\n"
            "    vec2 i=floor(q),w=fract(q);\n"
            "    w=w*w*(3.-2.*w);\n"
            "    return mix(mix(filmHash(i),filmHash(i+vec2(1,0)),w.x),\n"
            "               mix(filmHash(i+vec2(0,1)),filmHash(i+1.),w.x),w.y);\n"
            "}\n"
            "\n"
            "vec3 filmPack(vec3 n){\n"
            "    vec2 e=n.xy/dot(abs(n),vec3(1));\n"
            "    if(n.z<0.)e=(1.-abs(e.yx))*mix(vec2(-1),vec2(1),greaterThanEqual(e,vec2(0)));\n"
            "    uvec2 b=uvec2(round(clamp(e*.5+.5,0.,1.)*4095.));\n"
            "    return vec3(b.x>>4,((b.x&15u)<<4)|(b.y>>8),b.y&255u)/255.;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    coated=texelFetch(norms,p,0);\n"
            "    float r=texelFetch(wet,p,0).a,orig=texelFetch(dry,p,0).a;\n"
            "    // The dry material can itself be glossy. Require an actual wet response.\n"
            "    float film=(1.-smoothstep(.155,.255,r))*smoothstep(.13,.25,orig-r)*smoothstep(.36,.58,orig);\n"
            "    if(film<=0.)return;\n"
            "    uvec3 b=uvec3(round(coated.rgb*255.));\n"
            "    vec3 n=normalOf(vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.);\n"
            "    vec2 uv=gl_FragCoord.xy/vec2(textureSize(dep,0));\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1.,-1.),texelFetch(dep,p,0).r,1.);\n"
            "    if(abs(h.w)<1e-6)return;\n"
            "    vec3 P=h.xyz/h.w;\n"
            "    vec2 q=P.xz*4.7;\n"
            "    vec2 v=fract(q)-.5;\n"
            "    float r0=length(v);\n"
            "    float phase=fract(pc.opts.x*1.8+filmHash(floor(q)));\n"
            "    float pulse=exp(-430.*pow(abs(r0-.42*phase),2.))*(1.-phase);\n"
            "    vec2 wobble=v/max(r0,.001)*pulse*.034*pc.opts.y*(1.-smoothstep(6.,15.,distance(P,pc.eye.xyz)));\n"
            "    coated.rgb=filmPack(normalize(mix(n,vec3(wobble.x,1.,wobble.y),film*.96)));\n"
            "    // Water at normal incidence reflects ~2 percent. The PT shader multiplies alpha by .04.\n"
            "    coated.a=mix(coated.a,.51,film);\n"
            "}\n";
    }
    if (!strcmp(name, "world_fabric.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform usampler2D stencilTex;\n"
            "layout(binding=1) uniform sampler2D base;\n"
            "layout(binding=2) uniform sampler2D mat;\n"
            "layout(location=0) out vec4 surface;\n"
            "layout(push_constant) uniform Finish {vec3 activeLobes;} finish;\n"
            "float fabricRoughness(uint tag,float r,float metal){\n"
            "    // Outfit stencil also covers trim, zippers and polished accessories.\n"
            "    if(tag!=4u || metal>=.18 || r<=.16 || r>=.7)return r;\n"
            "    float weight=(1.-smoothstep(.03,.18,metal))*smoothstep(.16,.32,r)*(1.-smoothstep(.48,.7,r));\n"
            "    // Broaden the microfacet lobe in alpha squared, retaining texture variation.\n"
            "    float alpha=r*r;\n"
            "    return mix(r,sqrt(sqrt(alpha*alpha+.48*.48*.48*.48)),weight);\n"
            "}\n"
            "float eyeRoughness(uint tag,float r,float metal){\n"
            "    // Narrow the GGX lobe on the trainer eye surface. Preserve dark rims,\n"
            "    // metallic details and authored highlights sharper than the film.\n"
            "    if(tag!=5u||metal>=.12||r<=.14||r>=.50)return r;\n"
            "    float film=(1.-smoothstep(.03,.12,metal))*(1.-smoothstep(.32,.50,r));\n"
            "    return mix(r,max(.14,.66*r),film);\n"
            "}\n"
            "float hallFinish(uint tag,float r,float metal,float f){\n"
            "    if(f<=0.||tag!=32u||metal>=.05)return r;\n"
            "    // Broaden varnished dielectric highlights while retaining texture order.\n"
            "    float w=smoothstep(.22,.35,r)*(1.-smoothstep(.60,.84,r));\n"
            "    return mix(r,sqrt(sqrt(r*r*r*r+f*f*f*f)),w);\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    surface=texelFetch(base,p,0);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    float metal=texelFetch(mat,p,0).g;\n"
            "    surface.a=hallFinish(tag,surface.a,metal,finish.activeLobes.z);\n"
            "    if(finish.activeLobes.x>0.)surface.a=fabricRoughness(tag,surface.a,metal);\n"
            "    if(finish.activeLobes.y>0.)surface.a=eyeRoughness(tag,surface.a,metal);\n"
            "}\n";
    }
    if (!strcmp(name, "world_receiver.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "layout(binding=2) uniform sampler2D base;\n"
            "layout(binding=3) uniform sampler2D mat;\n"
            "layout(binding=4) uniform usampler2D stencilTex;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 debug;\n"
            WORLD_NORMAL_GLSL
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    debug=vec4(0,0,0,1);\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    if(z<=0.)return;\n"
            "    vec4 a=texelFetch(base,p,0);\n"
            "    vec4 m=texelFetch(norms,p,0);\n"
            "    if(pc.opts.x==0.)debug.rgb=pow(max(a.rgb,vec3(0)),vec3(1./2.2));\n"
            "    else if(pc.opts.x==1.)debug.rgb=vec3(a.a,texelFetch(mat,p,0).g,m.a);\n"
            "    else{\n"
            "        uvec3 b=uvec3(round(m.rgb*255.));\n"
            "        vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "        vec3 N=normalOf(e);\n"
            "        vec2 uv=gl_FragCoord.xy/vec2(textureSize(dep,0));\n"
            "        vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "        vec3 V=normalize(pc.eye.xyz*h.w-h.xyz);\n"
            "        debug.rgb=vec3(float(texelFetch(stencilTex,p,0).r)/255.,.5+.5*dot(N,V),.5+.5*dot(N,normalize(pc.sun.xyz)));\n"
            "    }\n"
            "}\n";
    }
    if (!strcmp(name, "world_fixture.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D emission;\n"
            "layout(binding=1) uniform sampler2D base;\n"
            "layout(binding=2) uniform sampler2D mat;\n"
            "layout(binding=3) uniform sampler2D norm;\n"
            "layout(push_constant) uniform Source {float mode;} pc;\n"
            "layout(location=0) out vec4 debug;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    vec3 e=texelFetch(emission,p,0).rgb;\n"
            "    vec4 a=texelFetch(base,p,0);\n"
            "    vec3 b=vec3(a.a,texelFetch(mat,p,0).g,texelFetch(norm,p,0).a);\n"
            "    debug=vec4(any(greaterThan(e,vec3(0)))?(pc.mode>0.?b:a.rgb):vec3(0),1.);\n"
            "}\n";
    }
    if (!strcmp(name, "world_material.frag")) {
        *stage = STAGE_FRAGMENT;
        // Deferred models 2 and 3 repurpose green for skin and hair.
        // They retain diffuse albedo and use dielectric F0, even at G=1.
        return
            "#version 460\n"
            "layout(binding=0) uniform usampler2D stencilTex;\n"
            "layout(binding=1) uniform sampler2D packedTex;\n"
            "layout(location=0) out vec4 surface;\n"
            "vec4 decodeSurface(uint tag,vec4 packedValue){\n"
            "    uint model=(tag>>3u)&7u;\n"
            "    if(model==2u || model==3u) packedValue.g=0.;\n"
            "    // Preserve RGB including window classification in blue. A is local to the decoded material copy.\n"
            "    packedValue.a=tag==1u?1.:(tag==0u?.5:0.);\n"
            "    return packedValue;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    surface=decodeSurface(texelFetch(stencilTex,p,0).r,texelFetch(packedTex,p,0));\n"
            "}\n";
    }

    if (!strcmp(name, "world_emission.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            "layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer FabricMesh {uvec4 v[];};\n"
            "layout(binding=0) uniform sampler2D aux;\n"
            "layout(binding=1) uniform usampler2D stencilTex;\n"
            "layout(binding=2) uniform sampler2D materialTex;\n"
            "layout(binding=3) uniform sampler2D base;\n"
            "layout(push_constant) uniform Source {vec4 cfg;vec4 rule[7];} material;\n"
            "layout(location=0) out vec4 radiance;\n"
            // Recessed gold reflectors have a rougher finish than the
            // lantern glass. Require bright, warm measured emission too.
            "bool recessedLight(vec4 baseColor,float metal,vec3 e){\n"
            "    vec3 c=baseColor.rgb;\n"
            "    return baseColor.a>.41 && baseColor.a<.71 && metal>.51 && metal<.90 &&\n"
            "           c.r>.41 && c.g>=.72*c.r && c.g<=c.r && c.b>.42*c.r && c.b<.66*c.r &&\n"
            "           e.r>1. && e.r>=e.g && e.g>e.b;\n"
            "}\n"
            // Smooth the finish test across texture filtering. Preserve
            // saturated LED colors without equally amplifying white logos.
            "float fixtureGain(float key,vec4 a,float m,vec3 e){\n"
            "    if(key>=0.)return 1.;\n"
            "    float code=-key-1.;\n"
            "    if(recessedLight(a,m,e))return exp2(mod(code,2048.)/64.-8.);\n"
            "    float finish=1.-smoothstep(.012,.035,max(abs(a.a-.314),abs(m-.2)));\n"
            "    float peak=max(e.r,max(e.g,e.b));\n"
            "    float chroma=1.-min(e.r,min(e.g,e.b))/max(peak,1e-6);\n"
            "    float weight=finish*smoothstep(.15,.80,chroma);\n"
            "    return exp2(weight*(floor(code/2048.)/64.-8.));\n"
            "}\n"
            WORLD_DISPLAY_GLSL
            "float exteriorGain(vec3 config,vec4 a,float m,vec3 e){\n"
            "    float gain=m>.67&&a.a<.4&&e.r>=e.b?config.y:fixtureGain(config.z,a,m,e);\n"
            "    float code=fract(config.x)*2048.;\n"
            "    if(code<1.)return gain;\n"
            "    // Printed shop displays have a metallic backing. Avoid treating\n"
            "    // warm lettering as a street lamp and blue lettering as unlit.\n"
            "    return exp2(mix(log2(gain),(code-1.)/64.-8.,displayMask(a,m)));\n"
            "}\n"
            // Some window LODs are tagged 0 instead of 1. Only accept the
            // smooth dielectric glazing finish, never the whole terrain class.
            "bool windowPane(uint tag,vec4 a,vec3 packedMat){\n"
            "    return tag==0u && abs(a.a-.1)<.01 && packedMat.g<.01 &&\n"
            "           abs(packedMat.b-.25)<.01 && packedMat.r>.98;\n"
            "}\n"
            "bool hallBulb(float r,float metal,vec3 bulb){\n"
            "    bool amber=abs(r-.266)<.017&&abs(metal-.647)<.012&&\n"
            "        bulb.r>2.3&&bulb.r<2.8&&abs(bulb.g-1.10)<.11&&abs(bulb.b-.36)<.06;\n"
            "    bool globe=abs(r-.604)<.012&&metal<.008&&\n"
            "        all(lessThan(abs(bulb-vec3(2.5)),vec3(.18)));\n"
            "    return amber||globe;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    float gain=abs(material.cfg.x);\n"
            "    vec3 surface=texelFetch(materialTex,p,0).rgb;\n"
            "    float metal=surface.g;\n"
            "    if(material.cfg.w>0.){\n"
            "        // Reconstruct the primary surface, then query just the small\n"
            "        // depth interval around it. The material tag alone covers walls,\n"
            "        // upholstery, picture frames and stairs as well as lamp shades.\n"
            "        radiance=vec4(0.,0.,0.,metal);\n"
            "        if(tag!=32u||metal>.1||surface.r<.6)return;\n"
            "        float z=texelFetch(aux,p,0).r;\n"
            "        if(z<=0.)return;\n"
            "        vec2 uv=(vec2(p)+.5)/vec2(textureSize(aux,0));\n"
            "        mat4 inv=mat4(material.rule[0],material.rule[1],material.rule[2],material.rule[3]);\n"
            "        vec4 h=inv*vec4((2.*uv-1.)*vec2(1,-1),z,1.);\n"
            "        if(abs(h.w)<1e-6)return;\n"
            "        vec3 pos=h.xyz/h.w;\n"
            "        vec3 d=normalize(pos-material.rule[4].xyz);\n"
            "        uvec2 scene=floatBitsToUint(vec2(material.rule[4].w,material.rule[5].x));\n"
            "        FabricMesh mesh=FabricMesh(floatBitsToUint(material.rule[5].yz));\n"
            "        rayQueryEXT q;\n"
            "        rayQueryInitializeEXT(q,accelerationStructureEXT(scene),gl_RayFlagsNoOpaqueEXT,255,pos-d*.004,0.,d,.008);\n"
            "        while(rayQueryProceedEXT(q)){\n"
            "            uint i=3u*uint(rayQueryGetIntersectionPrimitiveIndexEXT(q,false));\n"
            "            if((mesh.v[i].w>>24)!=254u||mesh.v[i+1].w!=0u)continue;\n"
            "            uint kind=mesh.v[i+2].w;\n"
            "            if(kind==6u||kind==7u){\n"
            "                vec3 power=kind==6u?vec3(2.15,1.96,1.72):vec3(2.8,2.52,2.17);\n"
            "                radiance.rgb=material.cfg.w*power;\n"
            "                rayQueryTerminateEXT(q);\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "        return;\n"
            "    }\n"
            "    if(tag==0u && material.cfg.x<0.){\n"
            "        // Auxiliary RGB is baked light on most other interior surfaces.\n"
            "        vec3 bulb=max(texelFetch(aux,p,0).rgb,vec3(0));\n"
            "        if(hallBulb(texelFetch(base,p,0).a,metal,bulb)){\n"
            "            radiance=vec4(bulb*material.cfg.z*gain,metal);\n"
            "            return;\n"
            "        }\n"
            "    }\n"
            "    bool source=tag==1u||windowPane(tag,texelFetch(base,p,0),surface);\n"
            "    vec3 e=source?max(texelFetch(aux,p,0).rgb,vec3(0)):vec3(0);\n"
            "    if((material.cfg.y>0.||material.cfg.z!=1.||material.cfg.w<0.)&&any(greaterThan(e,vec3(0)))){\n"
            "        vec4 albedo=texelFetch(base,p,0);\n"
            "        gain*=exteriorGain(material.cfg.yzw,albedo,metal,e);\n"
            "        vec3 key=round(clamp(albedo.rgb,0.,1.)*255.);\n"
            "        for(int i=0;i<int(material.cfg.y);i++){\n"
            "            // Wetness can move the same material along a color segment.\n"
            "            // Endpoints are two RGB8 values packed per channel.\n"
            "            vec3 a=floor(material.rule[i].rgb/256.);\n"
            "            vec3 delta=mod(material.rule[i].rgb,256.)-a;\n"
            "            float len2=dot(delta,delta);\n"
            "            float t=clamp(dot(key-a,delta)/max(len2,1.),0.,1.);\n"
            "            vec3 error=abs(key-a-t*delta);\n"
            "            if(all(lessThanEqual(error,vec3(len2>0.?1.:0.)))){\n"
            "                gain*=material.rule[i].w;\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    radiance=vec4(min(vec3(65504.),gain*e),metal);\n"
            "}\n";
    }
    if (!strcmp(name, "world_meter.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(binding=1) uniform sampler2D surface;\n"
            "layout(binding=2) uniform sampler2D albedo;\n"
            "layout(binding=3) uniform sampler2D visibility;\n"
            "layout(binding=4) uniform sampler2D previous;\n"
            "layout(push_constant) uniform Exposure {vec4 source;vec4 direction;vec4 mode;} pc;\n"
            "layout(location=0) out float ev;\n"
            WORLD_NORMAL_GLSL
            "void main(){\n"
            "    vec3 Y=vec3(.2126,.7152,.0722);\n"
            "    float sum=0.,count=0.;\n"
            "    ivec2 size=textureSize(light,0);\n"
            "    for(int y=0;y<18;y++)for(int x=0;x<32;x++){\n"
            "        ivec2 p=ivec2((vec2(x,y)+.5)*vec2(size)/vec2(32,18));\n"
            "        vec4 m=texelFetch(surface,p,0);\n"
            "        if(m.w<=0.)continue;\n"
            "        float nl=max(0.,dot(normalOf(m.xy),pc.direction.xyz));\n"
            "        ivec2 dims=textureSize(visibility,0);\n"
            "        ivec2 s=all(equal(size,dims))?p:min(2*p+1,dims-1);\n"
            "        vec3 direct=pc.source.rgb*(texelFetch(visibility,s,0).r*nl/3.14159265);\n"
            "        vec3 rho=texelFetch(albedo,all(equal(size,textureSize(albedo,0)))?p:min(2*p+1,textureSize(albedo,0)-1),0).rgb;\n"
            "        vec4 mask=texelFetch(visibility,p,0);\n"
            "        float l=dot(Y,rho*(direct+texelFetch(light,p,0).rgb)+(pc.direction.w>0.?mask.gba:vec3(0)));\n"
            "        // Raw sparse paths often miss every emitter. Keep zero samples\n"
            "        // from pulling the log average many stops below the filtered value.\n"
            "        sum+=log2(max(l,mix(1e-6,.001,pc.mode.x)));count+=1.;\n"
            "    }\n"
            "    float key=mix(.18,.065,pc.mode.x);\n"
            "    ev=count>0.?clamp(log2(key)-sum/count,0.,13.):0.;\n"
            "    if(pc.source.w>0.)ev=mix(texelFetch(previous,ivec2(0),0).r,ev,.06);\n"
            "}\n";
    }
    if (!strcmp(name,"world_apply.frag") || !strcmp(name,"world_apply_lamp.frag")) {
        *stage = STAGE_FRAGMENT;
        static const char body[]=
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D albedo;\n"
            "layout(binding=3) uniform sampler2D normals;\n"
            "layout(binding=4) uniform sampler2D surface;\n"
            "layout(binding=5) uniform sampler2D lightingOrMaterial;\n"
            "layout(binding=6) uniform sampler2D visibility;\n"
            "layout(binding=7) uniform sampler2D meter;\n"
            "#ifdef LAMP_MARK\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 prm;vec2 dims;uvec2 address;vec4 opts;} pc;\n"
            "#else\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 prm;vec4 dims;vec4 opts;} pc;\n"
            "#endif\n"
            "layout(location=0) out vec4 color;\n"
            WORLD_DISPLAY_GLSL
            WORLD_NORMAL_GLSL
            "// Directional single-scattering GGX excess over normal-incidence F0.\n"
            "// Fourth-order fit to a visible-normal integration, with a conservative fit margin.\n"
            "float directionalLoss(float rough,float nv){\n"
            "    float r=clamp((rough-.65)/.35,-1.,1.),v=2.*clamp(nv,0.,1.)-1.;\n"
            "    float k0=(0.012951426+v*(-0.034370791+v*(0.034112346+v*(-0.020998532+v*0.008817429))));\n"
            "    float k1=(-0.019246285+v*(0.062356917+v*(-0.058620223+v*(0.003205204+v*0.012455294))));\n"
            "    float k2=(0.011468320+v*(-0.056096203+v*(0.064065089+v*(0.003829672+v*-0.023621371))));\n"
            "    float k3=(0.004417776+v*(0.018224456+v*(-0.062515903+v*(0.012871647+v*0.030534597))));\n"
            "    float k4=(-0.006643860+v*(0.004934098+v*(0.028729191+v*(-0.015647384+v*-0.014393548))));\n"
            "    return max(0.,(k0+r*(k1+r*(k2+r*(k3+r*k4)))));\n"
            "}\n"
            "// Qualitative Oren-Nayar diffuse. Convert estimated GGX slope to a bounded\n"
            "// angular spread; the game exports perceptual roughness rather than a slope PDF.\n"
            "float directResponse(vec3 V,vec3 L,float nv,float nl,float rough){\n"
            "    float sigma=.46*rough*rough, s=sigma*sigma;\n"
            "    float A=1.-.5*s/(s+.33), B=.45*s/(s+.09);\n"
            "    float proj=max(dot(V,L)-nl*nv,0.);\n"
            "    return A+B*proj/max(.08,max(nv,nl));\n"
            "}\n"
            "#ifdef LAMP_MARK\n"
            "float lampWeight(ivec2 p,vec4 receiver,vec4 glow,float z){\n"
            "    if(glow.a<.81||receiver.a>.41||texelFetch(normals,p,0).a<.97)return 0.;\n"
            "    vec3 e=glow.rgb;\n"
            "    if(e.r<.75||e.b>e.r*.82||e.g<.72*e.r||e.g>1.17*e.r)return 0.;\n"
            "    vec4 mat=texelFetch(lightingOrMaterial,p,0);\n"
            "    if(mat.a<.99||mat.g<.81)return 0.;\n"
            "    LampHit marker=LampHit(pc.address);\n"
            "    uint marked=marker.z[p.y*textureSize(dep,0).x+p.x];\n"
            "    if((marked&1u)!=0u)return 0.;\n"
            "    float hit=uintBitsToFloat(marked>>1u);\n"
            "    if(!(hit>0.&&abs(hit-z)<=max(1.e-8,z*2.e-6)))return 0.;\n"
            "    return smoothstep(.75,2.,e.r);\n"
            "}\n"
            "#endif\n"
            "void main(){\n"
            "    ivec2 full=textureSize(dep,0);\n"
            "#ifdef LAMP_MARK\n"
            "    ivec2 p=clamp(ivec2(gl_FragCoord.xy),ivec2(0),full-1);\n"
            "#else\n"
            "    ivec2 p=clamp(ivec2(gl_FragCoord.xy*vec2(full)/pc.dims.zw),ivec2(0),full-1);\n"
            "#endif\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    if(z<=0.){color=vec4(0,0,0,1);return;}\n"
            "    vec3 rho=texelFetch(albedo,p,0).rgb;\n"
            "    float luma=sqrt(max(0.,dot(rho,vec3(.2126,.7152,.0722))));\n"
            "    uvec3 b=uvec3(round(texelFetch(normals,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    vec3 N=normalOf(e);\n"
            "    // Half-resolution rays originate at full-resolution texel 2*q+1.\n"
            "    bool nativeSize=all(equal(textureSize(light,0),full));\n"
            "    vec2 coord=nativeSize?vec2(p):(vec2(p)-1.)*.5;\n"
            "    ivec2 hi=textureSize(light,0)-1;\n"
            "    if(p.x==full.x-1)coord.x=float(hi.x);\n"
            "    if(p.y==full.y-1)coord.y=float(hi.y);\n"
            "    vec2 f=fract(coord);\n"
            "    vec3 reflected=vec3(0);\n"
            "    vec4 sum=vec4(0);\n"
            "    float glossWeight=0.;\n"
            "    bool glossy=pc.opts.w>0.&&pc.eye.w>1.;\n"
            "    bool guideGloss=glossy&&!nativeSize&&pc.opts.z!=4.;\n"
            "    vec4 receiver=texelFetch(albedo,p,0);\n"
            "    vec4 props=glossy?texelFetch(lightingOrMaterial,p,0):vec4(0);\n"
            "    float receiverMetal=pc.opts.y<0.?props.a:props.g;\n"
            "    float weight=0.;\n"
            "    for(int i=0;i<(nativeSize?1:4);i++){\n"
            "        ivec2 o=ivec2(i&1,i>>1);\n"
            "        ivec2 q=clamp(ivec2(floor(coord))+o,ivec2(0),hi);\n"
            "        vec4 m=texelFetch(surface,q,0);\n"
            "        float dz=abs(z-m.w)/max(z,.000001);\n"
            "        float agreement=smoothstep(.45,.94,dot(N,normalOf(m.xy)));\n"
            "        float material=1.-.85*smoothstep(.06,.25,abs(m.z-luma));\n"
            "        vec2 area=mix(1.-f,f,vec2(o));\n"
            "        float w=area.x*area.y*exp(-dz*54.)*agreement*material;\n"
            "        if(glossy){\n"
            "            float g=w;\n"
            "            if(guideGloss&&g>0.){\n"
            "                // Radiance already contains the sampled surface BRDF.\n"
            "                // Keep a shiny metal neighbor out of a matte receiver.\n"
            "                ivec2 origin=min(2*q+1,full-1);\n"
            "                vec4 neighbor=texelFetch(albedo,origin,0);\n"
            "                vec4 properties=texelFetch(lightingOrMaterial,origin,0);\n"
            "                float metal=pc.opts.y<0.?properties.a:properties.g;\n"
            "                float roughGap=abs(receiver.a-neighbor.a);\n"
            "                float metalGap=abs(receiverMetal-metal);\n"
            "                float tintGap=length(receiver.rgb-neighbor.rgb)*max(metal,receiverMetal);\n"
            "                g*=1.-smoothstep(.055,.25,roughGap);\n"
            "                g*=1.-smoothstep(.08,.38,metalGap);\n"
            "                g*=1.-smoothstep(.1,.55,tintGap);\n"
            "            }\n"
            "            reflected+=g*texelFetch(visibility,q,0).gba;\n"
            "            glossWeight+=g;\n"
            "        }\n"
            "        sum+=w*texelFetch(light,q,0);\n"
            "        weight+=w;\n"
            "    }\n"
            "    vec4 gi=sum/max(weight,.035);\n"
            "    // A subpixel face can miss every compatible bilinear tap. Complete\n"
            "    // only the missing diffuse weight with nearby traced samples. Do\n"
            "    // not borrow glossy lobes, cross silhouettes or touch full-res GI.\n"
            "    if(!nativeSize&&weight<.035&&pc.opts.w>0.&&pc.opts.z!=3.){\n"
            "        vec4 rescue=vec4(0);\n"
            "        for(int j=0;j<16;j++){\n"
            "            ivec2 q=ivec2(floor(coord))+ivec2(j&3,j>>2)-1;\n"
            "            vec2 d=vec2(q)-coord;\n"
            "            if(dot(d,d)>3.25||any(lessThan(q,ivec2(0)))||any(greaterThan(q,hi)))continue;\n"
            "            vec4 m=texelFetch(surface,q,0);\n"
            "            float dz=abs(m.w-z)/max(z,1.e-7);\n"
            "            float w=(1.-smoothstep(.004,.024,dz))*smoothstep(.68,.96,dot(N,normalOf(m.xy)));\n"
            "            w*=1.-smoothstep(.04,.18,abs(m.z-luma));\n"
            "            if(w<=0.)continue;\n"
            "            w*=exp(-dot(d,d));\n"
            "            rescue+=vec4(texelFetch(light,q,0).rgb,1.)*w;\n"
            "        }\n"
            "        gi.rgb+=(1.-weight/.035)*rescue.rgb/max(.08,rescue.a);\n"
            "    }\n"
            "    if(pc.opts.w>0.){\n"
            "        vec3 L=normalize(pc.prm.xyz);\n"
            "        float v=all(equal(textureSize(visibility,0),full))?texelFetch(visibility,p,0).r:textureLod(visibility,(vec2(p)+.5)/vec2(full),0.).r;\n"
            "        float nl=max(dot(N,L),0.);\n"
            "        vec3 diffuse=rho, spec=vec3(0);\n"
            "        float diffuseSun=1.;\n"
            "        if(pc.eye.w>0.){\n"
            "            vec4 properties=texelFetch(lightingOrMaterial,p,0);\n"
            "            float metal=clamp(pc.opts.y<0.?properties.a:properties.g,0.,1.);\n"
            "            float rough=clamp(texelFetch(albedo,p,0).a,.045,1.);\n"
            "            vec3 F0=mix(vec3(.04*texelFetch(normals,p,0).a),rho,metal);\n"
            "            diffuse=rho*(1.-metal)*(1.-F0);\n"
            "            vec2 uv=(vec2(p)+.5)/vec2(full);\n"
            "            vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "            vec3 V=normalize(vec3(pc.prm.w,pc.dims.xy)*h.w-h.xyz);\n"
            "            float nv=dot(N,V);\n"
            "            // Exterior tag 1 and very rough tag 0. Fade out at low roughness and on emitting pixels.\n"
            "            if(pc.eye.w>2.5 && pc.opts.y>=0. && properties.a>.25 && metal<.25 && rough>.30 && nv>0.){\n"
            "                float terrain=properties.a>.75 ? 1. : smoothstep(.96,.995,rough);\n"
            "                float emitting=pc.opts.w==.25 ? length(texelFetch(meter,p,0).rgb) : 0.;\n"
            "                float mixWeight=terrain*(1.-smoothstep(.04,.25,metal))*smoothstep(.30,.39,rough)\n"
            "                          *smoothstep(.0,.055,nv)*(1.-smoothstep(.0,.001,emitting));\n"
            "                float lost=directionalLoss(rough,nv)+.0035;\n"
            "                diffuse*=1.-lost*mixWeight;\n"
            "                diffuseSun=mix(1.,directResponse(V,L,nv,nl,rough),mixWeight);\n"
            "            }\n"
            "            if(nv>0.&&nl>0.){\n"
            "                vec3 H=normalize(V+L);\n"
            "                float nh=clamp(dot(N,H),0.,1.),vh=clamp(dot(V,H),0.,1.);\n"
            "                float a2=rough*rough*rough*rough;\n"
            "                float d=(1.-nh*nh)+nh*nh*a2;\n"
            "                float D=a2/(3.14159265*d*d);\n"
            "                float G=.5/max(1e-6,nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2));\n"
            // Shared upright blade normals can cross N.V=0 together on
            // an entire scanline. Fade the rough dielectric sun lobe over
            // the last three degrees instead of cutting it off at grazing.
            "                float horizon=mix(1.,smoothstep(0.,.052,nv),\n"
            "                                  (1.-metal)*smoothstep(.55,.9,rough));\n"
            "                spec=(F0+(1.-F0)*pow(1.-vh,5.))*D*G*horizon;\n"
            "            }\n"
            "        }\n"
            "        vec3 direct=(diffuse*diffuseSun/3.14159265+spec)*pc.eye.rgb*(nl*v);\n"
            "        vec3 indirect=diffuse*gi.rgb+reflected/max(glossWeight,.035);\n"
            "        if(pc.opts.z<0.){\n"
            "            vec3 Y=vec3(.2126,.7152,.0722);\n"
            "            color=vec4(dot(indirect,Y)/max(dot(direct+indirect,Y),1e-6),0.,1.,1.);return;\n"
            "        }\n"
            "        vec3 rgb=pc.opts.z==1.?indirect:pc.opts.z==2.?direct:direct+indirect;\n"
            "        if(pc.opts.y<0.&&(pc.opts.z==0.||pc.opts.z==3.||pc.opts.z==4.))rgb+=texelFetch(lightingOrMaterial,p,0).rgb;\n"
            "        if(pc.opts.w==.5){\n"
            "            rgb*=exp2(texelFetch(meter,ivec2(0),0).r);\n"
            "            rgb/=1.+dot(rgb,vec3(.2126,.7152,.0722));\n"
            "        }else if(pc.opts.w==.25){\n"
            "            vec3 e=texelFetch(meter,p,0).rgb;\n"
            "            // Shoulder for directly viewed bulbs before the native lens\n"
            "            // pass. Preserve chromaticity and all transported energy.\n"
            "            float y=dot(e,vec3(.2126,.7152,.0722));\n"
            "            float k=abs(pc.opts.x);\n"
            "            if(k>0.&&y>0.){\n"
            "                float scale=y>k?(k/y)*(2.-k/y):1.;\n"
            "                if(pc.opts.x<0.){\n"
            "                    // White lettering and printed products need highlight\n"
            "                    // contrast. This affects the camera only, never the rays.\n"
            "                    float mask=displayMask(texelFetch(albedo,p,0),texelFetch(meter,p,0).a);\n"
            "                    float t=y/(.075*k);\n"
            "                    float detail=t>1.?(1.+log(t))/t:1.;\n"
            "                    scale=mix(scale,detail,mask);\n"
            "                }\n"
            "                if(pc.opts.y>0.){\n"
            "                    float mask=paneMask(receiver,texelFetch(meter,p,0).a,texelFetch(normals,p,0).a,e);\n"
            "                    scale=paneScale(y,pc.opts.y,scale,mask);\n"
            "                }\n"
            "#ifdef LAMP_MARK\n"
            "                float m=lampWeight(p,receiver,texelFetch(meter,p,0),z);\n"
            "                scale=paneScale(y,pc.eye.w-3.,scale,m);\n"
            "#endif\n"
            "                e*=scale;\n"
            "            }\n"
            "            rgb+=e;\n"
            "        }else rgb*=pc.opts.w;\n"
            "        color=vec4(rgb,0.);\n"
            "        return;\n"
            "    }\n"
            "    float ao=clamp(1.-gi.a*pc.prm.z,.1,1.);\n"
            "    vec3 bounce=rho*gi.rgb*pc.prm.y;\n"
            "    if(pc.opts.z<0.){\n"
            "        vec3 Y=vec3(.2126,.7152,.0722);\n"
            "        float base=max(0.,dot(texelFetch(lightingOrMaterial,ivec2(gl_FragCoord.xy),0).rgb,Y));\n"
            "        float add=max(0.,dot(bounce,Y));\n"
            "        color=vec4(add/max(base*ao+add,1e-6),1.-ao,1.,1.);return;\n"
            "    }\n"
            "    color=pc.opts.z==1.?vec4(gi.rgb,1.):pc.opts.z==2.?vec4(vec3(ao),1.):vec4(bounce,ao);\n"
            "}\n";
        if(!strcmp(name,"world_apply.frag"))return body;
        static const char prefix[]=
            "#version 460\n#define LAMP_MARK\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
            "layout(buffer_reference,std430,buffer_reference_align=4) readonly buffer LampHit {uint z[];};\n";
        static __thread char text[sizeof prefix+sizeof body];
        memcpy(text,prefix,sizeof prefix-1);
        memcpy(text+sizeof prefix-1,strchr(body,'\n')+1,sizeof body-sizeof("#version 460\n")+1);
        return text;
    }
    if (!strcmp(name, "sun.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "layout(binding=2) uniform sampler2D original;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "void main(){\n"
            "    ivec2 pixel=ivec2(gl_FragCoord.xy);\n"
            "    float base=texelFetch(original,pixel,0).r;\n"
            "    color=vec4(base,base,1.,1.);\n"
            "    ivec2 p=clamp(ivec2(gl_FragCoord.xy*pc.dims.zw/pc.dims.xy),ivec2(0),textureSize(dep,0)-1);\n"
            "    vec2 uv=(vec2(p)+.5)/pc.dims.zw;\n"
            "    float z=texelFetch(dep,p,0).r;\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1.,-1.),z,1.);\n"
            "    if(z<=0.||abs(h.w)<1e-6)return;\n"
            "    vec3 P=h.xyz/h.w;\n"
            "    float dist=length(P-pc.eye.xyz);\n"
            "    if(dist>70.)return;\n"
            "    uvec3 b=uvec3(round(texelFetch(norms,p,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.) n.xy=(1.-abs(e.yx))*sign(e.xy);\n"
            "    n=normalize(n);\n"
            "    vec3 L=normalize(pc.sun.xyz);\n"
            "    if(dot(n,L)<0.)n=-n;\n"
            "    vec3 origin=P+n*(.011+.00045*dist);\n"
            "    vec3 T=normalize(cross(L,abs(L.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "    vec3 B=cross(L,T);\n"
            "    uvec2 addr=floatBitsToUint(vec2(pc.eye.w,pc.sun.w));\n"
            "    float phase=6.283185*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n"
            "    float hits=0.;\n"
            "    const int taps=12;\n"
            "    for(int i=0;i<taps;i++){\n"
            "        float theta=phase+float(i)*2.39996323;\n"
            "        vec3 dir=L+pc.opts.x*sqrt((float(i)+.5)/float(taps))*(cos(theta)*T+sin(theta)*B);\n"
            "        rayQueryEXT q;\n"
            "        rayQueryInitializeEXT(q,accelerationStructureEXT(addr),gl_RayFlagsOpaqueEXT|gl_RayFlagsTerminateOnFirstHitEXT,255,origin,.023,dir,85.);\n"
            "        while(rayQueryProceedEXT(q)){}\n"
            "        if(rayQueryGetIntersectionTypeEXT(q,true)==gl_RayQueryCommittedIntersectionTriangleEXT)hits+=1.;\n"
            "    }\n"
            "    float visibility=1.-hits/float(taps);\n"
            "    // Keep the native shadow for uncaptured casters and outside the capture radius.\n"
            "    float v=mix(base,min(base,visibility),pc.opts.y*(1.-smoothstep(43.,70.,dist)));\n"
            "    color=vec4(v,base,visibility,1.);\n"
            "}\n";
    }
    if (!strcmp(name, "sss.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 450\n"
            "layout(binding=0) uniform sampler2D depthTex;\n"
            "layout(binding=1) uniform usampler2D stencilTex;\n"
            "layout(binding=2) uniform sampler2D baseTex;\n"
            "layout(binding=3) uniform sampler2D lightTex;\n"
            "layout(binding=4) uniform sampler2D normalTex;\n"
            "// Scarlet packs two 12-bit octahedral coordinates into RGB8.\n"
            "vec3 surface(ivec2 q){\n"
            "    uvec3 b=uvec3(round(texelFetch(normalTex,q,0).rgb*255.));\n"
            "    vec2 e=vec2(b.x*16u+(b.y>>4),(b.y&15u)*256u+b.z)*(2./4095.)-1.;\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.) n.xy=(1.-abs(e.yx))*sign(e.xy);\n"
            "    return normalize(n);\n"
            "}\n"
            "layout(push_constant) uniform Params { mat4 invVP; vec4 camera; vec4 tune; vec4 dims; vec4 projection; } pc;\n"
            "layout(location=0) out vec4 result;\n"
            "// Use ratios in linear albedo so shading and exposure cannot move the mask.\n"
            "float skin(vec3 a,uint tag){\n"
            "    if(tag==0x15u) return 1.;\n"
            "    vec2 gb=a.gb/max(a.r,.001);\n"
            "    float scarlet=(1.-smoothstep(.085,.18,gb.x))*(1.-smoothstep(.025,.065,gb.y));\n"
            "    return scarlet*smoothstep(.035,.12,a.r);\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy), hi=textureSize(lightTex,0)-1;\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    // Scarlet skin and creature body draws. Clothing (04), eyes (06) and hair (1f) stay sharp.\n"
            "    bool actor=tag==0x15u || tag==0x16u;\n"
            "    vec3 a=texelFetch(baseTex,p,0).rgb;\n"
            "    float mask=actor ? skin(a,tag) : 0.;\n"
            "    result=vec4(0);\n"
            "    if(pc.tune.y>0.){\n"
            "        result=vec4(tag==0x16u?mask:0.,tag==0x15u?mask:0.,0.,1.);\n"
            "        return;\n"
            "    }\n"
            "    if(mask<.01) return;\n"
            "    float z=texelFetch(depthTex,p,0).r;\n"
            "    vec2 ndc=gl_FragCoord.xy/pc.dims.zw*2.-1.;\n"
            "    vec4 world=pc.invVP*vec4(ndc.x,pc.tune.z*ndc.y,z,1.);\n"
            "    if(abs(world.w)<1e-6) return;\n"
            "    float d=length(world.xyz/world.w-pc.camera.xyz);\n"
            "    float radius=.023*pc.dims.w/max(2.*d*pc.projection.y,.01);\n"
            "    if(radius<.65) return;\n"
            "    vec3 center=texelFetch(lightTex,p,0).rgb;\n"
            "    vec3 sum=vec3(0), mass=vec3(1);\n"
            "    // Two staggered rings. Diffuse incident light, retaining local pigment.\n"
            "    for(int i=0;i<16;i++){\n"
            "        float theta=float(i)*.78539816+(i<8?0.:.39269908);\n"
            "        float r=i<8?.36:1.;\n"
            "        ivec2 t=clamp(p+ivec2(round(vec2(cos(theta),sin(theta))*min(radius,18.)*r)),ivec2(0),hi);\n"
            "        if(texelFetch(stencilTex,t,0).r!=tag) continue;\n"
            "        vec3 b=texelFetch(baseTex,t,0).rgb;\n"
            "        float tz=texelFetch(depthTex,t,0).r;\n"
            "        float dz=abs(tz-z)*d/max(z,1e-6);\n"
            "        float accept=skin(b,tag)*(1.-smoothstep(.008,.032,dz))*(1.-smoothstep(.04,.21,length(a-b)));\n"
            "        vec3 w=accept*(i<8?vec3(.86,.43,.22):vec3(.31,.038,.006));\n"
            "        vec3 tap=texelFetch(lightTex,t,0).rgb*(a+.06)/(b+.06);\n"
            "        sum+=w*clamp(tap-center,-center*.70,center*1.6+.045);\n"
            "        mass+=w;\n"
            "    }\n"
            "    result.rgb=sum/mass*(mask*pc.tune.x*smoothstep(.65,1.6,radius));\n"
            "    if(pc.tune.w<=0.) return;\n"
            "    float pixelsPerM=radius/.023;\n"
            "    // Integrate supported skin width across projected cross sections.\n"
            "    // Smooth normals estimate curvature without exposing triangle edges.\n"
            "    vec3 incoming=center;\n"
            "    float support=1., optical=0., curvature=0.;\n"
            "    const float radii[5]=float[5](.004,.009,.017,.031,.054);\n"
            "    for(int k=0;k<6;k++){\n"
            "        float theta=float(k)*.52359878;\n"
            "        vec2 axis=vec2(cos(theta),sin(theta));\n"
            "        vec2 halfWidth=vec2(0.), openSide=vec2(1.);\n"
            "        float bend=0.;\n"
            "        for(int j=0;j<5;j++){\n"
            "            float r=radii[j];\n"
            "            ivec2 offset=ivec2(round(axis*r*pixelsPerM));\n"
            "            vec2 sag=vec2(0.);\n"
            "            float paired=1.;\n"
            "            for(int side=0;side<2;side++){\n"
            "                ivec2 q=p+(side==0?offset:-offset);\n"
            "                if(any(lessThan(q,ivec2(0))) || any(greaterThan(q,hi))){\n"
            "                    paired=0.;\n"
            "                    halfWidth[side]+=.07*openSide[side];\n"
            "                    openSide[side]=0.;\n"
            "                    continue;\n"
            "                }\n"
            "                float tz=texelFetch(depthTex,q,0).r;\n"
            "                float dz=(z-tz)*d/max(tz,1e-6);\n"
            "                bool same=texelFetch(stencilTex,q,0).r==tag;\n"
            "                float occluded=1.-smoothstep(-.02-r,-.005,dz);\n"
            "                float behind=smoothstep(.009+.65*r,.024+1.35*r,dz);\n"
            "                // An occluder is not evidence of thin skin.\n"
            "                if(!same) occluded=1.-behind;\n"
            "                halfWidth[side]+=.07*openSide[side]*occluded;\n"
            "                openSide[side]*=(1.-occluded)*(1.-behind);\n"
            "                halfWidth[side]+=openSide[side]*(r-(j>0?radii[j-1]:0.));\n"
            "                sag[side]=dz;\n"
            "                paired*=same ? openSide[side] : 0.;\n"
            "                if(same && j>=2){\n"
            "                    vec3 b=texelFetch(baseTex,q,0).rgb;\n"
            "                    float w=openSide[side]*skin(b,tag)*(1.-smoothstep(.10,.34,length(a-b)));\n"
            "                    incoming+=w*min(texelFetch(lightTex,q,0).rgb*(a+.06)/(b+.06),center*3.+.15);\n"
            "                    support+=w;\n"
            "                }\n"
            "            }\n"
            "            if(j>=1 && j<=3 && paired>0. && pc.projection.w>0.){\n"
            "                vec3 dn=surface(p+offset)-surface(p-offset);\n"
            "                // Radius of curvature corrected for tilt; fade subpixel estimates.\n"
            "                float slope=(sag.x-sag.y)/max(2.*r,.001);\n"
            "                float invR=length(dn)*inversesqrt(1.+slope*slope)/(2.*r);\n"
            "                bend+=paired*smoothstep(6.,44.,invR)*smoothstep(2.,6.,r*pixelsPerM);\n"
            "            }\n"
            "        }\n"
            "        halfWidth+=.018*openSide;\n"
            "        float width=halfWidth.x+halfWidth.y;\n"
            "        float path=max(.012,2.*sqrt((halfWidth.x+.003)*(halfWidth.y+.003)));\n"
            "        optical+=exp(-32.*mix(width,path,.48));\n"
            "        curvature+=min(1.,bend/2.);\n"
            "    }\n"
            "    float thin=clamp(.025+optical*.28+curvature*.119,0.,.9);\n"
            "    vec3 trans=vec3(thin,thin*thin*.64,thin*thin*.21);\n"
            "    vec3 incident=incoming/support;\n"
            "    vec3 back=max(incident-center,vec3(0))+.80*incident;\n"
            "    result.rgb+=pc.tune.w*mask*smoothstep(1.,4.,radius)*trans*\n"
            "        min(back,center*1.35+.045)*vec3(1.42,1.05,.68);\n"
            "}\n";
    }
    if (!strcmp(name, "sss_view.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 450\n"
            "layout(binding=0) uniform sampler2D hdr;\n"
            "layout(binding=1) uniform sampler2D correction;\n"
            "layout(location=0) out vec4 result;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    vec3 x=max(vec3(0),texelFetch(hdr,p,0).rgb+texelFetch(correction,p,0).rgb);\n"
            "    x*=1.1;\n"
            "    vec3 c=clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.,1.);\n"
            "    result=vec4(pow(c,vec3(1./2.2)),1.);\n"
            "}\n";
    }
    if (!strcmp(name, "sss_add.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 450\n"
            "layout(binding=0) uniform sampler2D delta;\n"
            "layout(location=0) out vec4 result;\n"
            "void main(){ result=texelFetch(delta,ivec2(gl_FragCoord.xy),0); }\n";
    }
    if (!strcmp(name, "pastel.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 450\n"
            "layout(binding=0) uniform sampler2D depthTex;\n"
            "layout(binding=1) uniform usampler2D stencilTex;\n"
            "layout(binding=2) uniform sampler2D scene;\n"
            "layout(push_constant) uniform Grade { vec4 cfg; vec4 pad; } pc;\n"
            "layout(location=0) out vec4 result;\n"
            "// Soft quadrant filter. Prefer coherent brush-sized patches without\n"
            "// snapping between quadrants as the camera moves.\n"
            "bool actor(uint s){ return (s & 0xf0u)==0x30u; }\n"
            "vec3 wash(ivec2 p,vec3 center,float z,float radius){\n"
            "    ivec2 hi=textureSize(scene,0)-1;\n"
            "    vec3 sum=vec3(0);\n"
            "    float total=0.0;\n"
            "    for(int q=0;q<4;q++){\n"
            "        vec2 dir=vec2((q&1)==0?-1:1,(q&2)==0?-1:1);\n"
            "        vec3 avg=center;\n"
            "        float l=dot(center,vec3(.24,.67,.09));\n"
            "        vec2 moments=vec2(l,l*l);\n"
            "        float mass=1.0;\n"
            "        for(int i=0;i<4;i++){\n"
            "            vec2 tap=i==0?vec2(.36,.36):i==1?vec2(1,.2):i==2?vec2(.2,1):vec2(.82,.82);\n"
            "            ivec2 t=clamp(p+ivec2(round(tap*dir*radius)),ivec2(0),hi);\n"
            "            float dz=abs(texelFetch(depthTex,t,0).r-z)/max(z,1e-7);\n"
            "            float w=1.0-smoothstep(.04,.19,dz);\n"
            "            if(actor(texelFetch(stencilTex,t,0).r)) w=0.0;\n"
            "            vec3 c=texelFetch(scene,t,0).rgb;\n"
            "            float v=dot(c,vec3(.24,.67,.09));\n"
            "            w*=1.0-smoothstep(.21,.47,abs(v-l));\n"
            "            avg+=w*c;\n"
            "            moments+=w*vec2(v,v*v);\n"
            "            mass+=w;\n"
            "        }\n"
            "        moments/=mass;\n"
            "        float variance=max(0.0,moments.y-moments.x*moments.x);\n"
            "        float confidence=mass/(1.0+95.0*variance);\n"
            "        sum+=avg*(confidence/mass);\n"
            "        total+=confidence;\n"
            "    }\n"
            "    return sum/total;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 px=ivec2(gl_FragCoord.xy);\n"
            "    vec4 raw=texelFetch(scene,px,0);\n"
            "    vec3 c=raw.rgb;\n"
            "    float z=texelFetch(depthTex,px,0).r;\n"
            "    float distanceZ=pc.cfg.y/max(z,1e-6);\n"
            "    float farMix=smoothstep(12.0,95.0,distanceZ);\n"
            "    float veil=0.0;\n"
            "    if(pc.cfg.z>0.0 && z>1e-6){\n"
            "        uint s=texelFetch(stencilTex,px,0).r;\n"
            "        if(!actor(s)){\n"
            "            float green=smoothstep(.015,.115,c.g-max(c.r,c.b));\n"
            "            float foliage=s==2u?1.0:green*smoothstep(3.0,12.0,distanceZ);\n"
            "            float land=smoothstep(16.0,60.0,distanceZ);\n"
            "            float amount=(1.-pc.pad.x)*pc.cfg.z*max(foliage,.82*land);\n"
            "            if(amount>.01){\n"
            "                float radius=clamp(pc.cfg.w*(2.5+2.0*land),2.0,9.0);\n"
            "                c=mix(c,wash(px,c,z,radius),.93*amount);\n"
            "                vec3 sage=vec3(.61,.67,.41);\n"
            "                c=mix(c,sage,.155*foliage*amount);\n"
            "                veil=.22*land*amount;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    float y=dot(c,vec3(.24,.67,.09));\n"
            "    float leaf=smoothstep(.02,.22,c.g-max(c.r,c.b));\n"
            "    float sky=smoothstep(.04,.40,c.b-c.r)*smoothstep(.24,.70,c.g);\n"
            "    float red=smoothstep(.04,.32,c.r-max(c.g,c.b));\n"
            "    vec3 ink=vec3(.140,.143,.206);\n"
            "    vec3 paper=vec3(.982,.956,.918);\n"
            "    float tone=y+.038*sin(3.141593*y);\n"
            "    vec3 base=mix(ink,paper,tone);\n"
            "    float chroma=.69+.08*red-.075*leaf-.08*sky;\n"
            "    vec3 col=base+(c-y)*chroma;\n"
            "    col+=leaf*vec3(.058,.013,-.050);\n"
            "    col+=sky*vec3(.014,-.018,.046);\n"
            "    vec3 mist=vec3(.747,.743,.855);\n"
            "    col=mix(col,mist,farMix*(.26-.16*smoothstep(.78,.97,y)));\n"
            "    col=mix(col,vec3(.69,.70,.81),veil);\n"
            "    float fade=smoothstep(0.0,.085,max(max(c.r,c.g),c.b));\n"
            "    // Avoid lifting dark values to blue ink or painting fog over unlit objects.\n"
            "    vec3 neutral=vec3(dot(raw.rgb,vec3(.2126,.7152,.0722)));\n"
            "    vec3 moon=mix(raw.rgb,neutral,.34*(1.-smoothstep(.2,.6,neutral.r)));\n"
            "    vec3 grade=mix(clamp(col,0.0,1.0),moon,pc.pad.x);\n"
            "    result=vec4(mix(raw.rgb,grade,pc.cfg.x*fade),raw.a);\n"
            "}\n";
    }
    // ---- HDR output (F1 > Video > HDR; exec.c vk_hdr_encode): the window's SDR image -> its HDR10 / scRGB image.
    // Everything is paper white bright (cfg.x, in scRGB units of 80 nits) except the game's highlights: above the knee
    // (cfg.z, linear, on the brightest channel) the scene brightens smoothly up to the peak (cfg.y x paper white) - an
    // inverse tone map of the game's SDR picture, as Windows' Auto HDR does. Kept at paper white: what the overlay drew
    // (the window image against `base`, its copy from before the overlay; flags.y) and the game's HUD (the game's shown
    // image against its scene from before the HUD, at the game image's place vp / crop; flags.z, without them nothing is
    // brightened). flags.x: 1 scRGB (linear BT.709), 0 HDR10 (BT.2020, PQ); flags.w: the game image is upside down.
    if (!strcmp(name, "hdr.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D sdr;\n"
               "layout(set = 0, binding = 1) uniform sampler2D base;\n"
               "layout(set = 0, binding = 2) uniform sampler2D shown;\n"
               "layout(set = 0, binding = 3) uniform sampler2D scene;\n"
               "layout(push_constant) uniform P { vec4 vp; vec4 crop; vec4 cfg; vec4 flags; } pc;\n"
               "layout(location = 0) out vec4 o;\n"
               "vec3 lin(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }\n"
               "float mx(vec3 v) { return max(v.r, max(v.g, v.b)); }\n"
               "void main() {\n"
               "  ivec2 p = ivec2(gl_FragCoord.xy);\n"
               "  vec3 c = texelFetch(sdr, p, 0).rgb, l = lin(c);\n"
               "  float ui = pc.flags.y > 0.5 && mx(abs(c - texelFetch(base, p, 0).rgb)) > 1.5 / 255.0 ? 1.0 : 0.0, g = 1.0;\n"
               "  vec2 u = (gl_FragCoord.xy - pc.vp.xy) * pc.vp.zw;\n"
               "  if (pc.flags.z > 0.5 && all(greaterThanEqual(u, vec2(0.0))) && all(lessThanEqual(u, vec2(1.0)))) {\n"
               "    if (pc.flags.w > 0.5) u.y = 1.0 - u.y;\n"
               "    vec2 t = pc.crop.xy + u * pc.crop.zw;\n"
               "    float d = mx(abs(textureLod(shown, t, 0.0).rgb - textureLod(scene, t, 0.0).rgb));\n"
               "    ui = max(ui, smoothstep(2.0 / 255.0, 10.0 / 255.0, d));\n"
               "    float s = clamp((mx(l) - pc.cfg.z) / (1.0 - pc.cfg.z), 0.0, 1.0);\n"
               "    g = mix(1.0 + (pc.cfg.y - 1.0) * s * s, 1.0, ui);\n"
               "  }\n"
               "  l *= g * pc.cfg.x;\n"
               "  if (pc.flags.x > 0.5) { o = vec4(l, 1.0); return; }\n"
               "  const mat3 to2020 = mat3(0.6274, 0.0691, 0.0164, 0.3293, 0.9195, 0.0880, 0.0433, 0.0114, 0.8956);\n"
               "  vec3 n = pow(max(to2020 * l * (80.0 / 10000.0), vec3(0.0)), vec3(0.1593017578125));\n"
               "  o = vec4(pow((0.8359375 + 18.8515625 * n) / (1.0 + 18.6875 * n), vec3(78.84375)), 1.0);\n"
               "}\n";
    }
    // ---- FSR 2's inputs (exec.c fsr2_frame): camera motion vectors and the reactive mask, at the scene's size. The
    // depth (reversed, infinite far plane) at each pixel, its point unjittered (jit.xy: the frame's jitter in pixels,
    // jit.zw: 1 / size), back through this frame's view-projection (inv_cur) and forward through the last frame's
    // (prev): where it was, in pixels from here (FSR 2: current -> previous). The game's clip space has y up (the
    // negative-height viewport). Only the camera moves things: characters (stencil 0x30-0x3F) and foliage (2) also
    // move on their own, so FSR 2 leans on the current frame there (react.x, react.y).
    if (!strcmp(name, "fsr2_mv.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D dep;\n"
               "layout(set = 0, binding = 1) uniform usampler2D sten;\n"
               "layout(set = 0, binding = 2) uniform U { mat4 inv_cur; mat4 prev; vec4 jit; vec4 react; } u;\n"
               "layout(location = 0) out vec2 mv;\n"
               "layout(location = 1) out float rx;\n"
               "void main() {\n"
               "  ivec2 p = ivec2(gl_FragCoord.xy);\n"
               "  float d = max(texelFetch(dep, p, 0).r, 1e-7);\n"
               "  vec2 uv = (gl_FragCoord.xy - u.jit.xy) * u.jit.zw;\n"
               "  vec4 c = u.prev * (u.inv_cur * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0));\n"
               "  vec2 puv = vec2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);\n"
               "  mv = c.w > 0.0 ? (puv - uv) / u.jit.zw : vec2(0.0);\n"
               "  uint s = texelFetch(sten, p, 0).r;\n"
               "  rx = (s & 0xF0u) == 0x30u ? u.react.x : s == 2u ? u.react.y : 0.0;\n"
               "}\n";
    }
    // DLAA for the clothing screen's character (exec.c pv_resolve), before DLSS: its motion vectors as fsr2_mv's, through
    // the character's own transform (camera x its model matrix: the camera stays, the model turns), none where nothing
    // was drawn (alpha 0); and its alpha as a grey picture, resolved by a DLSS feature of its own.
    if (!strcmp(name, "pv_prep.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D dep;\n"
               "layout(set = 0, binding = 1) uniform sampler2D col;\n"
               "layout(set = 0, binding = 2) uniform U { mat4 inv_cur; mat4 prev; vec4 jit; } u;\n"
               "layout(location = 0) out vec2 mv;\n"
               "layout(location = 1) out vec4 al;\n"
               "void main() {\n"
               "  ivec2 p = ivec2(gl_FragCoord.xy);\n"
               "  float a = texelFetch(col, p, 0).a;\n"
               "  al = vec4(a, a, a, 1.0);\n"
               "  if (a <= 0.0) { mv = vec2(0.0); return; }\n"
               "  float d = max(texelFetch(dep, p, 0).r, 1e-7);\n"
               "  vec2 uv = (gl_FragCoord.xy - u.jit.xy) * u.jit.zw;\n"
               "  vec4 c = u.prev * (u.inv_cur * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0));\n"
               "  vec2 puv = vec2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);\n"
               "  mv = c.w > 0.0 ? (puv - uv) / u.jit.zw : vec2(0.0);\n"
               "}\n";
    }
    // After DLSS: the colour (black where nothing was drawn: alpha-weighted already) and the alpha, each resolved, back
    // into the character's image as colour / alpha - the game blends it with SRC_ALPHA, ONE_MINUS_SRC_ALPHA.
    if (!strcmp(name, "pv_combine.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D oc;\n"
               "layout(set = 0, binding = 1) uniform sampler2D oa;\n"
               "layout(location = 0) out vec4 o;\n"
               "void main() {\n"
               "  ivec2 p = ivec2(gl_FragCoord.xy);\n"
               "  float a = clamp(texelFetch(oa, p, 0).r, 0.0, 1.0);\n"
               "  vec3 c = max(texelFetch(oc, p, 0).rgb, vec3(0.0));\n"
               "  o = a > 1.0 / 512.0 ? vec4(min(c / a, vec3(1.0)), a) : vec4(0.0);\n"
               "}\n";
    }
    // ---- post passes before the present (Video tab "Anti-aliasing" / "Upscaler"): exec.c vk_present_draw.
    // Each draws a fullscreen triangle into an image the size of its output; push constants: two vec4.
    if (!strcmp(name, "post.vert")) {
        *stage = STAGE_VERTEX;
        return "#version 450\n"
               "void main() {\n"
               "  vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);\n"
               "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
               "}\n";
    }
    // SMAA 1x (third_party/smaa, runtime/nvn/smaa_data.c): the reference SMAA.hlsl in its GLSL mode, High preset,
    // with an entry point per pass. a = SMAA_RT_METRICS (1 / size, size). The vertex-stage offset helpers run per
    // pixel here. Luma edges (t0 = colour) -> blending weights (t0 = edges, t1 = area, t2 = search) -> neighbourhood
    // blending (t0 = colour, t1 = weights). Vulkan's texture origin is top-left, as SMAA expects (no flips).
    if (!strncmp(name, "smaa_", 5)) {
        *stage = STAGE_FRAGMENT;
        static char *src[3];
        int k = !strcmp(name, "smaa_edge.frag") ? 0 : !strcmp(name, "smaa_weight.frag") ? 1 : !strcmp(name, "smaa_blend.frag") ? 2 : -1;
        if (k < 0) return NULL;
        if (!src[k]) {
            extern const char smaa_hlsl_src[];
            static const char *head =
                "#version 450\n"
                "layout(push_constant) uniform P { vec4 a; vec4 b; } pc;\n"
                "#define SMAA_RT_METRICS pc.a\n"
                "#define SMAA_GLSL_4\n"
                "#define SMAA_PRESET_HIGH\n";
            static const char *mains[3] = {
                "layout(set = 0, binding = 0) uniform sampler2D t0;\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy * SMAA_RT_METRICS.xy;\n"
                "  vec4 off[3];\n"
                "  SMAAEdgeDetectionVS(uv, off);\n"
                "  o = vec4(SMAALumaEdgeDetectionPS(uv, off, t0), 0.0, 0.0);\n"
                "}\n",
                "layout(set = 0, binding = 0) uniform sampler2D t0;\n"
                "layout(set = 0, binding = 1) uniform sampler2D t1;\n"
                "layout(set = 0, binding = 2) uniform sampler2D t2;\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy * SMAA_RT_METRICS.xy, pix;\n"
                "  vec4 off[3];\n"
                "  SMAABlendingWeightCalculationVS(uv, pix, off);\n"
                "  o = SMAABlendingWeightCalculationPS(uv, pix, off, t0, t1, t2, vec4(0.0));\n"
                "}\n",
                "layout(set = 0, binding = 0) uniform sampler2D t0;\n"
                "layout(set = 0, binding = 1) uniform sampler2D t1;\n"
                "layout(location = 0) out vec4 o;\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy * SMAA_RT_METRICS.xy;\n"
                "  vec4 off;\n"
                "  SMAANeighborhoodBlendingVS(uv, off);\n"
                "  o = vec4(SMAANeighborhoodBlendingPS(uv, off, t0, t1).rgb, 1.0);\n"
                "}\n"};
            size_t n = strlen(head) + strlen(smaa_hlsl_src) + strlen(mains[k]) + 1;
            src[k] = malloc(n);
            snprintf(src[k], n, "%s%s%s", head, smaa_hlsl_src, mains[k]);
        }
        return src[k];
    }
    // AMD FidelityFX Super Resolution 1 (MIT), EASU: edge-adaptive upscale. a = (in / out scale xy, offset zw),
    // b.xy = input size. 12 taps around the source pixel, direction / edge length from luma, Lanczos-2-like
    // weights stretched along the edge, clamped to the nearest 4 (no ringing).
    if (!strcmp(name, "easu.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D t;\n"
               "layout(push_constant) uniform P { vec4 a; vec4 b; } pc;\n"
               "layout(location = 0) out vec4 o;\n"
               "vec3 tap(ivec2 p) { return texelFetch(t, clamp(p, ivec2(0), ivec2(pc.b.xy) - 1), 0).rgb; }\n"
               "float lum(vec3 c) { return c.g + 0.5 * (c.r + c.b); }\n"
               "void setf(inout vec2 dir, inout float len, float w, float lA, float lB, float lC, float lD, float lE) {\n"
               "  float dx = lD - lB, dy = lE - lA;\n"
               "  float lx = clamp(abs(dx) / max(max(abs(lD - lC), abs(lC - lB)), 1.0 / 65536.0), 0.0, 1.0);\n"
               "  float ly = clamp(abs(dy) / max(max(abs(lE - lC), abs(lC - lA)), 1.0 / 65536.0), 0.0, 1.0);\n"
               "  dir += vec2(dx, dy) * w;\n"
               "  len += (lx * lx + ly * ly) * w;\n"
               "}\n"
               "void tapf(inout vec3 ac, inout float aw, vec2 off, vec2 dir, vec2 len2, float lob, float clp, vec3 c) {\n"
               "  vec2 v = vec2(dot(off, dir), dot(off, vec2(-dir.y, dir.x))) * len2;\n"
               "  float d2 = min(dot(v, v), clp);\n"
               "  float wb = 0.4 * d2 - 1.0, wa = lob * d2 - 1.0;\n"
               "  wb *= wb; wa *= wa;\n"
               "  float w = (1.5625 * wb - 0.5625) * wa;\n"
               "  ac += c * w; aw += w;\n"
               "}\n"
               "void main() {\n"
               "  vec2 pp = floor(gl_FragCoord.xy) * pc.a.xy + pc.a.zw;\n"
               "  vec2 fpf = floor(pp); pp -= fpf;\n"
               "  ivec2 fp = ivec2(fpf);\n"
               "  //    b c\n"
               "  //  e f g h\n"
               "  //  i j k l\n"
               "  //    n o\n"
               "  vec3 bC = tap(fp + ivec2(0, -1)), cC = tap(fp + ivec2(1, -1));\n"
               "  vec3 eC = tap(fp + ivec2(-1, 0)), fC = tap(fp), gC = tap(fp + ivec2(1, 0)), hC = tap(fp + ivec2(2, 0));\n"
               "  vec3 iC = tap(fp + ivec2(-1, 1)), jC = tap(fp + ivec2(0, 1)), kC = tap(fp + ivec2(1, 1)), lC = tap(fp + ivec2(2, 1));\n"
               "  vec3 nC = tap(fp + ivec2(0, 2)), oC = tap(fp + ivec2(1, 2));\n"
               "  float bL = lum(bC), cL = lum(cC), eL = lum(eC), fL = lum(fC), gL = lum(gC), hL = lum(hC);\n"
               "  float iL = lum(iC), jL = lum(jC), kL = lum(kC), lL = lum(lC), nL = lum(nC), oL = lum(oC);\n"
               "  vec2 dir = vec2(0.0);\n"
               "  float len = 0.0;\n"
               "  setf(dir, len, (1.0 - pp.x) * (1.0 - pp.y), bL, eL, fL, gL, jL);\n"
               "  setf(dir, len, pp.x * (1.0 - pp.y), cL, fL, gL, hL, kL);\n"
               "  setf(dir, len, (1.0 - pp.x) * pp.y, fL, iL, jL, kL, nL);\n"
               "  setf(dir, len, pp.x * pp.y, gL, jL, kL, lL, oL);\n"
               "  float dr = dot(dir, dir);\n"
               "  bool zro = dr < 1.0 / 32768.0;\n"
               "  dir = zro ? vec2(1.0, 0.0) : dir * inversesqrt(dr);\n"
               "  len = len * 0.5; len *= len;\n"
               "  float stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));\n"
               "  vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);\n"
               "  float lob = 0.5 - 0.29 * len, clp = 1.0 / lob;\n"
               "  vec3 mn = min(min(fC, gC), min(jC, kC)), mx = max(max(fC, gC), max(jC, kC));\n"
               "  vec3 ac = vec3(0.0);\n"
               "  float aw = 0.0;\n"
               "  tapf(ac, aw, vec2(0.0, -1.0) - pp, dir, len2, lob, clp, bC);\n"
               "  tapf(ac, aw, vec2(1.0, -1.0) - pp, dir, len2, lob, clp, cC);\n"
               "  tapf(ac, aw, vec2(-1.0, 1.0) - pp, dir, len2, lob, clp, iC);\n"
               "  tapf(ac, aw, vec2(0.0, 1.0) - pp, dir, len2, lob, clp, jC);\n"
               "  tapf(ac, aw, vec2(0.0, 0.0) - pp, dir, len2, lob, clp, fC);\n"
               "  tapf(ac, aw, vec2(-1.0, 0.0) - pp, dir, len2, lob, clp, eC);\n"
               "  tapf(ac, aw, vec2(1.0, 1.0) - pp, dir, len2, lob, clp, kC);\n"
               "  tapf(ac, aw, vec2(2.0, 1.0) - pp, dir, len2, lob, clp, lC);\n"
               "  tapf(ac, aw, vec2(2.0, 0.0) - pp, dir, len2, lob, clp, hC);\n"
               "  tapf(ac, aw, vec2(1.0, 0.0) - pp, dir, len2, lob, clp, gC);\n"
               "  tapf(ac, aw, vec2(1.0, 2.0) - pp, dir, len2, lob, clp, oC);\n"
               "  tapf(ac, aw, vec2(0.0, 2.0) - pp, dir, len2, lob, clp, nC);\n"
               "  o = vec4(min(mx, max(mn, ac / aw)), 1.0);\n"
               "}\n";
    }
    // FSR 1 RCAS: contrast-adaptive sharpening of the EASU output (same size). a.x = sharpness (exp2(-stops)),
    // b.xy = image size. The lobe is limited so the result stays inside the neighbours' range; noise is damped.
    // Box downscale (exec.c post_process): the image is larger than its place in the window (internal resolution
    // above the window's). a = source texels per output pixel (x, y), source size. Every source texel under the
    // output pixel counts, weighted by how much of it is covered (non-integer scales); at most 9 x 9 of them.
    if (!strcmp(name, "boxdown.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D t;\n"
               "layout(push_constant) uniform P { vec4 a; vec4 b; } pc;\n"
               "layout(location = 0) out vec4 o;\n"
               "void main() {\n"
               "  vec2 lo = floor(gl_FragCoord.xy) * pc.a.xy, hi = lo + pc.a.xy;\n"
               "  ivec2 i0 = ivec2(floor(lo)), i1 = min(ivec2(ceil(hi)) - 1, i0 + 8), sz = ivec2(pc.a.zw) - 1;\n"
               "  vec3 s = vec3(0.0);\n"
               "  float n = 0.0;\n"
               "  for (int y = i0.y; y <= i1.y; y++) {\n"
               "    float wy = min(hi.y, float(y + 1)) - max(lo.y, float(y));\n"
               "    for (int x = i0.x; x <= i1.x; x++) {\n"
               "      float w = wy * (min(hi.x, float(x + 1)) - max(lo.x, float(x)));\n"
               "      s += texelFetch(t, clamp(ivec2(x, y), ivec2(0), sz), 0).rgb * w;\n"
               "      n += w;\n"
               "    }\n"
               "  }\n"
               "  o = vec4(s / max(n, 1e-6), 1.0);\n"
               "}\n";
    }
    if (!strcmp(name, "rcas.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(set = 0, binding = 0) uniform sampler2D t;\n"
               "layout(push_constant) uniform P { vec4 a; vec4 b; } pc;\n"
               "layout(location = 0) out vec4 o;\n"
               "vec3 tap(ivec2 p) { return texelFetch(t, clamp(p, ivec2(0), ivec2(pc.b.xy) - 1), 0).rgb; }\n"
               "float lum(vec3 c) { return c.g + 0.5 * (c.r + c.b); }\n"
               "void main() {\n"
               "  ivec2 ip = ivec2(gl_FragCoord.xy);\n"
               "  //    b\n"
               "  //  d e f\n"
               "  //    h\n"
               "  vec3 b = tap(ip + ivec2(0, -1)), d = tap(ip + ivec2(-1, 0)), e = tap(ip), f = tap(ip + ivec2(1, 0)), h = tap(ip + ivec2(0, 1));\n"
               "  float bL = lum(b), dL = lum(d), eL = lum(e), fL = lum(f), hL = lum(h);\n"
               "  float nz = 0.25 * (bL + dL + fL + hL) - eL;\n"
               "  float rng = max(max(max(bL, dL), max(eL, fL)), hL) - min(min(min(bL, dL), min(eL, fL)), hL);\n"
               "  nz = 1.0 - 0.5 * clamp(abs(nz) / max(rng, 1.0 / 65536.0), 0.0, 1.0);\n"
               "  vec3 mn4 = min(min(b, d), min(f, h)), mx4 = max(max(b, d), max(f, h));\n"
               "  vec3 hitMin = min(mn4, e) / max(4.0 * mx4, vec3(1.0 / 65536.0));\n"
               "  vec3 hitMax = (1.0 - max(mx4, e)) / min(4.0 * mn4 - 4.0, vec3(-1.0 / 65536.0));\n"
               "  vec3 lobeRGB = max(-hitMin, hitMax);\n"
               "  float lobe = max(-(0.25 - 1.0 / 16.0), min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * pc.a.x * nz;\n"
               "  o = vec4((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 1.0);\n"
               "}\n";
    }
    // GTAO (exec.c gtao_*): ambient occlusion from the game's scene depth, after XeGTAO (Intel, MIT licence). The
    // push constants (all three passes): m0..m3 the game's own reconstruction - world position (homogeneous) =
    // ndc.x * m0 + ndc.y * m1 + depth * m2 + m3 -, cam the camera's world position, prm (radius in metres, intensity,
    // ndc y sign, frame), sz (AO image size, depth image size), prj (tan of the half field of view x / y).
    static const char gtao_common[] =
        "#version 450\n"
        "layout(push_constant) uniform P { vec4 m0, m1, m2, m3, cam, prm, sz, prj; } pc;\n"
        "layout(set = 0, binding = 0) uniform sampler2D t0;\n"
        "layout(set = 0, binding = 1) uniform sampler2D t1;\n"
        "layout(location = 0) out vec4 o;\n"
        "const float PI = 3.14159265, HALF_PI = 1.57079633;\n"
        // depth at a uv of the full-resolution depth image (nearest texel: depth isn't filtered)
        "float depth_at(sampler2D d, vec2 uv) {\n"
        "  ivec2 s = ivec2(pc.sz.zw);\n"
        "  return texelFetch(d, clamp(ivec2(uv * pc.sz.zw), ivec2(0), s - 1), 0).r;\n"
        "}\n"
        "vec4 wpos4(vec2 uv, float d) {\n"
        "  vec2 n = vec2(uv.x * 2.0 - 1.0, (uv.y * 2.0 - 1.0) * pc.prm.z);\n"
        "  return n.x * pc.m0 + n.y * pc.m1 + d * pc.m2 + pc.m3;\n"
        "}\n"
        "vec3 wpos(vec2 uv, float d) { vec4 p = wpos4(uv, d); return p.xyz / p.w; }\n";
    // gtao_gn.frag: the same with the G-buffer's normals (t1: Scarlet / Violet's, exec.c gtao_before_lighting) for
    // the ones the depth gives - the depth's are flat per triangle, and on a close character's arm or sleeve their facets
    // came out as dark lines along it (2026-12-05); the game lights with smooth normals
    // gtao_nt.frag: with world normals as floats in t1 (exec.c pvao_apply: the clothing screen's character, the depth's
    // normals smoothed - pv_dnorm.frag / pv_nblur.frag)
    bool rq = !strcmp(name, "gtao_rq.frag");
    bool gn = rq || !strcmp(name, "gtao_gn.frag"), nt = !strcmp(name, "gtao_nt.frag");
    if (gn || nt || !strcmp(name, "gtao.frag")) {  // t0 = the scene depth; out .r = visibility (1 = open)
        *stage = STAGE_FRAGMENT;
        static char *srcs[4];
        int k = rq ? 3 : gn ? 1 : nt ? 2 : 0;
        char *src = srcs[k];
        if (!src) {
            static const char body[] =
                "vec3 pos_at(vec2 uv) { return wpos(uv, depth_at(t0, uv)); }\n"
                "float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }\n"
                "float facos(float x) { float r = -0.156583 * abs(x) + HALF_PI; r *= sqrt(1.0 - abs(x)); return x >= 0.0 ? r : PI - r; }\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.xy;\n"
                "  float d = depth_at(t0, uv);\n"
                "  vec4 P4 = wpos4(uv, d);\n"
                "  if (abs(P4.w) < 1e-7) { o = vec4(1.0); return; }\n"
                "  vec3 P = P4.xyz / P4.w;\n"
                "  float dist = length(pc.cam.xyz - P);\n"
                "  if (!(dist > 0.05 && dist < 400.0)) { o = vec4(1.0); return; }\n"  // (sky, far: open)
                "  vec3 V = (pc.cam.xyz - P) / dist;\n"
                // the normal from the depth: on each axis the neighbour closer in depth (no smearing across edges)
                "  vec2 px = 1.0 / pc.sz.zw;\n"
                "  vec3 Pl = pos_at(uv - vec2(px.x * 2.0, 0.0)), Pr = pos_at(uv + vec2(px.x * 2.0, 0.0));\n"
                "  vec3 Pu = pos_at(uv - vec2(0.0, px.y * 2.0)), Pd = pos_at(uv + vec2(0.0, px.y * 2.0));\n"
                "  vec3 dx = length(Pr - P) < length(P - Pl) ? Pr - P : P - Pl;\n"
                "  vec3 dy = length(Pd - P) < length(P - Pu) ? Pd - P : P - Pu;\n"
                "  vec3 N = normalize(cross(dy, dx));\n"
                // (Scarlet / Violet's G-buffer normal - its lighting pass's texture 1, RGBA8: 12 bits per octahedral
                // coordinate, x = R and G's high nibble, y = G's low nibble and B -, in the world's axes)
                "#ifdef GN\n"
                "  {\n"
                "    uvec3 b = uvec3(round(texelFetch(t1, clamp(ivec2(uv * pc.sz.zw), ivec2(0), ivec2(pc.sz.zw) - 1), 0).xyz * 255.0));\n"
                "    vec2 e = vec2(float(b.x * 16u + (b.y >> 4)), float((b.y & 15u) * 256u + b.z)) * (2.0 / 4095.0) - 1.0;\n"
                "    vec3 g = vec3(e, 1.0 - abs(e.x) - abs(e.y));\n"
                "    if (g.z < 0.0) g.xy = (1.0 - abs(e.yx)) * vec2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);\n"
                // (at an outline the smooth normal points a little away from the camera: its part along the view ray
                // mirrored, the rest kept - flipped whole it pointed into the arm, a black rim along it. Only there: a
                // surface the camera sees faces it - a far floor at a grazing angle too - and keeps its normal; bent
                // toward the camera whenever N.V < 0.2, the floor tilted ~5-10 degrees from 15 m on, #111)
                "    if (dot(g, g) > 1e-6) { N = normalize(g); float nv = dot(N, V); if (nv < 0.0) N = normalize(N - 2.0 * nv * V); }\n"
                "  }\n"
                "#endif\n"
                "#ifdef NT\n"
                "  {\n"
                "    vec3 g = texelFetch(t1, clamp(ivec2(uv * pc.sz.zw), ivec2(0), ivec2(pc.sz.zw) - 1), 0).xyz;\n"
                "    if (dot(g, g) > 1e-6) { N = normalize(g); N = normalize(N + V * max(0.0, 0.2 - dot(N, V))); }\n"
                "  }\n"
                "#endif\n"
                "  if (dot(N, V) < 0.0) N = -N;\n"
                "  if (pc.prj.z == 2.0) { o = vec4(N * 0.5 + 0.5, 1.0); return; }\n"  // (debug: the normals)
                "  if (pc.prj.z == 3.0) { o = vec4(vec3(fract(dist / 5.0)), 1.0); return; }\n"  // (debug: 5 m bands)
                "  float radius = pc.prm.x;\n"
                "  vec2 rUV = 0.5 * radius / (dist * pc.prj.xy);\n"  // (the radius in uv at that distance)
                // (at most 160 of the picture's pixels - 80 of the AO's texels when it was half size: a close-up - a cutscene's PokÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â©mon a metre or two away - put the 1.5 m
                // radius across half the picture, its few steps far apart, and the noise left a grid over smooth bodies and
                // stripes on the ground the blur couldn't hide)
                "  rUV *= min(1.0, 160.0 / (rUV.x * pc.sz.z));\n"
                "  if (rUV.x * pc.sz.x < 1.0) { o = vec4(1.0); return; }\n"
                "  float falloffRange = 0.615 * radius, falloffFrom = radius * (1.0 - 0.615);\n"
                "  float falloffMul = -1.0 / falloffRange, falloffAdd = falloffFrom / falloffRange + 1.0;\n"
                "  float n0 = ign(gl_FragCoord.xy + pc.prm.w * 5.588238), n1 = ign(gl_FragCoord.yx * 1.37 + 17.0 + pc.prm.w * 3.1);\n"
                "  int SLICES = int(pc.prj.w), STEPS = SLICES * 2;\n"  // (quality: 2 / 3 / 4 slices)
                "  float vis = 0.0;\n"
                "  for (int s = 0; s < SLICES; s++) {\n"
                "    float phi = (float(s) + n0) * PI / float(SLICES);\n"
                "    vec2 dir = vec2(cos(phi), sin(phi));\n"
                // the slice's plane holds the view ray and the screen direction: its 3D direction from a point at the
                // same depth along that screen direction
                "    vec3 D3 = wpos(uv + dir * rUV * 0.25, d) - P;\n"
                "    vec3 orthoDir = D3 - V * dot(D3, V);\n"
                "    if (dot(orthoDir, orthoDir) < 1e-12) continue;\n"
                "    orthoDir = normalize(orthoDir);\n"
                "    vec3 axis = normalize(cross(orthoDir, V));\n"
                "    vec3 projN = N - axis * dot(N, axis);\n"
                "    float projNLen = length(projN);\n"
                "    float signN = sign(dot(orthoDir, projN));\n"
                "    float cosN = clamp(dot(projN, V) / max(projNLen, 1e-6), 0.0, 1.0);\n"
                "    float n = signN * facos(cosN);\n"
                "    float low0 = cos(n + HALF_PI), low1 = cos(n - HALF_PI);\n"
                "    float hc0 = low0, hc1 = low1;\n"
                "    for (int j = 0; j < STEPS; j++) {\n"
                "      float t = (float(j) + fract(n1 + float(j) * 0.618034)) / float(STEPS);\n"
                "      t = t * t;\n"
                "      vec2 off = dir * (rUV * t + 1.0 / pc.sz.xy);\n"
                "      vec3 d0 = pos_at(uv + off) - P, d1 = pos_at(uv - off) - P;\n"
                // (XeGTAO's thin occluder compensation: a sample far in front of the point - a grass blade, a railing -
                // counts as farther away along the view axis, so it occludes less: thin things aren't solid walls)
                "      float l0 = length(d0 + V * dot(d0, V) * 2.0), l1 = length(d1 + V * dot(d1, V) * 2.0);\n"
                "      float sh0 = dot(normalize(d0 + 1e-9), V), sh1 = dot(normalize(d1 + 1e-9), V);\n"  // (the true direction)
                "      float w0 = clamp(l0 * falloffMul + falloffAdd, 0.0, 1.0), w1 = clamp(l1 * falloffMul + falloffAdd, 0.0, 1.0);\n"
                "      hc0 = max(hc0, mix(low0, sh0 - 0.1, w0));\n"
                "      hc1 = max(hc1, mix(low1, sh1 - 0.1, w1));\n"
                "    }\n"
                "    float h0 = -facos(hc1), h1 = facos(hc0);\n"
                "    h0 = n + clamp(h0 - n, -HALF_PI, HALF_PI);\n"
                "    h1 = n + clamp(h1 - n, -HALF_PI, HALF_PI);\n"
                "    float sinN = sin(n);\n"
                "    float a0 = (cosN + 2.0 * h0 * sinN - cos(2.0 * h0 - n)) * 0.25;\n"
                "    float a1 = (cosN + 2.0 * h1 * sinN - cos(2.0 * h1 - n)) * 0.25;\n"
                "    vis += projNLen * (a0 + a1);\n"
                "  }\n"
                "  vis = clamp(vis / float(SLICES), 0.0, 1.0);\n"
                "  vis = pow(vis, 1.6);\n"  // (XeGTAO's final power, softened: the game's lighting is soft already)
                "#ifdef RAY_AO\n"
                "  float blocked = 0.0;\n"
                "  if (dist < 36.0 && dot(N,N) > .5) {\n"
                "    uvec2 addr = floatBitsToUint(vec2(pc.cam.w,pc.prm.y));\n"
                "    vec3 T = normalize(cross(N, abs(N.y)<.9 ? vec3(0,1,0) : vec3(1,0,0)));\n"
                "    vec3 B = cross(N,T);\n"
                "    float phase = ign(gl_FragCoord.xy)*2.0*PI;\n"
                "    vec3 origin = P + N*(.024 + dist*.0008);\n"
                "    for(int j=0;j<4;j++) {\n"
                "      float a=phase+float(j)*2.39996323;\n"
                "      float r=(float(j)+.5)*.25;\n"
                "      vec3 dir=N*sqrt(1.0-r)+(T*cos(a)+B*sin(a))*sqrt(r);\n"
                "      rayQueryEXT q;\n"
                "      rayQueryInitializeEXT(q,accelerationStructureEXT(addr),gl_RayFlagsOpaqueEXT,255,origin,.018,dir,2.4);\n"
                "      while(rayQueryProceedEXT(q)){}\n"
                "      if(rayQueryGetIntersectionTypeEXT(q,true)==gl_RayQueryCommittedIntersectionTriangleEXT)\n"
                "        blocked += .25*(1.0-smoothstep(.04,2.4,rayQueryGetIntersectionTEXT(q,true)));\n"
                "    }\n"
                "    blocked *= 1.0-smoothstep(23.0,36.0,dist);\n"
                "  }\n"
                "  vis = pc.prj.z == 4.0 ? 1.0-blocked : min(vis,1.0-.85*blocked);\n"
                "#endif\n"
                "  o = vec4(vis, 0.0, 0.0, 1.0);\n"
                "}\n";
            const char *def = gn ? "#define GN\n" : nt ? "#define NT\n" : "";
            const char *prefix = rq ? "#version 460\n#extension GL_EXT_ray_query : require\n#define RAY_AO\n" : "";
            const char *common = rq ? strchr(gtao_common, '\n') + 1 : gtao_common;
            size_t n = strlen(prefix) + strlen(common) + strlen(def) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s%s%s", prefix, common, def, body);
            srcs[k] = src;
        }
        return src;
    }
    // The clothing screen's character (exec.c pvao_apply) has no G-buffer: its normals come from the depth, flat per
    // triangle - its arms and legs got vertical bands along their facets (2026-12-07). pv_dnorm.frag: the depth's
    // normal per pixel (toward the camera; .w its distance, 0 where nothing was drawn); pv_nblur.frag: those averaged
    // along a row (prm.w -r) or a column (+r), r pixels each side, only with neighbours at about the same distance and facing about
    // the same way - the facets of one limb blend, the limb doesn't take the body's behind it
    if (!strcmp(name, "pv_dnorm.frag") || !strcmp(name, "pv_nblur.frag")) {
        *stage = STAGE_FRAGMENT;
        static char *srcs[2];
        int k = !strcmp(name, "pv_nblur.frag");
        if (!srcs[k]) {
            static const char dn[] =
                "vec3 pos_at(vec2 uv) { return wpos(uv, depth_at(t0, uv)); }\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.xy;\n"
                "  vec4 P4 = wpos4(uv, depth_at(t0, uv));\n"
                "  if (abs(P4.w) < 1e-7) { o = vec4(0.0); return; }\n"
                "  vec3 P = P4.xyz / P4.w;\n"
                "  float dist = length(pc.cam.xyz - P);\n"
                "  if (!(dist > 0.05 && dist < 400.0)) { o = vec4(0.0); return; }\n"
                "  vec3 V = (pc.cam.xyz - P) / dist;\n"
                "  vec2 px = 1.0 / pc.sz.zw;\n"
                "  vec3 Pl = pos_at(uv - vec2(px.x, 0.0)), Pr = pos_at(uv + vec2(px.x, 0.0));\n"
                "  vec3 Pu = pos_at(uv - vec2(0.0, px.y)), Pd = pos_at(uv + vec2(0.0, px.y));\n"
                "  vec3 dx = length(Pr - P) < length(P - Pl) ? Pr - P : P - Pl;\n"
                "  vec3 dy = length(Pd - P) < length(P - Pu) ? Pd - P : P - Pu;\n"
                "  vec3 N = normalize(cross(dy, dx));\n"
                "  if (dot(N, V) < 0.0) N = -N;\n"
                "  o = vec4(N, dist);\n"
                "}\n";
            static const char nb[] =
                "void main() {\n"
                "  ivec2 p = ivec2(gl_FragCoord.xy), s = ivec2(pc.sz.xy) - 1;\n"
                "  vec4 c = texelFetch(t0, p, 0);\n"
                "  if (c.w <= 0.0) { o = c; return; }\n"
                "  ivec2 dir = pc.prm.w > 0.0 ? ivec2(0, 1) : ivec2(1, 0);\n"  // (prm.w: +r a column, -r a row; r pixels each side)
                "  int R = int(abs(pc.prm.w));\n"
                "  float k = 1.0 / (0.72 * float(R * R) + 1.0);\n"  // (a Gaussian of sigma 0.6 r)
                "  vec3 sum = vec3(0.0);\n"
                "  float ws = 0.0;\n"
                "  for (int i = -R; i <= R; i++) {\n"
                "    vec4 q = texelFetch(t0, clamp(p + dir * i, ivec2(0), s), 0);\n"
                "    if (q.w <= 0.0) continue;\n"
                "    float w = exp(-abs(q.w - c.w) / (0.01 * c.w + 0.005)) * exp(-float(i * i) * k) * max(dot(q.xyz, c.xyz), 0.0);\n"
                "    sum += q.xyz * w;\n"
                "    ws += w;\n"
                "  }\n"
                "  o = vec4(ws > 1e-6 ? normalize(sum) : c.xyz, c.w);\n"
                "}\n";
            const char *body = k ? nb : dn;
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            srcs[k] = malloc(n);
            snprintf(srcs[k], n, "%s%s", gtao_common, body);
        }
        return srcs[k];
    }
    // pv_aoblur.frag: the clothing screen's character's AO (exec.c pvao_apply) averaged along a row (prm.w -r) or a
    // column (+r), r pixels each side, with neighbours at about the same distance and facing about the same way (t1:
    // pv_nblur's smoothed normals, .w the distance). The GTAO's noise is one pattern fixed to the screen; on hair's
    // fine grooves the 5x5 average left it as dotted dark streaks, which crawled over the hair as the character turned
    // (2026-12-09)
    // pv_dclose.frag: the clothing screen's character's depth with its narrow grooves filled (exec.c pvao_apply). Hair
    // is strands with V-shaped gaps 1-3 pixels wide between them; rasterized at a slant those gaps are stair steps, and
    // the depth's normals and the GTAO along them came out as dashes of dark - moving with the steps as the character
    // turned, a crawling trail over the hair (2026-12-09). A closing in distance from the camera: prm.w +r, each pixel
    // takes the nearest depth within r pixels; then -r, the farthest of those (nothing drawn: farthest of all) - a gap
    // narrower than 2r + 1 stays filled, the silhouette and wider hollows (the neck under the hair) come back as they were
    if (!strcmp(name, "pv_dclose.frag")) {  // t0 = a depth (.r); out .r = the depth chosen
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "float dist_of(float d, ivec2 q) {\n"
                "  vec4 p = wpos4((vec2(q) + 0.5) / pc.sz.zw, d);\n"
                "  if (abs(p.w) < 1e-7) return 1e9;\n"
                "  float l = length(p.xyz / p.w - pc.cam.xyz);\n"
                "  return l > 0.05 && l < 400.0 ? l : 1e9;\n"
                "}\n"
                "void main() {\n"
                "  ivec2 p = ivec2(gl_FragCoord.xy), s = ivec2(pc.sz.zw) - 1;\n"
                "  int R = int(abs(pc.prm.w));\n"
                "  bool nearest = pc.prm.w > 0.0;\n"
                "  float bd = texelFetch(t0, p, 0).r, bl = dist_of(bd, p);\n"
                "  for (int y = -R; y <= R; y++) for (int x = -R; x <= R; x++) {\n"
                "    ivec2 q = clamp(p + ivec2(x, y), ivec2(0), s);\n"
                "    float d = texelFetch(t0, q, 0).r, l = dist_of(d, q);\n"
                "    if (nearest ? l < bl : l > bl) bd = d, bl = l;\n"
                "  }\n"
                "  o = vec4(bd, 0.0, 0.0, 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    if (!strcmp(name, "pv_aoblur.frag")) {  // t0 = AO (.r), t1 = normals + distance; out .r = AO
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "void main() {\n"
                "  ivec2 p = ivec2(gl_FragCoord.xy), s = ivec2(pc.sz.xy) - 1;\n"
                "  float a = texelFetch(t0, p, 0).r;\n"
                "  vec4 c = texelFetch(t1, p, 0);\n"
                "  if (c.w <= 0.0) { o = vec4(a, 0.0, 0.0, 1.0); return; }\n"
                "  ivec2 dir = pc.prm.w > 0.0 ? ivec2(0, 1) : ivec2(1, 0);\n"
                "  int R = int(abs(pc.prm.w));\n"
                "  float k = 1.0 / (0.72 * float(R * R) + 1.0);\n"  // (a Gaussian of sigma 0.6 r)
                "  float sum = 0.0, ws = 0.0;\n"
                "  for (int i = -R; i <= R; i++) {\n"
                "    ivec2 q = clamp(p + dir * i, ivec2(0), s);\n"
                "    vec4 n = texelFetch(t1, q, 0);\n"
                "    if (n.w <= 0.0) continue;\n"
                "    float nd = max(dot(n.xyz, c.xyz), 0.0);\n"
                "    float w = exp(-abs(n.w - c.w) / (0.02 * c.w + 0.005)) * exp(-float(i * i) * k) * nd * nd;\n"
                "    sum += texelFetch(t0, q, 0).r * w;\n"
                "    ws += w;\n"
                "  }\n"
                "  o = vec4(ws > 1e-6 ? sum / ws : a, 0.0, 0.0, 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    if (!strcmp(name, "gtao_blur.frag")) {  // t0 = raw AO, t1 = the scene depth: a 5x5 depth-aware average
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.xy;\n"
                "  vec4 c4 = wpos4(uv, depth_at(t1, uv));\n"
                "  if (abs(c4.w) < 1e-7) { o = vec4(1.0); return; }\n"
                "  float cd = length(c4.xyz / c4.w - pc.cam.xyz);\n"
                "  float sum = 0.0, wsum = 0.0;\n"
                "  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {\n"
                "    vec2 u = uv + vec2(x, y) / pc.sz.xy;\n"
                "    vec4 p4 = wpos4(u, depth_at(t1, u));\n"
                "    float sd = abs(p4.w) < 1e-7 ? 1e9 : length(p4.xyz / p4.w - pc.cam.xyz);\n"
                "    float w = exp(-abs(sd - cd) / (0.03 * cd + 0.01)) * (1.0 / (1.0 + float(x * x + y * y) * 0.25));\n"
                "    sum += texelFetch(t0, clamp(ivec2(gl_FragCoord.xy) + ivec2(x, y), ivec2(0), ivec2(pc.sz.xy) - 1), 0).r * w;\n"
                "    wsum += w;\n"
                "  }\n"
                "  o = vec4(sum / max(wsum, 1e-6), 0.0, 0.0, 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    if (!strcmp(name, "gtao_apply.frag")) {  // t0 = the filtered AO (full size, or half: bilinear): drawn with a multiply blend
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.zw;\n"  // (sz.zw: the lit image's size here)
                // depth-aware upsampling: of the 4 half-size AO texels around, those at this pixel's distance count
                // (a background texel's AO doesn't spill onto a character's arm in front of it)
                "  vec4 c4 = wpos4(uv, depth_at(t1, uv));\n"
                "  float cd = abs(c4.w) < 1e-7 ? 1e9 : length(c4.xyz / c4.w - pc.cam.xyz);\n"
                "  vec2 hp = uv * pc.sz.xy - 0.5, b = floor(hp), fr = hp - b;\n"
                "  float v = 0.0, ws = 0.0;\n"
                "  for (int k = 0; k < 4; k++) {\n"
                "    vec2 o2 = vec2(k & 1, k >> 1), tc = b + o2;\n"
                "    vec2 tuv = (tc + 0.5) / pc.sz.xy;\n"
                "    vec4 t4 = wpos4(tuv, depth_at(t1, tuv));\n"
                "    float td = abs(t4.w) < 1e-7 ? 1e9 : length(t4.xyz / t4.w - pc.cam.xyz);\n"
                "    float bw = (o2.x > 0.5 ? fr.x : 1.0 - fr.x) * (o2.y > 0.5 ? fr.y : 1.0 - fr.y) + 1e-3;\n"
                "    float w = bw * exp(-abs(td - cd) / (0.02 * cd + 0.02));\n"
                "    v += w * texelFetch(t0, clamp(ivec2(tc), ivec2(0), ivec2(pc.sz.xy) - 1), 0).r; ws += w;\n"
                "  }\n"
                "  v = ws > 1e-5 ? v / ws : texture(t0, uv).r;\n"
                "  if (pc.prj.z >= 2.0) { o = vec4(texture(t0, uv).rgb, 1.0); return; }\n"
                "  o = pc.prj.z != 0.0 ? vec4(vec3(v), 1.0) : vec4(vec3(max(mix(1.0, v, pc.prm.y), 0.0)), 1.0);\n"  // (strength above 1: a stronger darkening, never below black)
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    // ---- screen-space indirect light (exec.c ssgi_apply), with GTAO's camera and push constants (gtao_common):
    // prm.x the reach in metres, prm.y the strength, prj.z debug (1: the bounce light alone), prj.w the slices.
    // ssgi.frag (half size; t0 = the scene depth, t1 = the lit image): per slice and side, marching away from the pixel,
    // each surface seen above the horizon so far lights it with its own lit colour over the angle it newly covers
    // (cos-weighted: the band between the old and the new horizon, cos a_old - cos a_new) - one bounce of the game's
    // light from what is on screen. Sky (no depth) and things past the reach give nothing: the game's own ambient
    // light covers them. Out .rgb: the cos-weighted mean incoming light (x the albedo: the light it reflects).
    if (!strcmp(name, "ssgi.frag")) {
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "vec3 pos_at(vec2 uv) { return wpos(uv, depth_at(t0, uv)); }\n"
                "float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.xy;\n"
                "  float d = depth_at(t0, uv);\n"
                "  vec4 P4 = wpos4(uv, d);\n"
                "  if (abs(P4.w) < 1e-7) { o = vec4(0.0); return; }\n"
                "  vec3 P = P4.xyz / P4.w;\n"
                "  float dist = length(pc.cam.xyz - P);\n"
                "  if (!(dist > 0.05 && dist < 300.0)) { o = vec4(0.0); return; }\n"
                "  vec3 V = (pc.cam.xyz - P) / dist;\n"
                "  vec2 px = 1.0 / pc.sz.zw;\n"
                "  vec3 Pl = pos_at(uv - vec2(px.x * 2.0, 0.0)), Pr = pos_at(uv + vec2(px.x * 2.0, 0.0));\n"
                "  vec3 Pu = pos_at(uv - vec2(0.0, px.y * 2.0)), Pd = pos_at(uv + vec2(0.0, px.y * 2.0));\n"
                "  vec3 dx = length(Pr - P) < length(P - Pl) ? Pr - P : P - Pl;\n"
                "  vec3 dy = length(Pd - P) < length(P - Pu) ? Pd - P : P - Pu;\n"
                "  vec3 N = normalize(cross(dy, dx));\n"
                "  if (dot(N, V) < 0.0) N = -N;\n"
                "  float radius = pc.prm.x;\n"
                "  vec2 rUV = 0.5 * radius / (dist * pc.prj.xy);\n"
                "  if (rUV.x * pc.sz.x < 2.0) { o = vec4(0.0); return; }\n"
                "  rUV = min(rUV, vec2(0.25));\n"  // (close up: at most a quarter of the screen)
                "  float n0 = ign(gl_FragCoord.xy), n1 = ign(gl_FragCoord.yx * 1.37 + 17.0);\n"
                "  int SLICES = int(pc.prj.w), STEPS = SLICES * 3;\n"
                "  vec3 sum = vec3(0.0);\n"
                "  for (int s = 0; s < SLICES; s++) {\n"
                "    float phi = (float(s) + n0) * PI / float(SLICES);\n"
                "    vec2 dir = vec2(cos(phi), sin(phi));\n"
                "    for (int side = -1; side <= 1; side += 2) {\n"
                "      float hs = 0.0;\n"  // (the horizon so far: the sine of its elevation above the surface)
                "      for (int j = 0; j < STEPS; j++) {\n"
                "        float t = (float(j) + fract(n1 + float(j) * 0.618034)) / float(STEPS);\n"
                "        t = t * t;\n"
                "        vec2 su = uv + float(side) * dir * (rUV * t + 2.0 / pc.sz.xy);\n"
                "        if (any(lessThan(su, vec2(0.0))) || any(greaterThan(su, vec2(1.0)))) break;\n"
                "        float sd = depth_at(t0, su);\n"
                "        vec4 Q4 = wpos4(su, sd);\n"
                "        if (abs(Q4.w) < 1e-7) continue;\n"
                "        vec3 dq = Q4.xyz / Q4.w - P;\n"
                "        float l = length(dq);\n"
                "        if (l < 1e-3 || l > radius) continue;\n"
                "        float e = dot(dq / l, N);\n"
                "        if (e <= hs) continue;\n"
                "        float band = sqrt(max(1.0 - hs * hs, 0.0)) - sqrt(max(1.0 - e * e, 0.0));\n"
                "        float fall = 1.0 - l / radius;\n"
                "        sum += textureLod(t1, su, 0.0).rgb * band * fall;\n"
                "        hs = e;\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  o = vec4(sum / float(2 * SLICES), 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    if (!strcmp(name, "ssgi_blur.frag")) {  // t0 = the raw bounce light, t1 = the scene depth: a 5x5 depth-aware average
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.xy;\n"
                "  vec4 c4 = wpos4(uv, depth_at(t1, uv));\n"
                "  if (abs(c4.w) < 1e-7) { o = vec4(0.0); return; }\n"
                "  float cd = length(c4.xyz / c4.w - pc.cam.xyz);\n"
                "  vec3 sum = vec3(0.0);\n"
                "  float wsum = 0.0;\n"
                "  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {\n"
                "    vec2 u = uv + vec2(x, y) / pc.sz.xy;\n"
                "    vec4 p4 = wpos4(u, depth_at(t1, u));\n"
                "    float sd = abs(p4.w) < 1e-7 ? 1e9 : length(p4.xyz / p4.w - pc.cam.xyz);\n"
                "    float w = exp(-abs(sd - cd) / (0.03 * cd + 0.01)) * (1.0 / (1.0 + float(x * x + y * y) * 0.25));\n"
                "    sum += texelFetch(t0, clamp(ivec2(gl_FragCoord.xy) + ivec2(x, y), ivec2(0), ivec2(pc.sz.xy) - 1), 0).rgb * w;\n"
                "    wsum += w;\n"
                "  }\n"
                "  o = vec4(sum / max(wsum, 1e-6), 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    // t0 = the filtered bounce light (half size), t1 = the scene depth, t2 = the G-buffer's albedo: drawn with an
    // additive blend onto the lit image (debug: the bounce light alone, replacing it)
    if (!strcmp(name, "ssgi_apply.frag")) {
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "layout(set = 0, binding = 2) uniform sampler2D t2;\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.zw;\n"
                "  vec4 c4 = wpos4(uv, depth_at(t1, uv));\n"
                "  float cd = abs(c4.w) < 1e-7 ? 1e9 : length(c4.xyz / c4.w - pc.cam.xyz);\n"
                "  vec2 hp = uv * pc.sz.xy - 0.5, b = floor(hp), fr = hp - b;\n"
                "  vec3 v = vec3(0.0);\n"
                "  float ws = 0.0;\n"
                "  for (int k = 0; k < 4; k++) {\n"
                "    vec2 o2 = vec2(k & 1, k >> 1), tc = b + o2;\n"
                "    vec2 tuv = (tc + 0.5) / pc.sz.xy;\n"
                "    vec4 t4 = wpos4(tuv, depth_at(t1, tuv));\n"
                "    float td = abs(t4.w) < 1e-7 ? 1e9 : length(t4.xyz / t4.w - pc.cam.xyz);\n"
                "    float bw = (o2.x > 0.5 ? fr.x : 1.0 - fr.x) * (o2.y > 0.5 ? fr.y : 1.0 - fr.y) + 1e-3;\n"
                "    float w = bw * exp(-abs(td - cd) / (0.02 * cd + 0.02));\n"
                "    v += w * texelFetch(t0, clamp(ivec2(tc), ivec2(0), ivec2(pc.sz.xy) - 1), 0).rgb; ws += w;\n"
                "  }\n"
                "  v = ws > 1e-5 ? v / ws : texture(t0, uv).rgb;\n"
                "  if (pc.prj.z != 0.0) { o = vec4(v, 1.0); return; }\n"
                "  o = vec4(texture(t2, uv).rgb * v * pc.prm.y, 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    // ---- water reflections (exec.c water_apply), with GTAO's camera (gtao_common; sz.xy = sz.zw = the image's size):
    // t0 = the depth now (the water's surface in it), t1 = the depth before the water, t2 = the lit image before it,
    // t3 = the lighting's reflection cube (where the ray leaves the picture).
    // Where the water drew (its depth in front of the one before), the mirror ray from its surface is marched in the
    // world and projected into the picture (the camera's view-projection: the inverse of the depth -> world matrix)
    // until it passes behind the scene without the water: that colour is what the water reflects, blended over it with
    // Schlick's Fresnel (a little straight down, most at grazing angles) times prm.x, the strength. Rays that leave the
    // picture fade out at its edges; past the scene, the sky where it is on screen. prj.z 1: the reflection alone.
    // water_ssr2.frag (exec.c blend kind 6, dual-source: colour = o + dst x o1) also does what prm.y's bits ask: 1 the
    // depth (the light through the water fades per channel with the path to the floor - the depth before the water -,
    // red first, times prj.x; the water's own colour, lit by the cube's sky, fills in), 2 caustics on that floor (two
    // warped wave layers, brightest where they cancel, times prj.y and the floor's own light), 4 the vivid look.
    if (!strcmp(name, "water_ssr.frag") || !strcmp(name, "water_ssr2.frag")) {
        *stage = STAGE_FRAGMENT;
        bool dual = name[9] == '2';
        static char *srcs[2];
        char **src = &srcs[dual];
        if (!*src) {
            static const char body[] =
                "layout(set = 0, binding = 2) uniform sampler2D t2;\n"
                "layout(set = 0, binding = 3) uniform samplerCube t3;\n"
                "layout(set = 0, binding = 4) uniform sampler2D t4;\n"
                "layout(set = 0, binding = 5) uniform sampler2D t5;\n"
                "layout(set = 0, binding = 6) uniform sampler2D t6;\n"  // (the drawn sky, holes filled: water_skyfill.frag)
                // (the mirror's depth and SSPR's distance, nearest: filtered, a silhouette mixes a real value with the cleared 0)
                "vec4 fetch_at(sampler2D t, vec2 uv) {\n"
                "  ivec2 s = textureSize(t, 0);\n"
                "  return texelFetch(t, clamp(ivec2(uv * vec2(s)), ivec2(0), s - 1), 0);\n"
                "}\n"
                "vec2 to_uv(mat4 vp, vec3 w, out float dz) {\n"
                "  vec4 c = vp * vec4(w, 1.0);\n"
                "  dz = c.z / c.w;\n"
                "  return vec2(c.x / c.w * 0.5 + 0.5, c.y / c.w * pc.prm.z * 0.5 + 0.5);\n"
                "}\n"
                // the ripples' slope (d height / dx, dz): two layers of three waves each, drifting in opposite
                // directions at different speeds and sizes, so the pattern doesn't visibly repeat
                "vec2 ripple_slope(vec2 p, float t) {\n"
                "  vec2 s = vec2(0.0);\n"
                "  const vec2 d[6] = vec2[](vec2(0.96, 0.28), vec2(0.73, 0.68), vec2(0.99, -0.13),\n"
                "                           vec2(-0.35, -0.94), vec2(-0.80, -0.60), vec2(0.10, -0.99));\n"
                "  const float f[6] = float[](5.3, 7.9, 11.4, 6.7, 9.6, 13.8), v[6] = float[](2.1, 2.6, 3.3, -1.7, -2.2, -2.9);\n"
                "  for (int i = 0; i < 6; i++) s += d[i] * cos(dot(p, d[i]) * f[i] + t * v[i]) * pow(f[i], -0.2);\n"
                "  return s;\n"
                "}\n"
                // caustics: cells around drifting points (warped), bright along their borders - where the distances to
                // the nearest two points meet - like the web of light under real ripples; two sizes
                "float caustic_layer(vec2 p, float t) {\n"
                "  p += 0.25 * vec2(sin(p.y * 1.7 + t * 0.6), sin(p.x * 1.5 - t * 0.5));\n"
                "  vec2 i = floor(p), f = fract(p);\n"
                "  float d1 = 8.0, d2 = 8.0;\n"
                "  for (int y = -1; y <= 1; y++)\n"
                "    for (int x = -1; x <= 1; x++) {\n"
                "      vec2 g = vec2(x, y), c = i + g;\n"
                "      vec2 h = fract(sin(vec2(dot(c, vec2(127.1, 311.7)), dot(c, vec2(269.5, 183.3)))) * 43758.5453);\n"
                "      float d = length(g + 0.5 + 0.4 * sin(t * 0.8 + 6.2831 * h) - f);\n"
                "      if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;\n"
                "    }\n"
                "  return pow(clamp(1.0 - (d2 - d1) * 2.5, 0.0, 1.0), 4.0);\n"
                "}\n"
                "float caustic(vec2 p, float t) { return 0.65 * caustic_layer(p * 1.8, t) + 0.35 * caustic_layer(p * 3.1 + 5.0, t * 1.2); }\n"
                // (water there - the depth changed - and level, by the same test as main's)
                // (the sky there drawn yet: Scarlet / Violet's cutscenes draw it after the water - the lit image before the
                // water is still cleared, black, where it goes. Reflected, the sky came out black: streaks down the sea. The
                // cube's sky instead)
                "bool sky_drawn(vec2 u) { return dot(textureLod(t2, u, 0.0).rgb, vec3(1.0)) > 1e-5; }\n"
                "bool level_px(vec2 u) {\n"
                "  float a = depth_at(t0, u);\n"
                "  if (!(a > depth_at(t1, u) + 1e-7)) return false;\n"
                "  vec2 px = 1.0 / pc.sz.zw, ex = vec2(px.x, 0.0), ey = vec2(0.0, px.y);\n"
                "  vec3 Q = wpos(u, a);\n"
                "  vec3 Xa = Q - wpos(u - ex, depth_at(t0, u - ex)), Xb = wpos(u + ex, depth_at(t0, u + ex)) - Q;\n"
                "  vec3 Ya = Q - wpos(u - ey, depth_at(t0, u - ey)), Yb = wpos(u + ey, depth_at(t0, u + ey)) - Q;\n"
                "  vec3 N = cross(length(Xa) < length(Xb) ? Xa : Xb, length(Ya) < length(Yb) ? Ya : Yb);\n"
                "  return abs(N.y) >= 0.98 * length(N);\n"
                "}\n"
                "void main() {\n"
                "  vec2 uv = gl_FragCoord.xy / pc.sz.xy;\n"
                "  float dn = depth_at(t0, uv), db = depth_at(t1, uv);\n"
                "  if (!(dn > db + 1e-7)) { if (pc.prj.z > 2.5) { o = vec4(1.0, 0.0, 0.0, 1.0); return; } discard; }\n"  // (no water here: reversed depth, the nearer the larger)
                "  mat4 vp = inverse(mat4(pc.m0, pc.m1, pc.m2, pc.m3));\n"
                "  vec3 P = wpos(uv, dn);\n"
                // (window panes are drawn just like water, and being upright they'd be all mirror to the straight-up normal
                // below: only what is level gets a reflection - within about 11 degrees, as level water is: a car's
                // windshield, laid back 25-40 degrees, passed the old 45 and mirrored the street, #333. Each axis takes its
                // nearer neighbour, so an edge doesn't tilt it)
                "  vec2 px = 1.0 / pc.sz.zw, ex = vec2(px.x, 0.0), ey = vec2(0.0, px.y);\n"
                "  vec3 Xa = P - wpos(uv - ex, depth_at(t0, uv - ex)), Xb = wpos(uv + ex, depth_at(t0, uv + ex)) - P;\n"
                "  vec3 Ya = P - wpos(uv - ey, depth_at(t0, uv - ey)), Yb = wpos(uv + ey, depth_at(t0, uv + ey)) - P;\n"
                "  vec3 Ng = cross(length(Xa) < length(Xb) ? Xa : Xb, length(Ya) < length(Yb) ? Ya : Yb);\n"
                // (a thin upright strip between level water on both sides - the seam where two of Scarlet / Violet's water
                // meshes meet, a pixel wide - is water too: skipped, it showed as a line of the game's own water through
                // the reflections, depth and caustics. A window pane is upright over far more than that, and stays out.
                // LARECOMP_WATER_DEBUG=3: red no water, green not level)
                // (ws: the pass's weight, faded in from 25 degrees off level to 10 - a waterfall's lip moves with the
                // water, its triangles tilting by a good 10 degrees from frame to frame, and against the old hard
                // 11-degree cut whole triangles of it went in and out of the pass: they flickered. Still none on a car's
                // windshield, laid back 25-40 degrees, #333)
                "  float lv = abs(Ng.y) / max(length(Ng), 1e-12), ws = smoothstep(0.906, 0.985, lv);\n"
                "  if (ws <= 0.0) {\n"
                "    vec2 e2x = 2.0 * ex, e2y = 2.0 * ey;\n"
                "    if (!((level_px(uv - e2x) && level_px(uv + e2x)) || (level_px(uv - e2y) && level_px(uv + e2y)))) {\n"
                "      if (pc.prj.z > 2.5) { o = vec4(0.0, 1.0, 0.0, 1.0); return; }\n"
                "      discard;\n"
                "    }\n"
                "    ws = 1.0;\n"
                "  }\n"
                "  vec3 V = normalize(pc.cam.xyz - P);\n"
                // (seen from below - a cutscene's camera down at the waterline, Quaxly's fountain in Scarlet / Violet's first
                // scene: the far water's surface a few cm above the camera - a mirror ray goes down, into the pool's dark
                // floor at the bottom of the picture: the water went black. V.y is the camera's height over the water
                // over its distance, so its sign is the camera's side of the water's level, the same for every pixel of
                // it: at or below it nothing of the sky or the scene is mirrored - no reflection, the game's own water.
                // The width, 0.002, is only that the camera crossing the level (a boat, a wave) doesn't pop the whole
                // sea: 0.002 is 4 cm of height at 20 m, the scale of that scene. It isn't made wider on purpose - the fade went up to V.y 0.02, over the
                // distant sea seen from an ordinary camera height (1.7 m: beyond 85 m), where Fresnel mirrors most.
                // What the width doesn't cover - the ripples tilting the mirror ray under the surface - is R's, below)
                "  ws *= smoothstep(0.0, 0.002, V.y);\n"
                "  if (ws <= 0.0) { if (pc.prj.z > 2.5) { o = vec4(0.0, 0.0, 1.0, 1.0); return; } discard; }\n"
                // (level water: straight up - the depth's own slope left thin lines at its triangles' seams -
                // tilted by gentle moving ripples, prm.w the time)
                "  float tm = pc.prm.w;\n"
                "  vec2 rs = ripple_slope(P.xz, tm);\n"
                "  vec3 N = normalize(vec3(-rs.x * 0.006, 1.0, -rs.y * 0.006));\n"
                "  vec3 R = reflect(-V, N);\n"
                // (the ripples' tilt is at most 0.006 * sum(f^-0.2) = 0.0234 (ripple_slope), which moves R.y by at most
                // twice that, 0.047, from V.y: over V.y 0.047 no ray goes down and this does nothing. Under it a ray
                // tilted below the surface - self-shadowed by the ripple in life - is taken up again, mirrored in the
                // water's plane: it still reflects the sky and the scene, and not the floor below the water)
                "  R.y = abs(R.y);\n"
                "  float F = 0.05 + 0.95 * pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0);\n"
                "  float t = 0.1, found = 0.0, dz;\n"
                "  vec2 hit = uv, occ_q = uv;\n"
                "  vec3 skyc = vec3(-1.0);\n"
                "  float n_after = 0.0, n_hidden = 0.0, run = 0.0;\n"  // (steps since it first went behind something; of them, hidden)
                // the mirror image (prm.y bit 8; prj.w its plane - water at another level goes on below): a point of the
                // plane shows at its own uv there. The ripples: the ray's point at the distance the mirror shows, mirrored
                // and projected with the normal camera. Nothing drawn there: the screen's search, as without the mirror
                // (mw: how much of the mirror - its plane's tolerance grows with the distance, and fades out over as much
                // again: Scarlet / Violet's sea rises and falls with its waves, and a hard 15 cm cut made the far water
                // flicker between the mirror and the search from frame to frame; the search fills in the rest)
                "  bool mir = false;\n"
                "  float mw = 0.0;\n"
                "  vec3 mcol = vec3(0.0);\n"
                "  int fl0 = int(pc.prm.y + 0.5);\n"
                "  float mtol = 0.25 + 0.002 * length(P - pc.cam.xyz), mdy = abs(P.y - pc.prj.w);\n"
                "  if ((fl0 & 24) != 0 && mdy < 2.0 * mtol) {\n"
                "    float dist = -1.0;\n"  // (8: t5 the mirror's depth; 16, SSPR: t4's alpha the distance from the camera)
                "    if ((fl0 & 8) != 0) { float dm = fetch_at(t5, uv).r; if (dm > 0.0) dist = length(wpos(uv, dm) - P); }\n"
                "    else { float L = fetch_at(t4, uv).a; if (L > 0.0) dist = max(L - length(P - pc.cam.xyz), 0.0); }\n"
                "    if (dist >= 0.0) {\n"
                "      vec3 T = P + R * min(dist, 200.0);\n"
                "      T.y = 2.0 * pc.prj.w - T.y;\n"
                "      vec2 q = clamp(to_uv(vp, T, dz), vec2(0.0), vec2(1.0));\n"
                // (SSPR's holes: all four texels filled, or the search - a filtered read would darken towards them)
                "      if ((fl0 & 8) != 0 ? fetch_at(t5, q).r > 0.0 : all(greaterThan(textureGather(t4, q, 3), vec4(0.0)))) {\n"
                "        mw = 1.0 - smoothstep(mtol, 2.0 * mtol, mdy);\n"
                "        mir = mw >= 0.999;\n"
                "        mcol = textureLod(t4, q, 0.0).rgb;\n"
                "      }\n"
                "    }\n"
                "  }\n"
                // (64 steps from 10 cm, x1.14 each: ~400 m. The earlier 48 x1.13 reached ~35 m; Scarlet /
                // Violet's lakes and rivers have their banks farther than that, and the search ended short of them)
                // Treat the mirror as final even on a miss. Fade its coverage in the blend
                // below so depth, caustics and vivid water remain independent.
                "  bool planarOnly = (fl0 & 32) != 0;\n"
                "  if (planarOnly) mir = true;\n"
                "  for (int i = 0; i < 64 && !mir; i++) {\n"
                "    vec3 Q = P + R * t;\n"
                "    vec2 q = to_uv(vp, Q, dz);\n"
                "    if (any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0))) || dz <= 0.0) break;\n"
                "    float ds = depth_at(t1, q);\n"
                // (water drawn there, and the ray behind the bed under it - the depth before the water: a stream climbing
                // away from the camera, Scarlet / Violet's aren't level. What is under water is never in a reflection:
                // taken as a hit, it mirrored the stones in a stream's far part, which looked dry. Passed by - not a hit,
                // not hidden -: the ray goes on to the bank or the sky beyond)
                "    if (ds > dz && depth_at(t0, q) > ds + 1e-7) { t *= 1.14; continue; }\n"
                "    if (n_after > 0.0 || ds > dz) n_after += 1.0;\n"
                "    if (ds > dz) {\n"  // (the scene is in front of the ray here: it passed behind something)
                "      vec3 S = wpos(q, ds);\n"
                "      if (length(S - Q) < t * 0.2 + 0.25) { found = 1.0; hit = q; break; }\n"
                "      float ls = length(S - pc.cam.xyz), lq = length(Q - pc.cam.xyz);\n"
                // (close behind it, the ray went into a wall: that ends it)
                "      if (ls > 0.8 * lq) { if (n_hidden == 0.0) occ_q = q; n_hidden += 1.0; break; }\n"
                // (something thin - the player, a lamp post - only hides the ray on screen: a metre to either side the
                // ray isn't behind anything, so on past it, and it doesn't count as hidden. Otherwise a broad surface; only
                // a little in front of the ray, step after step, it is a thick one - the face of a bridge over the ray
                // inside its arch - and blocks it: coming out above it, the ray would pick up the lit buildings behind
                // the bridge on screen)
                "      vec3 side = normalize(cross(S - pc.cam.xyz, vec3(0.0, 1.0, 0.0)));\n"
                "      float dzs;\n"
                "      vec2 qa = to_uv(vp, S + side, dzs), qb = to_uv(vp, S - side, dzs);\n"
                "      if (depth_at(t1, qa) <= dz || depth_at(t1, qb) <= dz) run = 0.0;\n"
                // (and far in front of the ray - a tree's crown between the camera and the sea - it only hides the ray
                // on screen, as a thin thing does: the ray passes far behind it. Counted hidden, its leaves' shade
                // darkened the reflection in streaks down the sea, a column wherever the crown hid the ray)
                "      else if (ls < 0.5 * lq) run = 0.0;\n"
                "      else {\n"
                "        if (n_hidden == 0.0) occ_q = q;\n"
                "        n_hidden += 1.0;\n"
                "        run = ls > 0.5 * lq ? run + 1.0 : 0.0;\n"
                "        if (run >= 2.0) { n_hidden = n_after; break; }\n"
                "      }\n"
                "    } else run = 0.0;\n"
                "    t *= 1.14;\n"
                "  }\n"
                // (a ray that stayed hidden to its end went under something the camera can't see - a bridge's arch,
                // an awning: what it mirrors is that, in shade, not the cube, which was captured out in the open and
                // at night shows the city's lights there. Mostly hidden: the occluder's colour, darkened)
                "  float hidden = found == 0.0 && n_after > 0.0 ? smoothstep(0.5, 0.9, n_hidden / n_after) : 0.0;\n"
                "  bool top = false;\n"
                "  if (found == 0.0 && hidden < 0.5 && !mir) {\n"  // (nothing hit: the sky, where the far end of the ray is on screen and is sky)
                "    vec2 q = to_uv(vp, P + R * 5000.0, dz), qf = q;\n"
                "    bool fill = false;\n"
                "    float ew = 1.0;\n"
                "    if (all(greaterThanEqual(q, vec2(0.0))) && all(lessThanEqual(q, vec2(1.0)))) {\n"
                "      float dq = depth_at(t1, q);\n"
                // (the drawn sky itself, taken whole: not faded into the cube by the picture's edge as a hit on a rock is -
                // past the edge there is more sky, never the cube's pink at night)
                "      if (dq <= 0.0 && sky_drawn(q)) { found = 1.0; hit = q; skyc = textureLod(t2, q, 0.0).rgb; }\n"
                // (the sky there hidden on screen by something nearer than the water - a palm's leaves, a bush by the
                // shore: it doesn't hide the sky from the water, the ray goes up far behind it. The cube instead showed
                // the leaves' outline down the sea at night, its colour not the drawn sky's - pink columns under every
                // tree with water behind it. A far mountain there stays as it was - the search would have hit it)
                "      else if (dq > 0.0 && length(wpos(q, dq) - pc.cam.xyz) < length(P - pc.cam.xyz)) fill = true;\n"
                "    }\n"
                // (off the picture - water by its left or right edge, its ray's far end past it: the sky at the edge at
                // that height, or the top row's - where the picture's edge there is sky (ew: its share of sky). The cube
                // there put a pink haze down both sides of the sea at night as the camera turned; a stream in a canyon,
                // whose edge there is the cliff, keeps the cube - the sky would put a blue strip down its edge)
                "    else if (q.y <= 1.0 && dz > 0.0 && dz < 1.0 && all(lessThan(abs(q - 0.5), vec2(4.0)))) {\n"
                "      vec2 hx = 0.5 / vec2(textureSize(t6, 0));\n"
                "      qf = clamp(q, hx, 1.0 - hx);\n"
                "      top = q.y < 0.0;\n"  // (past a top corner too: the side's own sky there made a paler wedge in the sea's corners)
                "      ew = top ? 1.0 : smoothstep(0.25, 0.75, textureLod(t6, qf, 0.0).a);\n"
                "      fill = ew > 0.0;\n"
                "    }\n"
                // (the drawn sky beside that point, at its height - the sky changes mostly with height, white by the horizon
                // and blue above: water_skyfill.frag's image, the sky seen through the picture at 1/8 size, from both sides
                // out along its row until a texel's worth of sky is gathered. Close by, so it meets the sky beside the trunk
                // or the crown; and smooth, its texels being means and the same for neighbouring pixels: the nearest gap in
                // the leaves pixel by pixel speckled the sea in thin columns, and the mean of the whole row put a paler band
                // in the crown's outline wherever a cloud was in that row. None in the row: its smaller levels, the means
                // over ever wider areas)
                // (past the top - the camera tilted down to the water: the far end of its ray is above the picture, and
                // the picture's top row is mostly what hides the sky - a palm's leaves, with the sky in thin gaps or a thin
                // band by the horizon. Gathered along that row, each column found its own gap, or none and the wide means,
                // and the sea had pale columns in the leaves' outline. The mean of all the sky in the picture instead -
                // the same for every pixel; none in the picture: the cube)
                "    if (top && fill) {\n"
                "      vec4 m = textureLod(t6, vec2(0.5), float(textureQueryLevels(t6) - 1));\n"
                "      ew = smoothstep(0.002, 0.02, m.a);\n"
                "      if (ew > 0.0) { found = ew; skyc = m.rgb / m.a; hit = qf; }\n"
                "      fill = false;\n"
                "    }\n"
                "    if (fill) {\n"
                // (out along the row 8 texels at full detail, then on at each smaller level - 16, 32 ... 256 texels away -
                // at most ~50 reads: a row with no sky in it, a stream down a canyon behind its grassy bank, read all 240
                // texels of it a pixel and took the frame to 5 fps)
                "      vec4 acc = textureLod(t6, qf, 0.0);\n"
                "      float tx0 = 1.0 / float(textureSize(t6, 0).x);\n"
                "      for (int l = 0; l < 6 && acc.a < 1.0; l++) {\n"
                "        float tx = tx0 * exp2(float(l));\n"
                "        if (qf.x - 4.0 * tx < 0.0 && qf.x + 4.0 * tx > 1.0) break;\n"
                "        for (int k = l == 0 ? 1 : 5; k <= 8 && acc.a < 1.0; k++) {\n"
                "          float d = float(k) * tx;\n"
                "          acc += textureLod(t6, vec2(qf.x - d, qf.y), float(l)) + textureLod(t6, vec2(qf.x + d, qf.y), float(l));\n"
                "        }\n"
                "      }\n"
                "      for (int l = 1; l < 10 && acc.a < 0.25; l++) acc = textureLod(t6, qf, float(l));\n"
                "      if (acc.a > 1e-3) { found = ew; skyc = acc.rgb / acc.a; hit = qf; }\n"
                "    }\n"
                "  }\n"
                "  vec2 e = min(hit, 1.0 - hit);\n"
                "  float edge = found * clamp(min(e.x, e.y) * 12.0, 0.0, 1.0);\n"
                // (off the picture: the game's reflection cube. Its probe sits elsewhere, and at night it holds the lamps
                // around it as bright spots that would show up where there is no lamp: capped at 3x its face's mean)
                // (pc.cam.w: the cube's brightness matched to the sky drawn - exec.c water_sky_probe; 1 before that)
                "  vec3 env = textureLod(t3, R, 0.0).rgb * pc.cam.w, avg = textureLod(t3, R, 16.0).rgb * pc.cam.w;\n"
                "  env *= min(1.0, 3.0 * max(avg.r, max(avg.g, avg.b)) / max(max(env.r, max(env.g, env.b)), 1e-4));\n"
                "  env = mix(env, textureLod(t2, occ_q, 0.0).rgb * 0.35, hidden);\n"
                "  vec3 col = mir ? mcol : mix(mix(env, skyc.r >= 0.0 ? skyc : textureLod(t2, hit, 0.0).rgb, skyc.r >= 0.0 ? found : edge), mcol, mw);\n"
                "  if (pc.prj.z != 0.0) { o = vec4(pc.prj.z > 1.5 ? env : col, 1.0); return; }\n"  // (2: the cube alone)
                "  float a = clamp(F * pc.prm.x, 0.0, 1.0) * ws;\n"
                "  if (planarOnly) a *= mw;\n"
                "#ifdef WATER_DUAL\n"
                "  int fl = int(pc.prm.y + 0.5);\n"
                "  vec3 B = wpos(uv, db);\n"
                "  float path = db > 0.0 ? length(B - P) : 30.0;\n"  // (through the water to its floor, metres)
                "  vec3 Tr = vec3(1.0), add = vec3(0.0);\n"
                "  vec3 sky = textureLod(t3, vec3(0.0, 1.0, 0.0), 16.0).rgb * pc.cam.w;\n"  // (the light from above: the cube's mean)
                "  if ((fl & 1) != 0) {\n"  // (deep water keeps part of the game's own colour: the fade's floor)
                "    Tr = mix(vec3(0.40, 0.50, 0.60), vec3(1.0), exp(-vec3(0.45, 0.12, 0.07) * pc.prj.x * path));\n"
                "    add += (1.0 - Tr) * sky * vec3(0.02, 0.06, 0.10);\n"
                "  }\n"
                "  if ((fl & 2) != 0 && db > 0.0) {\n"  // (fading with depth, and none right at the shore)
                "    float c = caustic(B.xz, tm) * exp(-0.6 * path) * smoothstep(0.03, 0.25, path);\n"
                "    add += textureLod(t2, uv, 0.0).rgb * c * 0.8 * pc.prj.y * Tr;\n"
                "  }\n"
                "  if ((fl & 4) != 0) {\n"  // (vivid: less red through it - turquoise - and a faint glow of its own)
                "    Tr *= vec3(0.88, 0.98, 1.0);\n"
                "    add += sky * vec3(0.0, 0.035, 0.045) + vec3(0.0, 0.007, 0.009);\n"
                "  }\n"
                "  Tr = mix(vec3(1.0), Tr, ws), add *= ws;\n"
                "  o = vec4(col * a + (1.0 - a) * add, 1.0);\n"
                "  o1 = vec4((1.0 - a) * Tr, 1.0);\n"
                "#else\n"
                "  o = vec4(col, a);\n"
                "#endif\n"
                "}\n";
            const char *dual_decl = dual ? "layout(location = 0, index = 1) out vec4 o1;\n#define WATER_DUAL 1\n" : "";
            size_t n = strlen(gtao_common) + strlen(dual_decl) + strlen(body) + 1;
            *src = malloc(n);
            snprintf(*src, n, "%s%s%s", gtao_common, dual_decl, body);
        }
        return *src;
    }
    // ---- the planar reflection's depth for its lighting (exec.c planar_light): t0 the depth drawn with the clipping
    // mirrored camera; each pixel back to the world (inv: that camera's inverse; ndc y up) and into the unclipped one
    // (vpm) - the depth the game's own projection decodes. Nothing drawn (0) stays 0.
    if (!strcmp(name, "planar_depth.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(push_constant) uniform P { mat4 inv; mat4 vpm; } pc;\n"
               "layout(set = 0, binding = 0) uniform sampler2D t0;\n"
               "layout(location = 0) out vec4 o;\n"
               "void main() {\n"
               "  ivec2 p = ivec2(gl_FragCoord.xy);\n"
               "  vec2 sz = vec2(textureSize(t0, 0));\n"
               "  float d = texelFetch(t0, p, 0).r;\n"
               "  if (d <= 0.0) { o = vec4(0.0); return; }\n"
               "  vec2 uv = (vec2(p) + 0.5) / sz;\n"
               "  vec4 w = pc.inv * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);\n"
               "  vec4 c = pc.vpm * vec4(w.xyz / w.w, 1.0);\n"
               "  o = vec4(c.z / c.w, 0.0, 0.0, 1.0);\n"
               "}\n";
    }
    // ---- SSPR (exec.c sspr_run): every pixel of the scene over the water's plane (t, the depth before the water), mirrored
    // (M: its ndc and depth -> the mirror's clip space), writes where it came from at the half-size pixel it lands on. Of
    // those that land together the largest value wins: row << 16 | column, the row counted from the picture's top, so
    // the one lowest on the screen (o.z < 0: the image's rows as they are; else the row is o.z - row, it is upside down)
    if (!strcmp(name, "sspr_project.comp")) {
        *stage = STAGE_COMPUTE;
        return "#version 450\n"
               "layout(local_size_x = 8, local_size_y = 8) in;\n"
               "layout(push_constant) uniform P { mat4 M; vec4 ry, rw, o; } pc;\n"
               "layout(set = 0, binding = 0) uniform sampler2D t;\n"
               "layout(set = 0, binding = 1, r32ui) uniform coherent uimage2D h;\n"
               "void main() {\n"
               "  ivec2 p = ivec2(gl_GlobalInvocationID.xy), s = textureSize(t, 0), hs = imageSize(h);\n"
               "  if (p.x >= s.x || p.y >= s.y) return;\n"
               "  float d = texelFetch(t, p, 0).r;\n"
               "  if (d <= 0.0) return;\n"  // (the sky: reversed depth)
               "  vec2 uv = (vec2(p) + 0.5) / vec2(s);\n"
               "  vec4 n = vec4(uv.x * 2.0 - 1.0, (uv.y * 2.0 - 1.0) * pc.o.x, d, 1.0);\n"
               "  if (dot(pc.ry, n) / dot(pc.rw, n) <= pc.o.y + 0.02) return;\n"  // (under the plane: nothing it mirrors)
               "  vec4 c = pc.M * n;\n"
               "  if (c.w <= 0.0) return;\n"
               "  vec2 q = vec2(c.x / c.w * 0.5 + 0.5, c.y / c.w * pc.o.x * 0.5 + 0.5);\n"
               "  if (any(lessThan(q, vec2(0.0))) || any(greaterThanEqual(q, vec2(1.0)))) return;\n"
               "  uint row = pc.o.z < 0.0 ? uint(p.y) : uint(pc.o.z) - uint(p.y);\n"
               "  imageAtomicMax(h, ivec2(q * vec2(hs)), row << 16 | uint(p.x));\n"
               "}\n";
    }
    // t0 the hash, t1 the lit image, t2 the depth before the water; alpha: how far the mirrored point is from the camera,
    // 0 for none. prj.x: as o.z above, prj.w the plane
    if (!strcmp(name, "sspr_resolve.frag")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\n"
               "layout(push_constant) uniform P { vec4 m0, m1, m2, m3, cam, prm, sz, prj; } pc;\n"
               "layout(set = 0, binding = 0) uniform usampler2D t0;\n"
               "layout(set = 0, binding = 1) uniform sampler2D t1;\n"
               "layout(set = 0, binding = 2) uniform sampler2D t2;\n"
               "layout(location = 0) out vec4 o;\n"
               "void main() {\n"
               "  ivec2 p = ivec2(gl_FragCoord.xy), s = textureSize(t0, 0);\n"
               "  uint v = texelFetch(t0, p, 0).r;\n"
               "  if (v == 0u) {\n"  // (a crack: from the neighbours)
               "    const ivec2 a[4] = ivec2[](ivec2(0, 1), ivec2(0, -1), ivec2(1, 0), ivec2(-1, 0));\n"
               "    for (int i = 0; i < 4; i++) v = max(v, texelFetch(t0, clamp(p + a[i], ivec2(0), s - 1), 0).r);\n"
               "  }\n"
               "  if (v == 0u) { o = vec4(0.0); return; }\n"
               "  ivec2 q = ivec2(int(v & 0xFFFFu), pc.prj.x < 0.0 ? int(v >> 16) : int(pc.prj.x) - int(v >> 16));\n"
               "  vec2 uv = (vec2(q) + 0.5) / pc.sz.zw;\n"
               "  vec4 w = (uv.x * 2.0 - 1.0) * pc.m0 + (uv.y * 2.0 - 1.0) * pc.prm.z * pc.m1 + texelFetch(t2, q, 0).r * pc.m2 + pc.m3;\n"
               "  vec3 W = w.xyz / w.w;\n"
               "  W.y = 2.0 * pc.prj.w - W.y;\n"
               "  o = vec4(texelFetch(t1, q, 0).rgb, length(W - pc.cam.xyz));\n"
               "}\n";
    }
    // ---- the reflection cube's brightness against the sky the game drew (exec.c water_sky_probe), into a 1 x 1 image:
    // t0 the depth before the water, t2 the lit image before it, t3 the cube. Over a 48 x 27 grid of the picture, where
    // nothing was drawn (depth 0: the sky), the summed luminance of the picture (.x) and of the cube in that pixel's
    // direction (.y, a blurred level: the stars' and lamps' single texels don't count), and how many (.z)
    // ---- the water's hidden sky (exec.c water_apply_pending): t1 the depth before the water, t2 the picture before it;
    // into an image 1/8 the size, each texel the drawn sky's mean over its 8 x 8 pixels (4 x 4 samples) times the share
    // of them that are sky (.a): its smaller levels (blits) are then the means over ever wider areas, holes included -
    // the water shader divides by .a
    if (!strcmp(name, "water_skyfill.frag")) {
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "layout(set = 0, binding = 2) uniform sampler2D t2;\n"
                "void main() {\n"
                "  vec2 osz = ceil(pc.sz.zw / 8.0);\n"
                "  vec3 sum = vec3(0.0);\n"
                "  float n = 0.0;\n"
                "  for (int j = 0; j < 4; j++)\n"
                "    for (int i = 0; i < 4; i++) {\n"
                "      vec2 uv = (gl_FragCoord.xy - 0.5 + (vec2(i, j) + 0.5) / 4.0) / osz;\n"
                "      if (any(greaterThan(uv, vec2(1.0))) || depth_at(t1, uv) > 0.0) continue;\n"
                "      vec3 c = textureLod(t2, uv, 0.0).rgb;\n"
                "      if (dot(c, vec3(1.0)) <= 1e-5) continue;\n"  // (not drawn yet: water_sky.frag's note)
                "      sum += c; n += 1.0;\n"
                "    }\n"
                "  o = vec4(sum / 16.0, n / 16.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    if (!strcmp(name, "water_sky.frag")) {
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "layout(set = 0, binding = 2) uniform sampler2D t2;\n"
                "layout(set = 0, binding = 3) uniform samplerCube t3;\n"
                "void main() {\n"
                "  const vec3 lw = vec3(0.2126, 0.7152, 0.0722);\n"
                "  float sp = 0.0, sc = 0.0, n = 0.0;\n"
                "  for (int j = 0; j < 27; j++)\n"
                "    for (int i = 0; i < 48; i++) {\n"
                "      vec2 uv = (vec2(i, j) + 0.5) / vec2(48.0, 27.0);\n"
                "      if (depth_at(t0, uv) > 0.0) continue;\n"
                // (not drawn yet - a cutscene draws its sky after the water: cleared black, it pulled the cube to x0.001
                // and the water went black)
                "      if (dot(textureLod(t2, uv, 0.0).rgb, vec3(1.0)) <= 1e-5) continue;\n"
                "      vec3 d = normalize(wpos(uv, 1e-5) - pc.cam.xyz);\n"  // (a point far along the pixel's ray)
                "      sp += dot(textureLod(t2, uv, 0.0).rgb, lw);\n"
                "      sc += dot(textureLod(t3, d, 3.0).rgb, lw);\n"
                "      n += 1.0;\n"
                "    }\n"
                "  o = vec4(sp, sc, n, 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    // ---- the water's height for the planar reflections (exec.c planar_level_probe), into a 1 x 1 image: t0 the depth
    // now, t1 the depth before the water; over a 48 x 27 grid of the picture, where the water drew, the mean world
    // height of the commonest level (a fountain and a river below it are two: their mean would be neither), by metre
    // (.x), and how many (.y)
    if (!strcmp(name, "water_level.frag")) {
        *stage = STAGE_FRAGMENT;
        static char *src;
        if (!src) {
            static const char body[] =
                "void main() {\n"
                "  float sum[32], cnt[32];\n"
                "  for (int k = 0; k < 32; k++) sum[k] = cnt[k] = 0.0;\n"
                "  for (int j = 0; j < 27; j++)\n"
                "    for (int i = 0; i < 48; i++) {\n"
                "      vec2 uv = (vec2(i, j) + 0.5) / vec2(48.0, 27.0);\n"
                "      float dn = depth_at(t0, uv), db = depth_at(t1, uv);\n"
                "      if (dn > db + 1e-7) { float y = wpos(uv, dn).y; int k = int(mod(floor(y), 32.0)); sum[k] += y; cnt[k] += 1.0; }\n"
                "    }\n"
                // (each level with its neighbours: water right at a whole metre - a river at 76.0 - splits its samples
                // between two bins, and with the camera's jitter it lost to a smaller water once every 8 frames)
                "  int b = 0;\n"
                "  float bc = -1.0;\n"
                "  for (int k = 0; k < 32; k++) {\n"
                "    float c = cnt[(k + 31) % 32] + cnt[k] + cnt[(k + 1) % 32];\n"
                "    if (c > bc) { bc = c; b = k; }\n"
                "  }\n"
                "  float s3 = sum[(b + 31) % 32] + sum[b] + sum[(b + 1) % 32];\n"
                "  o = vec4(bc > 0.0 ? s3 / bc : 0.0, bc, 0.0, 1.0);\n"
                "}\n";
            size_t n = strlen(gtao_common) + strlen(body) + 1;
            src = malloc(n);
            snprintf(src, n, "%s%s", gtao_common, body);
        }
        return src;
    }
    if (!strcmp(name, "clear.vert")) {
        *stage = STAGE_VERTEX;
        return "#version 450\n"
               "layout(push_constant) uniform P { vec4 c; vec4 d; } pc;\n"
               "void main() {\n"
               "  vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);\n"
               "  gl_Position = vec4(p * 2.0 - 1.0, pc.d.x, 1.0);\n"
               "}\n";
    }
    // clear.frag.<f|i|u><index>: writes the push-constant colour to colour target <index>
    if (!strncmp(name, "clear.frag.", 11)) {
        *stage = STAGE_FRAGMENT;
        static __thread char buf[512];
        char k = name[11];
        int idx = atoi(name + 12);
        const char *ty = k == 'i' ? "ivec4" : k == 'u' ? "uvec4" : "vec4";
        const char *cv = k == 'i' ? "floatBitsToInt(pc.c)" : k == 'u' ? "floatBitsToUint(pc.c)" : "pc.c";
        snprintf(buf, sizeof buf,
                 "#version 450\n"
                 "layout(push_constant) uniform P { vec4 c; vec4 d; } pc;\n"
                 "layout(location = %d) out %s o;\n"
                 "void main() { o = %s; }\n", idx, ty, cv);
        return buf;
    }
    if (!strcmp(name, "clear.frag.none")) {
        *stage = STAGE_FRAGMENT;
        return "#version 450\nvoid main() {}\n";
    }
    // (exec.c gfast_finish) a storing dispatch's device-local copy back to the guest heap: only the words the dispatch
    // changed (copy f vs its untouched twin o), so the CPU's writes to the rest of the buffer meanwhile survive - and
    // not a word the CPU rewrote meanwhile either (h no longer the twin's): the CPU's write is the later one (#70 #81
    // #82 #86: a counter the dispatch counts up and the CPU resets for the next frame got the old count back, and the
    // list it indexes ran on into the indirect draws' parameters). pc.cpu_wins 0: the dispatch's word regardless.
    if (!strcmp(name, "gfast_merge.comp")) {
        *stage = STAGE_COMPUTE;
        return "#version 450\n"
               "layout(local_size_x = 256) in;\n"
               "layout(std430, set = 0, binding = 0) buffer H { uint h[]; };\n"
               "layout(std430, set = 0, binding = 1) readonly buffer F { uint f[]; };\n"
               "layout(std430, set = 0, binding = 2) readonly buffer O { uint o[]; };\n"
               "layout(push_constant) uniform P { uint src; uint dst; uint n; uint cpu_wins; } pc;\n"
               "void main() {\n"
               "  uint i = gl_GlobalInvocationID.x;\n"
               "  if (i >= pc.n) return;\n"
               "  uint v = f[pc.src + i], w = o[pc.src + i];\n"
               "  if (v != w && (pc.cpu_wins == 0u || h[pc.dst + i] == w)) h[pc.dst + i] = v;\n"
               "}\n";
    }
    return NULL;
}

VkShaderModule vk_builtin_shader(const char *name) {
    enum { BUILTIN_CAPACITY = 128 };
    static struct { char name[32]; VkShaderModule m; } cache[BUILTIN_CAPACITY];
    static int n;
    for (int i = 0; i < n; i++) if (!strcmp(cache[i].name, name)) return cache[i].m;
    int stage = 0;
    const char *src = builtin_src(name, &stage);
    if (!src) FATAL("no built-in shader %s\n", name);
    VkShaderModule m = vk_compile_glsl(src, stage, name);
    if (!m) FATAL("built-in shader %s failed to compile\n", name);
    if (n < BUILTIN_CAPACITY) { snprintf(cache[n].name, sizeof cache[n].name, "%s", name); cache[n++].m = m; }
    return m;
}
