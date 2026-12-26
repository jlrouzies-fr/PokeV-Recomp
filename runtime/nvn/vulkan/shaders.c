#include "world_query.h"
#include "world_sky_glsl.h"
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
    if (!strcmp(name, "world_transmission.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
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
            "void main(){\n"
            "    color=vec4(0);\n"
            "    ivec2 size=textureSize(dep,0);\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    if(tag!=21u&&tag!=22u)return;\n"
            "    vec3 rho=texelFetch(base,p,0).rgb;\n"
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
            "    if(back<=0.)return;\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            "    uint i;float d,vis;\n"
            "    if(!trace(P,L,.075,false,i,d,vis))return;\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    if((mesh.v[i].w>>24)!=(273u-tag))return;\n"
            "    if(debug)color.g=1.;\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 farN=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "    float incident=abs(dot(farN,L));\n"
            "    float reached=sunlit(P+(d+.002)*L,L);\n"
            "    if(debug){color.b=reached;return;}\n"
            "    // Straight-through slab approximation, RGB attenuation lengths in metres.\n"
            "    vec3 lengths=tag==21u?vec3(.008,.0035,.002):vec3(.012,.005,.003);\n"
            "    vec3 through=exp(-d/lengths);\n"
            "    color.rgb=pc.dims.rgb*rho*through*(min(back,incident)*reached*pc.dims.w/3.14159265);\n"
            "}\n";
    }
    if (!strcmp(name, "world_dome.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D surface;\n"
            "layout(binding=1) uniform sampler2D scattered;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            WORLD_SKY_GLSL
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    if(texelFetch(surface,p,0).r>0.)discard;\n"
            "    vec2 uv=gl_FragCoord.xy/vec2(textureSize(surface,0));\n"
            "    vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),0.,1.);\n"
            "    vec3 D=normalize(h.xyz-h.w*pc.eye.xyz);\n"
            "    vec3 L=normalize(pc.sun.xyz);\n"
            "    float r=pc.opts.x;\n"
            "    vec3 radiance=(int(pc.dims.w)&1)==0?vec3(0):airLight(D,L);\n"
            "    if(D.y>0.&&dot(D,L)>1.-.5*r*r)radiance+=pc.dims.rgb/(3.14159265*r*r);\n"
            "    color=vec4(radiance,1.);\n"
            "}\n";
    }
    if (!strcmp(name, "world_water.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "#extension GL_EXT_ray_query : require\n"
            "#extension GL_EXT_buffer_reference2 : require\n"
            "#extension GL_EXT_buffer_reference_uvec2 : require\n"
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
            WORLD_QUERY
            WORLD_SKY_GLSL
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
            "// Differentiate a band of gravity waves in world metres. Attenuate\n"
            "// frequencies above the projected Nyquist limit before evaluating rays.\n"
            "vec3 waterNormal(vec2 P,vec2 dx,vec2 dy,vec3 V){\n"
            "    vec3 up=vec3(0,1,0);\n"
            "    if((int(pc.dims.w)&2)==0)return up;\n"
            "    float time=pc.opts.y;\n"
            "    vec2 slope=vec2(0),dir=vec2(.8,.6);\n"
            "    float k=.62;\n"
            "    for(int j=0;j<12;j++){\n"
            "        vec2 K=dir*k;\n"
            "        vec2 w=vec2(dot(K,dx),dot(K,dy));\n"
            "        float filterWeight=exp(-dot(w,w)*.125);\n"
            "        float phase=dot(K,P)-sqrt(9.81*k)*time;\n"
            "        slope+=dir*cos(phase)*filterWeight*(.025/(1.+.09*float(j)));\n"
            "        dir=mat2(-.73737,.67549,-.67549,-.73737)*dir;\n"
            "        k*=1.53;\n"
            "    }\n"
            "    // A flat depth mesh cannot represent self-masking at grazing angles.\n"
            "    float limit=max(1.,dot(slope,V.xz)/(.45*V.y));\n"
            "    return normalize(vec3(-slope.x,limit,-slope.y));\n"
            "}\n"
            "vec3 mirror(vec3 P,vec3 D,vec3 L,out bool hit){\n"
            "    uint i;float t,vis;\n"
            "    hit=trace(P,D,3000.,false,i,t,vis);\n"
            "    if(!hit){\n"
            "        float r=pc.opts.x;\n"
            "        vec3 disk=dot(D,L)>1.-.5*r*r?pc.dims.rgb/(pi*r*r):vec3(0);\n"
            "        return sky(D,L)+disk;\n"
            "    }\n"
            "    Mesh mesh=Mesh(WORLD_MESH);\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 N=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "    if(dot(N,D)>0.)N=-N;\n"
            "    vec3 point=P+t*D+.008*N;\n"
            "    float nl=max(0.,dot(N,L));\n"
            "    vec3 result=vec3(0);\n"
            "    if(nl>0.)result=unpackUnorm4x8(mesh.v[i].w).rgb*pc.dims.rgb*(nl*sunlit(point,L)/pi);\n"
            "    if((int(pc.dims.w)&4)!=0&&(mesh.v[i].w>>24)==254u){\n"
            "        uint g=mesh.v[i+1].w;\n"
            "        result+=vec3(g&63u,(g>>6)&63u,(g>>12)&63u)*(exp2(float(g>>18)-32.)/63.);\n"
            "    }\n"
            "    return result;\n"
            "}\n"
            "// Single scatter in a homogeneous water column. Both view and sun\n"
            "// segments attenuate with depth. Radiance comes only from the source.\n"
            "vec3 submerged(vec3 P,vec3 D,vec3 N,vec3 L){\n"
            "    float above=dot(L,N);\n"
            "    if(above<=0.)return vec3(0.);\n"
            "    vec3 S=-refract(-L,N,eta);\n"
            "    float below=dot(S,N);\n"
            "    vec3 incident=pc.dims.rgb*((1.-dielectric(above))*above/below);\n"
            "    vec3 sigmaS=vec3(.012,.025,.032);\n"
            "    vec3 sigma=vec3(.38,.09,.055)+sigmaS;\n"
            "    vec3 k=sigma*(1.+abs(dot(N,D))/below);\n"
            "    uint i;float d,vis;\n"
            "    bool floorHit=trace(P,D,150.,false,i,d,vis);\n"
            "    if(!floorHit)d=150.;\n"
            "    vec3 T=exp(-d*k);\n"
            "    float t=min(.5*d,1./k.y);\n"
            "    vec3 sampleP=P+t*D;\n"
            "    float lengthToAir=-t*dot(N,D)/below;\n"
            "    uint i_dummy;float d_dummy;float transmission=1.;\n"
            "    if(lengthToAir>.008)trace(sampleP,S,lengthToAir,true,i_dummy,d_dummy,transmission);\n"
            "    float visibility=transmission*sunlit(sampleP+S*lengthToAir+.005*N,L);\n"
            "    vec3 result=incident*(1.-T)*sigmaS/k*(visibility/(4.*pi));\n"
            "    if(floorHit){\n"
            "        Mesh mesh=Mesh(WORLD_MESH);\n"
            "        vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "        vec3 n=normalize(cross(uintBitsToFloat(mesh.v[i+1].xyz)-a,uintBitsToFloat(mesh.v[i+2].xyz)-a));\n"
            "        if(dot(n,D)>0.)n=-n;\n"
            "        vec3 bottom=P+d*D+.006*n;\n"
            "        float path=-d*dot(N,D)/below;\n"
            "        float v=1.;\n"
            "        if(path>.008)trace(bottom,S,path,true,i_dummy,d_dummy,v);\n"
            "        float nl=max(0.,dot(n,S));\n"
            "        if(nl>0.)result+=T*incident*unpackUnorm4x8(mesh.v[i].w).rgb*(v*nl*sunlit(bottom+S*path+.005*N,L)/pi);\n"
            "    }\n"
            "    return result;\n"
            "}\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    float z=texelFetch(surface,p,0).r;\n"
            "    if(z<=texelFetch(dep,p,0).r+1e-7)discard;\n"
            "    vec3 P=positionAt(p);\n"
            "    ivec2 x=ivec2(1,0),y=ivec2(0,1);\n"
            "    vec3 a=P-positionAt(p-x),b=positionAt(p+x)-P;\n"
            "    vec3 c=P-positionAt(p-y),d=positionAt(p+y)-P;\n"
            "    vec3 g=cross(dot(a,a)<dot(b,b)?a:b,dot(c,c)<dot(d,d)?c:d);\n"
            "    if(!(g.y*g.y>.96*dot(g,g)))discard;\n"
            "    vec3 N=vec3(0,1,0);\n"
            "    vec3 V=normalize(pc.eye.xyz-P),L=normalize(pc.sun.xyz);\n"
            "    float nv=dot(N,V);\n"
            "    if(nv<=0.)discard;\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            "    vec3 H=waterNormal(P.xz,(dot(a,a)<dot(b,b)?a:b).xz,(dot(c,c)<dot(d,d)?c:d).xz,V);\n"
            "    bool hit;\n"
            "    vec3 reflected=mirror(P+.008*N,reflect(-V,H),L,hit);\n"
            "    vec3 through=submerged(P-.008*N,refract(-V,H,eta),N,L);\n"
            "    vec3 combined=mix(through,reflected,dielectric(clamp(dot(H,V),0.,1.)));\n"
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
            "    if(tr.x==0.)return 1.;\n"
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
            "    if(dot(n,L)<0.)n=-n;\n"
            "    vec3 origin=P+n*(.008+.00035*dist)+L*.005;\n"
            "    vec3 T=normalize(cross(L,abs(L.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "    vec3 B=cross(L,T);\n"
            "    float phase=6.283185*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n"
            "    float hits=0.;\n"
            "    proxyVP=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            "    if(pc.opts.y<0.)lastTriangle=3u*uint(texelFetch(weather,ivec2(3,0),0).x);\n"
            "    int taps=clamp(int(abs(pc.opts.y)),1,32);\n"
            "    for(int i=0;i<taps;i++){\n"
            "        float theta=phase+float(i)*2.39996323;\n"
            "        vec3 dir=L+pc.opts.x*sqrt((float(i)+.5)/float(taps))*(cos(theta)*T+sin(theta)*B);\n"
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
            "layout(binding=0) uniform sampler2D dep;\n"
            "layout(binding=1) uniform sampler2D norms;\n"
            "\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 sun;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "#define WORLD_MESH floatBitsToUint(pc.opts.zw)\n"
            "#define WORLD_SCENE floatBitsToUint(vec2(pc.eye.w,pc.sun.w))\n"
            "#define WORLD_PROXY_DEPTH\n"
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
            "    if(tr.x==0.)return 1.;\n"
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
            "vec3 fresnel(vec3 f,float vh){\n"
            "    return f+(1.-f)*pow(1.-clamp(vh,0.,1.),5.);\n"
            "}\n"
            "float smithRoot(float c,float a2){return sqrt(c*c*(1.-a2)+a2);}\n"
            "// Visible GGX normals via a spherical cap in stretched view space.\n"
            "// The BRDF / sampling density reduces to Fresnel * G2 / G1(V).\n"
            "vec3 glossyDirection(mat3 basis,vec3 V,float alpha,vec3 f,vec2 xi,out vec3 weight){\n"
            "    vec3 v=transpose(basis)*V;\n"
            "    vec3 s=normalize(vec3(v.xy*alpha,max(v.z,1e-6)));\n"
            "    float z=1.-xi.x*(1.+s.z), phi=6.2831853*xi.y;\n"
            "    vec3 h=s+vec3(sqrt(max(0.,1.-z*z))*vec2(cos(phi),sin(phi)),z);\n"
            "    vec3 H=basis*normalize(vec3(h.xy*alpha,max(h.z,1e-7)));\n"
            "    vec3 D=reflect(-V,H);\n"
            "    float nl=max(dot(basis[2],D),0.),nv=max(v.z,0.),a2=alpha*alpha;\n"
            "    float sv=smithRoot(nv,a2);\n"
            "    weight=fresnel(f,dot(V,H))*(nl*(nv+sv)/max(1e-8,nl*sv+nv*smithRoot(nl,a2)));\n"
            "    return D;\n"
            "}\n"
            "vec3 microfacet(vec3 N,vec3 V,vec3 L,vec3 f,float alpha){\n"
            "    vec3 H=normalize(V+L);\n"
            "    float nv=max(0.,dot(N,V)),nl=max(0.,dot(N,L)),nh=clamp(dot(N,H),0.,1.);\n"
            "    float a2=alpha*alpha,b=(1.-nh*nh)+nh*nh*a2;\n"
            "    float G=.5/max(1e-6,nl*smithRoot(nv,a2)+nv*smithRoot(nl,a2));\n"
            "    return fresnel(f,dot(V,H))*(a2*G/(3.14159265*b*b));\n"
            "}\n"
            "// Sample the subtended cone uniformly. Normalize by its projected\n"
            "// solid angle so a facing diffuse plane keeps the point irradiance.\n"
            "vec3 sphereSample(vec3 axis,float d,float radius,vec2 xi,out float t,out float factor){\n"
            "    float r=min(radius,.99*d);\n"
            "    float s=r/d;\n"
            "    float edge=sqrt(max(0.,1.-s*s));\n"
            "    float cap=s*s/(1.+edge);\n"
            "    float u=xi.x*cap;\n"
            "    float cosine=1.-u,sine=sqrt(u*(2.-u));\n"
            "    float phi=6.2831853*xi.y;\n"
            "    vec3 T=normalize(cross(axis,abs(axis.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "    vec3 D=axis*cosine+sine*(cos(phi)*T+sin(phi)*cross(axis,T));\n"
            "    t=d*cosine-sqrt(max(0.,r*r-d*d*sine*sine));\n"
            "    factor=2./(1.+edge);\n"
            "    return D;\n"
            "}\n"
            "float random01(inout uint state);\n"
            "vec3 localLight(vec3 P,vec3 N,vec3 diffuse,vec3 V,vec3 f,float alpha,float radius,inout uint rng){\n"
            "    vec3 sum=vec3(0);\n"
            "    int count=(int(pc.opts.y)&65535)>>5;\n"
            "    for(int i=0;i<count;i++){\n"
            "        vec4 pt=texelFetch(emitters,ivec2(0,i),0);\n"
            "        if(pt.w<0.){\n"
            "            vec3 hi=texelFetch(emitters,ivec2(1,i),0).xyz;\n"
            "            if(any(lessThan(P,pt.xyz))||any(greaterThan(P,hi)))i=int(-pt.w)-1;\n"
            "            continue;\n"
            "        }\n"
            "        vec3 delta=pt.xyz-P;\n"
            "        float d2=dot(delta,delta);\n"
            "        if(d2>=pt.w*pt.w||d2<.0004||dot(N,delta)<=-radius)continue;\n"
            "        vec4 power=texelFetch(emitters,ivec2(1,i),0);\n"
            "        float d=sqrt(d2),fade=1.-d/pt.w;\n"
            "        vec3 L=delta/d;\n"
            "        float falloff=power.w>0.?min(1.,power.w*power.w/d2):1./d2;\n"
            "        float limit=d,scale=1.;\n"
            "        if(radius>0.){\n"
            "            vec2 xi;\n"
            "            xi.x=random01(rng);xi.y=random01(rng);\n"
            "            L=sphereSample(L,d,radius,xi,limit,scale);\n"
            "        }\n"
            "        float nl=dot(N,L);\n"
            "        if(nl<=0.)continue;\n"
            "        uint id;float dist,visible=1.;\n"
            "        if(limit>.013)trace(P,L,limit-.01,true,id,dist,visible);\n"
            "        falloff*=scale;\n"
            "        vec3 brdf=diffuse/3.14159265;\n"
            "        if(alpha>0.)brdf+=microfacet(N,V,L,f,alpha);\n"
            "        sum+=brdf*power.rgb*(visible*nl*falloff*fade);\n"
            "    }\n"
            "    return sum;\n"
            "}\n"
            WORLD_SKY_GLSL
            "// Balance the diffuse and rectangular sampling densities in solid angle.\n"
            "// The squared heuristic bounds weights even when the surface touches glass.\n"
            "float portalMIS(vec3 P,vec3 D,float density,int count){\n"
            "    if(count==0)return 1.;\n"
            "    float pdf=0.;\n"
            "    for(int i=0;i<count;i++){\n"
            "        vec4 c=texelFetch(clouds,ivec2(0,i),0);\n"
            "        int a=int(c.w);\n"
            "        if(abs(D[a])<1e-6)continue;\n"
            "        float t=(c[a]-P[a])/D[a];\n"
            "        vec3 q=abs(P+D*t-c.xyz);\n"
            "        vec4 h=texelFetch(clouds,ivec2(1,i),0);\n"
            "        if(t>0.&&q.y<h.y&&q[2-a]<h[2-a])pdf+=t*t/(abs(D[a])*h.w);\n"
            "    }\n"
            "    if(pdf<=0.)return 0.;\n"
            "    float d=density*float(count);\n"
            "    return d*d/max(1e-15,d*d+pdf*pdf);\n"
            "}\n"
            "float random01(inout uint state){\n"
            "    state=state*747796405u+2891336453u;\n"
            "    uint word=((state>>((state>>28u)+4u))^state)*277803737u;\n"
            "    return float((word>>22u)^word)*2.3283064e-10;\n"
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
            "// Next-event estimation for triangles whose intrinsic emission was observed.\n"
            "// The static cache supplies the proposal, never the lit scene color.\n"
            "vec3 sampleEmitter(Mesh mesh,Mesh lights,uint count,float total,vec3 P,vec3 N,\n"
            "                   vec3 V,vec3 f,float width,inout uint rng){\n"
            "    float pick=random01(rng)*total;\n"
            "    uint lo=0u,hi=count-1u;\n"
            "    while(lo<hi){\n"
            "        uint mid=(lo+hi)>>1;\n"
            "        if(uintBitsToFloat(lights.v[mid+2u].w)<=pick)lo=mid+1u;\n"
            "        else hi=mid;\n"
            "    }\n"
            "    uvec4 entry=lights.v[lo+2u];\n"
            "    uint i=entry.x;\n"
            "    vec3 a=uintBitsToFloat(mesh.v[i].xyz);\n"
            "    vec3 b=uintBitsToFloat(mesh.v[i+1].xyz)-a,c=uintBitsToFloat(mesh.v[i+2].xyz)-a;\n"
            "    float u=sqrt(random01(rng)),v=random01(rng);\n"
            "    vec3 hit=a+u*(b*(1.-v)+c*v);\n"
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
            "    vec3 E=decodeGlow(mesh.v[i+1].w);\n"
            "    vec4 clip=proxyVP*vec4(hit-pc.eye.xyz,1.);\n"
            "    vec2 st=clip.xy/max(clip.w,1e-6)*vec2(.5,-.5)+.5;\n"
            "    if(clip.w>0.&&all(greaterThan(st,vec2(0)))&&all(lessThan(st,vec2(1)))){\n"
            "        vec4 h=pc.invVP*vec4(clip.xy/clip.w,textureLod(dep,st,0.).r,1.);\n"
            "        if(abs(h.w)>1e-6&&distance(h.xyz/h.w,hit)<.04+.003*clip.w)\n"
            "            E=texelFetch(radiance,ivec2(st*vec2(textureSize(dep,0))),0).rgb;\n"
            "    }\n"
            "    uint id;float dist,visible;\n"
            "    trace(P,L,d-.004,true,id,dist,visible);\n"
            "    // Power heuristic divided by the light density.\n"
            "    return E*brdf*(visible*nl*emitterWeight(pdf,bsdf));\n"
            "}\n"
            "vec3 incoming(vec3 P,vec3 N,vec3 L,int count,vec3 xi,vec3 V,vec3 f,float alpha){\n"
            "    int i=min(count-1,int(xi.z*count));\n"
            "    vec4 c=texelFetch(clouds,ivec2(0,i),0),a=texelFetch(clouds,ivec2(1,i),0);\n"
            "    vec3 delta=c.xyz+a.xyz*(2.*xi.xyx-1.)-P;\n"
            "    float r2=dot(delta,delta);\n"
            "    if(r2<1e-5||delta.y<=0.||dot(N,delta)<=0.)return vec3(0);\n"
            "    vec3 D=delta*inversesqrt(r2);\n"
            "    float inversePdf=abs(D[int(c.w)])*a.w*float(count)/r2;\n"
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
            "    return airLight(D,L)*contribution/(1.+ratio*ratio)*sunlit(P,D);\n"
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
            "    float occlusion=0.;\n"
            "    Mesh mesh=Mesh(floatBitsToUint(pc.opts.zw));\n"
            "    mat4 vp=mat4(texelFetch(weather,ivec2(4,0),0),texelFetch(weather,ivec2(5,0),0),\n"
            "                 texelFetch(weather,ivec2(6,0),0),texelFetch(weather,ivec2(7,0),0));\n"
            "    proxyVP=vp;\n"
            "    float seed=fract(pc.dims.w+52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n"
            "    float daylight=clamp(dot(pc.dims.xyz,vec3(.2126,.7152,.0722))/6.,0.,1.);\n"
            "    vec3 sky=mix(vec3(.006,.009,.018),vec3(.12,.17,.26),daylight);\n"
            "    float replaceSky=texelFetch(weather,ivec2(3,0),0).y;\n"
            "    vec3 environment=mix(vec3(.012,.018,.036),vec3(.46,.64,.92),daylight);\n"
            "    bool isolated=texelFetch(weather,ivec2(3,0),0).z>0.;\n"
            "    int windows=apertures();\n"
            "    bool air=isolated&&texelFetch(weather,ivec2(3,0),0).w>0.;\n"
            "    sky=mix(sky,environment,replaceSky);\n"
            "    int taps=clamp(int(pc.opts.y)&31,1,24);\n"
            "    uint rng=(uint(pixel.y)*65537u+uint(pixel.x))^uint(pc.dims.w*4294967040.);\n"
            "    bool emission=(int(pc.opts.y)&65536)!=0;\n"
            "    bool secondary=(int(pc.opts.y)&2097152)!=0;\n"
            "    uvec4 parts=uvec4(max(vec4(0.),texelFetch(weather,ivec2(1,0),0)));\n"
            "    uvec2 addr=parts.xz|(parts.yw<<16);\n"
            "    Mesh lights=Mesh(addr);\n"
            "    uint lightCount=0u;\n"
            "    float lightPower=0.;\n"
            "    if(emission&&any(notEqual(addr,uvec2(0)))){\n"
            "        lightCount=lights.v[1].y;\n"
            "        lightPower=uintBitsToFloat(lights.v[1].z);\n"
            "    }\n"
            "    bool meshLight=lightCount>0u&&lightPower>0.;\n"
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
            "        taps=glossy;\n"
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
            "        float r=(float(s)+fract(17.37*seed))/float(taps);\n"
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
            "        if(meshLight)sum+=sampleEmitter(mesh,lights,lightCount,lightPower,origin,n,V,f,alpha,lightRng);\n"
            "        if(specular&&dot(D,n)<=0.)continue;\n"
            "        if((windows>0||meshLight)&&specular)density=glossPdf(n,V,D,alpha);\n"
            "        vec3 start=origin;\n"
            "        int bounces=clamp(int(pc.opts.x),1,6);\n"
            "        for(int b=0;b<=bounces;b++){\n"
            "            if(b==bounces){\n"
            "                if(air&&D.y>0.)sum+=throughput*airLight(D,L)*portalMIS(start,D,density,windows)*sunlit(start,D);\n"
            "                if(!isolated&&D.y>0.)sum+=throughput*sky*(.55+.45*D.y)*sunlit(start,D);\n"
            "                break;\n"
            "            }\n"
            "            uint i;float d,unused;\n"
            "            if(!trace(start,D,300.,false,i,d,unused)){\n"
            "                if(air&&D.y>0.){\n"
            "                    sum+=throughput*airLight(D,L)*portalMIS(start,D,density,windows);\n"
            "                }\n"
            "                if(!isolated&&b>0&&D.y>0.)sum+=throughput*sky*(.55+.45*D.y);\n"
            "                if(!isolated&&b==0&&D.y>0.)sum+=replaceSky*environment*(.55+.45*D.y);\n"
            "                break;\n"
            "            }\n"
            "            if(!specular&&b==0)occlusion+=exp(-d*2.5);\n"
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
            "            if(emission&&packed){\n"
            "                uint g=mesh.v[i+1].w;\n"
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
            "                    if(emission)emitted=texelFetch(radiance,q,0).rgb;\n"
            "                    if(secondary){\n"
            "                        vec4 mat=texelFetch(radiance,q,0);\n"
            "                        metal=clamp(emission?mat.a:mat.g,0.,1.);\n"
            "                        rough=clamp(base.a,.045,1.);\n"
            "                        level=texelFetch(norms,q,0).a;\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "            if(meshLight&&packed){\n"
            "                uint lightId=mesh.v[i+2].w>>8;\n"
            "                if(lightId>0u&&lightId<=lightCount){\n"
            "                    uvec4 entry=lights.v[lightId+1u];\n"
            "                    float pdf=lightPdf(entry,lightPower,d*d,abs(dot(hN,D)));\n"
            "                    emitted*=hitWeight(pdf,density);\n"
            "                }\n"
            "            }\n"
            "            sum+=throughput*emitted;\n"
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
            "            if(meshLight&&b+1<bounces)\n"
            "                sum+=throughput*sampleEmitter(mesh,lights,lightCount,lightPower,start,hN,wo,F0,shiny?width:0.,lightRng);\n"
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
            "            if(max(max(throughput.r,throughput.g),throughput.b)<(glossy>0?.0001:.02))break;\n"
            "            vec3 u=normalize(cross(hN,abs(hN.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
            "            float a2=6.283185*fract(53.13*seed+float(b)*.43+float(s)*.61);\n"
            "            float r2=fract(37.19*seed+float(b)*.73+float(s)*.39);\n"
            "            if(windows>0){a2=random01(rng)*6.283185;r2=random01(rng);}\n"
            "            D=hN*sqrt(1.-r2)+sqrt(r2)*(cos(a2)*u+sin(a2)*cross(hN,u));\n"
            "            density=max(dot(hN,D),0.)/3.14159265;\n"
            "        }\n"
            "    }\n"
            "    color=vec4(sum/float(taps),occlusion/float(taps));\n"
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
    if (!strcmp(name, "world_temporal.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(binding=1) uniform sampler2D surface;\n"
            "layout(binding=2) uniform sampler2D previous;\n"
            "layout(binding=3) uniform sampler2D oldSurface;\n"
            "layout(push_constant) uniform Reprojection {mat4 toPrevious;vec4 dims;} pc;\n"
            "vec3 normalOf(vec2 e){\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.)n.xy=(1.-abs(n.yx))*sign(n.xy);\n"
            "    return normalize(n);\n"
            "}\n"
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
            "    vec4 old=vec4(0);\n"
            "    float weight=0.;\n"
            "    for(int i=0;i<4;i++){\n"
            "        ivec2 o=ivec2(i&1,i>>1), c=min(ivec2(q)+o,size-1);\n"
            "        vec4 m=texelFetch(oldSurface,c,0);\n"
            "        float dz=abs(m.w-ndc.z)/max(ndc.z,1e-6);\n"
            "        vec2 w=mix(1.-fract(q),fract(q),vec2(o));\n"
            "        float material=1.-smoothstep(.06,.22,abs(meta.z-m.z));\n"
            "        float a=w.x*w.y*material*smoothstep(.72,.97,dot(N,normalOf(m.xy)))*(1.-smoothstep(.002,.016,dz));\n"
            "        weight+=a;\n"
            "        vec4 prior=texelFetch(previous,c,0);\n"
            "        if(moments){\n"
            "            float mean=dot(Y,prior.rgb);\n"
            "            prior.a+=mean*mean;\n"
            "        }\n"
            "        old+=a*prior;\n"
            "    }\n"
            "    if(weight<.02)return;\n"
            "    vec4 lo=color,hi=color;\n"
            "    for(int i=0;i<4;i++){\n"
            "        ivec2 o=(i&1)==0?ivec2(1,0):ivec2(0,1);\n"
            "        vec4 v=texelFetch(light,clamp(p+(i<2?o:-o),ivec2(0),size-1),0);\n"
            "        lo=min(lo,v);hi=max(hi,v);\n"
            "    }\n"
            "    vec4 extent=(hi-lo)*.25+vec4(.018,.018,.018,.025);\n"
            "    if(moments){\n"
            "        old/=weight;\n"
            "        float center=dot(Y,color.rgb),mu=dot(Y,old.rgb);\n"
            "        float var=max(0.,old.a-mu*mu);\n"
            "        float diff=center-mu;\n"
            "        // A noisy history needs a wider clip box. Accelerate convergence\n"
            "        // after disocclusion and reduce lag when the lighting really changes.\n"
            "        float sigma=sqrt(var);\n"
            "        float cv=sigma/max(.0001,mu);\n"
            "        float range=dot(Y,hi.rgb-lo.rgb);\n"
            "        float change=smoothstep(.12,1.,max(0.,abs(diff)-3.*sigma-range)/max(.001,max(center,mu)));\n"
            "        float w=mix(-pc.dims.w,.965,smoothstep(.08,.55,cv));\n"
            "        w*=min(1.,weight*1.6)*(1.-.6*change);\n"
            "        vec3 span=extent.rgb+vec3(2.*sigma);\n"
            "        color.rgb=mix(color.rgb,clamp(old.rgb,lo.rgb-span,hi.rgb+span),w);\n"
            "        color.a=min(65000.,w*(var+(1.-w)*diff*diff));\n"
            "    }else color=mix(color,clamp(old/weight,lo-extent,hi+extent),pc.dims.w*min(1.,weight*1.6));\n"
            "}\n";
    }
    if (!strcmp(name, "world_filter.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(binding=1) uniform sampler2D surface;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 prm;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "vec3 normalOf(vec2 e){\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.)n.xy=(1.-abs(n.yx))*sign(n.xy);\n"
            "    return normalize(n);\n"
            "}\n"
            "void main(){\n"
            "    ivec2 c=ivec2(gl_FragCoord.xy), hi=textureSize(light,0)-1;\n"
            "    vec4 center=texelFetch(surface,c,0);\n"
            "    if(center.w<=0.){color=vec4(0);return;}\n"
            "    vec3 N=normalOf(center.xy);\n"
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
    if (!strcmp(name, "world_emission.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D aux;\n"
            "layout(binding=1) uniform usampler2D stencilTex;\n"
            "layout(binding=2) uniform sampler2D materialTex;\n"
            "layout(location=0) out vec4 radiance;\n"
            "void main(){\n"
            "    ivec2 p=ivec2(gl_FragCoord.xy);\n"
            "    uint tag=texelFetch(stencilTex,p,0).r;\n"
            "    radiance=vec4(tag==1u?max(texelFetch(aux,p,0).rgb,vec3(0)):vec3(0),texelFetch(materialTex,p,0).g);\n"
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
            "layout(push_constant) uniform Exposure {vec4 source;vec4 direction;} pc;\n"
            "layout(location=0) out float ev;\n"
            "void main(){\n"
            "    vec3 Y=vec3(.2126,.7152,.0722);\n"
            "    float sum=0.,count=0.;\n"
            "    ivec2 size=textureSize(light,0);\n"
            "    for(int y=0;y<18;y++)for(int x=0;x<32;x++){\n"
            "        ivec2 p=ivec2((vec2(x,y)+.5)*vec2(size)/vec2(32,18));\n"
            "        vec4 m=texelFetch(surface,p,0);\n"
            "        if(m.w<=0.)continue;\n"
            "        vec3 n=vec3(m.xy,1.-abs(m.x)-abs(m.y));\n"
            "        if(n.z<0.)n.xy=(1.-abs(n.yx))*sign(n.xy);\n"
            "        float nl=max(0.,dot(normalize(n),pc.direction.xyz));\n"
            "        ivec2 dims=textureSize(visibility,0);\n"
            "        ivec2 s=all(equal(size,dims))?p:min(2*p+1,dims-1);\n"
            "        vec3 direct=pc.source.rgb*(texelFetch(visibility,s,0).r*nl/3.14159265);\n"
            "        vec3 rho=texelFetch(albedo,all(equal(size,textureSize(albedo,0)))?p:min(2*p+1,textureSize(albedo,0)-1),0).rgb;\n"
            "        vec4 mask=texelFetch(visibility,p,0);\n"
            "        float l=dot(Y,rho*(direct+texelFetch(light,p,0).rgb)+(pc.direction.w>0.?mask.gba:vec3(0)));\n"
            "        sum+=log2(max(l,1e-6));count+=1.;\n"
            "    }\n"
            "    ev=count>0.?clamp(log2(.18)-sum/count,0.,13.):0.;\n"
            "    if(pc.source.w>0.)ev=mix(texelFetch(previous,ivec2(0),0).r,ev,.06);\n"
            "}\n";
    }
    if (!strcmp(name, "world_apply.frag")) {
        *stage = STAGE_FRAGMENT;
        return
            "#version 460\n"
            "layout(binding=0) uniform sampler2D light;\n"
            "layout(binding=1) uniform sampler2D dep;\n"
            "layout(binding=2) uniform sampler2D albedo;\n"
            "layout(binding=3) uniform sampler2D normals;\n"
            "layout(binding=4) uniform sampler2D surface;\n"
            "layout(binding=5) uniform sampler2D lightingOrMaterial;\n"
            "layout(binding=6) uniform sampler2D visibility;\n"
            "layout(binding=7) uniform sampler2D meter;\n"
            "layout(push_constant) uniform Params {mat4 invVP;vec4 eye;vec4 prm;vec4 dims;vec4 opts;} pc;\n"
            "layout(location=0) out vec4 color;\n"
            "vec3 normalOf(vec2 e){\n"
            "    vec3 n=vec3(e,1.-abs(e.x)-abs(e.y));\n"
            "    if(n.z<0.)n.xy=(1.-abs(n.yx))*sign(n.xy);\n"
            "    return normalize(n);\n"
            "}\n"
            "void main(){\n"
            "    ivec2 full=textureSize(dep,0);\n"
            "    ivec2 p=clamp(ivec2(gl_FragCoord.xy*vec2(full)/pc.dims.zw),ivec2(0),full-1);\n"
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
            "        if(pc.opts.w>0.&&pc.eye.w>1.)reflected+=w*texelFetch(visibility,q,0).gba;\n"
            "        sum+=w*texelFetch(light,q,0);\n"
            "        weight+=w;\n"
            "    }\n"
            "    vec4 gi=sum/max(weight,.035);\n"
            "    if(pc.opts.w>0.){\n"
            "        vec3 L=normalize(pc.prm.xyz);\n"
            "        float v=all(equal(textureSize(visibility,0),full))?texelFetch(visibility,p,0).r:textureLod(visibility,(vec2(p)+.5)/vec2(full),0.).r;\n"
            "        float nl=max(dot(N,L),0.);\n"
            "        vec3 diffuse=rho, spec=vec3(0);\n"
            "        if(pc.eye.w>0.){\n"
            "            float metal=clamp(texelFetch(lightingOrMaterial,p,0).g,0.,1.);\n"
            "            float rough=clamp(texelFetch(albedo,p,0).a,.045,1.);\n"
            "            vec3 F0=mix(vec3(.04*texelFetch(normals,p,0).a),rho,metal);\n"
            "            diffuse=rho*(1.-metal)*(1.-F0);\n"
            "            vec2 uv=(vec2(p)+.5)/vec2(full);\n"
            "            vec4 h=pc.invVP*vec4((uv*2.-1.)*vec2(1,-1),z,1.);\n"
            "            vec3 V=normalize(vec3(pc.prm.w,pc.dims.xy)*h.w-h.xyz);\n"
            "            float nv=dot(N,V);\n"
            "            if(nv>0.&&nl>0.){\n"
            "                vec3 H=normalize(V+L);\n"
            "                float nh=clamp(dot(N,H),0.,1.),vh=clamp(dot(V,H),0.,1.);\n"
            "                float a2=rough*rough*rough*rough;\n"
            "                float d=(1.-nh*nh)+nh*nh*a2;\n"
            "                float D=a2/(3.14159265*d*d);\n"
            "                float G=.5/max(1e-6,nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2));\n"
            "                spec=(F0+(1.-F0)*pow(1.-vh,5.))*D*G;\n"
            "            }\n"
            "        }\n"
            "        vec3 direct=(diffuse/3.14159265+spec)*pc.eye.rgb*(nl*v);\n"
            "        vec3 indirect=diffuse*gi.rgb+reflected/max(weight,.035);\n"
            "        if(pc.opts.z<0.){\n"
            "            vec3 Y=vec3(.2126,.7152,.0722);\n"
            "            color=vec4(dot(indirect,Y)/max(dot(direct+indirect,Y),1e-6),0.,1.,1.);return;\n"
            "        }\n"
            "        vec3 rgb=pc.opts.z==1.?indirect:pc.opts.z==2.?direct:direct+indirect;\n"
            "        if(pc.opts.w==.5){\n"
            "            rgb*=exp2(texelFetch(meter,ivec2(0),0).r);\n"
            "            rgb/=1.+dot(rgb,vec3(.2126,.7152,.0722));\n"
            "        }else if(pc.opts.w==.25)rgb+=texelFetch(meter,p,0).rgb;else rgb*=pc.opts.w;\n"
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
            "            float amount=pc.cfg.z*max(foliage,.82*land);\n"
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
            "    result=vec4(mix(raw.rgb,clamp(col,0.0,1.0),pc.cfg.x*fade),raw.a);\n"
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
                // (at most 160 of the picture's pixels - 80 of the AO's texels when it was half size: a close-up - a cutscene's PokÃƒÆ’Ã‚Â©mon a metre or two away - put the 1.5 m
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
    static struct { char name[32]; VkShaderModule m; } cache[64];
    static int n;
    for (int i = 0; i < n; i++) if (!strcmp(cache[i].name, name)) return cache[i].m;
    int stage = 0;
    const char *src = builtin_src(name, &stage);
    if (!src) FATAL("no built-in shader %s\n", name);
    VkShaderModule m = vk_compile_glsl(src, stage, name);
    if (!m) FATAL("built-in shader %s failed to compile\n", name);
    if (n < 64) { snprintf(cache[n].name, sizeof cache[n].name, "%s", name); cache[n++].m = m; }
    return m;
}
