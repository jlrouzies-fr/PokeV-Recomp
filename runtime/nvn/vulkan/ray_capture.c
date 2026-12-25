#include "ray_capture.h"
#include "grass.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Trees and pots share shaders with alpha-tested foliage. Only capture
// known solid materials (albedo in texture slot two) on these passes.
bool ray_mixed_pass(uint64_t hash) {
    return hash == 0x985783b0d6337f30ull || hash == 0x730dd5d8c2c19466ull;
}

bool ray_solid_material(uint64_t albedo) {
    switch (albedo) {
        case 0xd0dd9aef80fda81bull:  // trunks and exposed roots
        case 0x0b3e768de153165bull:
        case 0x1d03a43bd8bd857aull:
        case 0x3e8bd6d09d8fc017ull:
        case 0x3fa45904347153f0ull:
        case 0x51cb54a7a797cb2aull:
        case 0x59911e9fd62f1580ull:
        case 0x6bba64f1a08dc1e2ull:
        case 0x94b90385dd421812ull:
        case 0x9eef97b402f931c7ull:
        case 0xd975d1e5d817db59ull:
        case 0x2232bd5b0b0f1663ull:  // pots and soil
        case 0x44ffac480fa298ecull:
        case 0x66ce3856bae2315aull:
        case 0xd154cc236267ed87ull:
        case 0xc353d0212cb26563ull:
            return true;
        default: return false;
    }
}

int ray_capture_slots(uint64_t hash, uint32_t outputs) {
    if (outputs == 15) {
        if (ray_mixed_pass(hash)) return 4;
        switch (hash) {
            case 0x5621b8bfd60c963eull:  // walls, roofs
            case 0xee7d179038ce407dull:  // doors, fences, lamps
            case 0xc379d7e56be71f36ull:  // paving, curbs, steps
            case 0x9be7c13124892d4full:  // exterior stonework
                return 4;
        }
    }
    if (hash == 0x8417f840e720289cull && outputs == 63) return 6;
    return 0;
}

// A vertex scale row is zero in z unless this draw is part of the selected frame.
static const char vertex_tail[] =
    "layout(std140,set=0,binding=18) uniform RayRow { vec4 rayRow; };\n"
    "layout(location=6) out vec4 rayWorld;\n"
    "layout(location=7) flat out uint rayEnabled;\n"
    "void main(){\n"
    "  shellOriginal();\n"
    "  rayEnabled=uint(rayRow.z>0.0); rayWorld=vec4(0);\n"
    "  if(rayEnabled!=0u){\n"
    "    mat4 vp=mat4(uintBitsToFloat(cb5[0]),uintBitsToFloat(cb5[1]),uintBitsToFloat(cb5[2]),uintBitsToFloat(cb5[3]));\n"
    "    rayWorld=inverse(vp)*gl_Position;\n"
    "  }\n"
    "}\n";

char *ray_capture_vertex(const char *source, int slots) {
    if (!source || (slots != 4 && slots != 6) || !strstr(source, "uvec4 cb5[16]") ||
        strstr(source, "binding = 18") || strstr(source, "gl_ClipDistance") || strstr(source, "gl_Layer")) return NULL;
    for (int i = 0; i < slots; ++i) {
        char decl[64];
        snprintf(decl, sizeof decl, "layout(location = %d) out vec4 v%d;", i, i);
        if (!strstr(source, decl)) return NULL;
    }
    return shell_wrap(source, vertex_tail);
}

// The counter counts attempted writes. Consumers must clamp it to capacity.
// Exclude degenerate geometry and nonfinite positions before the AS build.
static const char geometry[] =
    "#version 460\n"
    "#define SLOTS %d\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip,max_vertices=3) out;\n"
    "layout(set=0,binding=23,std430) buffer Triangles { uint count; uint capacity; vec4 v[]; } dst;\n"
    "layout(location=6) in vec4 world[];\n"
    "layout(location=7) flat in uint enabledIn[];\n"
    "layout(location=0) in vec4 a0[]; layout(location=0) out vec4 b0;\n"
    "layout(location=1) in vec4 a1[]; layout(location=1) out vec4 b1;\n"
    "layout(location=2) in vec4 a2[]; layout(location=2) out vec4 b2;\n"
    "layout(location=3) in vec4 a3[]; layout(location=3) out vec4 b3;\n"
    "#if SLOTS == 6\n"
    "layout(location=4) in vec4 a4[]; layout(location=4) out vec4 b4;\n"
    "layout(location=5) in vec4 a5[]; layout(location=5) out vec4 b5;\n"
    "#endif\n"
    "invariant gl_Position;\n"
    "void recordTriangle(){\n"
    "  if(enabledIn[0]==0u) return;\n"
    "  vec3 z=vec3(gl_in[0].gl_Position.w,gl_in[1].gl_Position.w,gl_in[2].gl_Position.w);\n"
    "  if(all(greaterThan(z,vec3(42))) || all(lessThan(z,vec3(-4)))) return;\n"
    "  vec3 p[3];\n"
    "  for(int i=0;i<3;i++){\n"
    "    p[i]=world[i].xyz/world[i].w;\n"
    "    if(!all(lessThan(abs(p[i]),vec3(100000.0)))) return;\n"
    "  }\n"
    "  vec3 n=cross(p[1]-p[0],p[2]-p[0]);\n"
    "  if(dot(n,n)<1e-14) return;\n"
    "  uint first=atomicAdd(dst.count,1u);\n"
    "  if(first<dst.capacity) for(uint i=0;i<3;i++) dst.v[first*3+i]=vec4(p[i],1);\n"
    "}\n"
    "void main(){\n"
    "  recordTriangle();\n"
    "  for(int i=0;i<3;i++){\n"
    "    gl_Position=gl_in[i].gl_Position;\n"
    "    b0=a0[i]; b1=a1[i]; b2=a2[i]; b3=a3[i];\n"
    "#if SLOTS == 6\n"
    "    b4=a4[i]; b5=a5[i];\n"
    "#endif\n"
    "    EmitVertex();\n"
    "  }\n"
    "  EndPrimitive();\n"
    "}\n";

char *ray_capture_geometry(int slots) {
    if (slots != 4 && slots != 6) return NULL;
    char *result = malloc(sizeof geometry);
    if (result) snprintf(result, sizeof geometry, geometry, slots);
    return result;
}
