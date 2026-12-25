#include "grass.h"
#include <stdlib.h>
#include <string.h>

bool grass_arrays(uint64_t a, uint64_t b) {
    return a == 0xe3b9a7d8c0d56651ull && b == 0x846e2c9fe7f6e315ull;
}

// The terrain exports UVs at location 0 and world position at 1. Supply the
// projection of a one-metre vertical displacement from the same camera, so the
// geometry stage requires no extra descriptors, push constants or bindings.
static const char vertex_tail[] =
    "layout(std140,set=0,binding=18) uniform Lawn { vec4 lawnParams; };\n"
    "layout(location=2) out vec4 grassUp;\n"
    "void main(){ shellOriginal(); grassUp = uintBitsToFloat(cb5[1])*lawnParams.z; }\n";

const char *grass_geometry(void) {
    return
        "#version 460\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices=57) out;\n"
        "layout(location=0) in vec4 uvIn[];\n"
        "layout(location=1) in vec4 worldIn[];\n"
        "layout(location=2) in vec4 upIn[];\n"
        "layout(location=0) out vec4 uvOut;\n"
        "layout(location=1) out vec4 worldOut;\n"
        "layout(location=2) out float layer;\n"
        "invariant gl_Position;\n"
        "void main(){\n"
        "  float z=min(gl_in[0].gl_Position.w,min(gl_in[1].gl_Position.w,gl_in[2].gl_Position.w));\n"
        "  float farZ=max(gl_in[0].gl_Position.w,max(gl_in[1].gl_Position.w,gl_in[2].gl_Position.w));\n"
        "  int count=(z<16.0 && farZ>2.5 && dot(upIn[0],upIn[0])>0.0)?18:0;\n"
        "  for(int j=0;j<=count;j++){\n"
        "    float t=float(j)/18.0;\n"
        "    for(int i=0;i<3;i++){\n"
        "      vec4 p=gl_in[i].gl_Position;\n"
        "      float fade=smoothstep(2.5,4.0,p.w)*(1.0-smoothstep(7.0,16.0,p.w));\n"
        "      gl_Position=p+upIn[i]*(0.018*t*fade);\n"
        "      uvOut=uvIn[i]; worldOut=worldIn[i]; layer=t; EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "  }\n"
        "}\n";
}

// Stable, slightly curved tufts in world space. Keep the ground underneath.
// A conservative green mask avoids projecting grass over the dirt track.
static const char fragment_tail[] =
    "layout(location=2) in float grassLayer;\n"
    "vec2 grassRandom(vec2 p){\n"
    "  vec3 q=fract(p.xyx*vec3(.1031,.1030,.0973));\n"
    "  q+=dot(q,q.yzx+33.33); return fract((q.xx+q.yz)*q.zy);\n"
    "}\n"
    "void main(){\n"
    "  shellOriginal();\n"
    "  float t=grassLayer;\n"
    "  float green=c1.g-max(c1.r,c1.b);\n"
    "  float weight=smoothstep(.035,.085,green)*smoothstep(2.5,4.0,1.0/gl_FragCoord.w)*(1.0-smoothstep(7.0,16.0,1.0/gl_FragCoord.w));\n"
    "  if(t>0.0){\n"
    "    if(weight<.02) discard;\n"
    "    vec2 p=v1.xz;\n"
    "    vec2 bend=vec2(.28+.22*sin(p.y*8.0),.32*cos(p.x*6.0));\n"
    "    vec2 q=mat2(.8,.6,-.6,.8)*p*44.0+bend*t*t;\n"
    "    vec2 rnd=grassRandom(floor(q));\n"
    "    vec2 delta=fract(q)-.5-(rnd-.5)*.4;\n"
    "    float height=.45+.65*rnd.y;\n"
    "    float width=(.41-.30*t)*weight;\n"
    "    if(t>height || dot(delta,delta)>width*width) discard;\n"
    "    c1.rgb*=mix(vec3(.64,.74,.56),vec3(1.65,1.48,.93),t)*(.88+.25*rnd.x);\n"
    "  }\n"
    "}\n";

char *shell_wrap(const char *source, const char *tail) {
    const char *entry = strstr(source, "void main()");
    if (!entry || strstr(entry + 1, "void main()") || strstr(source, "shellOriginal")) return NULL;
    size_t n = (size_t)(entry - source);
    char *result = malloc(strlen(source) + strlen(tail) + 32);
    if (!result) return NULL;
    memcpy(result, source, n);
    strcpy(result + n, "void shellOriginal()");
    strcat(result, entry + strlen("void main()"));
    strcat(result, "\n");
    strcat(result, tail);
    return result;
}

bool grass_sources(uint64_t hash, uint32_t outputs, const char *vert, const char *frag,
                   char **out_vert, char **out_frag) {
    *out_vert = *out_frag = NULL;
    if ((hash != 0x36be4e67b917a52eull && hash != 0x950f4f0e19af878eull) || outputs != 3 ||
        !vert || !frag || strstr(vert, "binding = 18") || !strstr(vert, "out vec4 v1;") || !strstr(vert, "cb5[1][3]") ||
        !strstr(frag, "in vec4 v1;") || !strstr(frag, "out vec4 c1;") ||
        !strstr(frag, "uniform sampler2DArray t4;") || strstr(frag, "early_fragment_tests")) return false;
    char *v = shell_wrap(vert, vertex_tail), *f = shell_wrap(frag, fragment_tail);
    if (!v || !f) { free(v); free(f); return false; }
    *out_vert = v;
    *out_frag = f;
    return true;
}
