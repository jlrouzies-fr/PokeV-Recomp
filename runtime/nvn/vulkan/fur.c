#include "fur.h"
#include "grass.h"
#include <stdlib.h>
#include <string.h>

// The same body shader also covers bare skin, scales and hard surfaces.
// Only positively identified coat textures may extrude.
float fur_length(uint64_t albedo) {
    switch (albedo) {
        case 0xb95d31d14bc77cedull:
        case 0x1c4f055c3eee4d8dull: return .0025f;
        case 0xc0fcccc9c9758f9cull:
        case 0x1d1b7b014383264eull: return .0012f;
        default: return 0;
    }
}

// Use the otherwise unused vertex scale row to carry coat length per draw.
// Project the skinned world normal with w=0 so translation cancels.
static const char vertex[] =
    "layout(std140,set=0,binding=18) uniform Coat { vec4 coatParams; };\n"
    "layout(location=1) out vec4 offsetClip;\n"
    "void main(){\n"
    "  shellOriginal();\n"
    "  vec3 view=vec3(uintBitsToFloat(cb5[4][2]),uintBitsToFloat(cb5[5][2]),uintBitsToFloat(cb5[6][2]));\n"
    "  v2.w=clamp(1.0-abs(dot(v2.xyz,view)),0.0,1.0);\n"
    "  vec3 n=v2.xyz*coatParams.z;\n"
    "  offsetClip=uintBitsToFloat(cb5[0])*n.x+uintBitsToFloat(cb5[1])*n.y+uintBitsToFloat(cb5[2])*n.z;\n"
    "}\n";

const char *fur_geometry(void) {
    return
        "#version 460\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip,max_vertices=33) out;\n"
        "layout(location=0) in vec4 uv[];\n"
        "layout(location=1) in vec4 disp[];\n"
        "layout(location=2) in vec4 norm[];\n"
        "layout(location=3) in vec4 tangentIn[];\n"
        "layout(location=0) out vec4 uvOut;\n"
        "layout(location=1) out float coat;\n"
        "layout(location=2) out vec4 normalOut;\n"
        "layout(location=3) out vec4 tangentOut;\n"
        "invariant gl_Position;\n"
        "void main(){\n"
        "  float z=min(gl_in[0].gl_Position.w,min(gl_in[1].gl_Position.w,gl_in[2].gl_Position.w));\n"
        "  int count=z<10.0 && dot(disp[0],disp[0])>0.0?10:0;\n"
        "  for(int j=0;j<=count;j++){\n"
        "    float t=float(j)*.1;\n"
        "    for(int i=0;i<3;i++){\n"
        "      vec4 p=gl_in[i].gl_Position;\n"
        "      gl_Position=p+disp[i]*(t*smoothstep(2.0,3.5,p.w)*(1.0-smoothstep(5.0,10.0,p.w)));\n"
        "      uvOut=uv[i]; normalOut=norm[i]; tangentOut=tangentIn[i]; coat=t; EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "  }\n"
        "}\n";
}

// Anchor each strand in the animated mesh's UVs. Keep material outputs
// intact apart from diffuse fiber shading. The original surface stays solid.
static const char fragment[] =
    "layout(location=1) in float coatLayer;\n"
    "void main(){\n"
    "  shellOriginal();\n"
    "  if(coatLayer>0.0){\n"
    "    if(gl_FragCoord.w>=0.5 || c1.b>1.3*c1.r || c1.r>1.25*c1.g) discard;\n"
    "    if(c1.r>c1.b*2.0 && c1.g>c1.b*1.6 && c1.r>c1.g) discard;\n"
    "    float t=coatLayer;\n"
    "    vec2 p=v0.xy*182.0;\n"
    "    vec2 q=p+t*t*vec2(.3*sin(.07*p.y),.65);\n"
    "    uvec2 cell=uvec2(ivec2(floor(q)));\n"
    "    uint h=cell.x*1597334677u+cell.y*3812015801u;\n"
    "    h=(h^(h>>16))*2246822519u; h^=h>>13;\n"
    "    vec2 d=fract(q)-.5-(vec2(h&255u,(h>>8)&255u)/255.0-.5)*.62;\n"
    "    float seed=float(h>>16)/65535.0;\n"
    "    float width=(.51-.39*t)*smoothstep(2.0,3.5,1.0/gl_FragCoord.w)*(1.0-smoothstep(5.0,10.0,1.0/gl_FragCoord.w));\n"
    "    if(t>.48+.58*seed || dot(d,d)>width*width) discard;\n"
    "    c1.rgb*=mix(vec3(.83,.82,.8),vec3(1.12,1.09,1.04),t)*(.97+.06*seed)*(1.0+.24*v2.w*v2.w);\n"
    "  }\n"
    "}\n";

bool fur_sources(uint32_t outputs, const char *vert, const char *frag, char **vs, char **fs) {
    *vs = *fs = NULL;
    if (outputs != 13 || !vert || !frag || !strstr(vert, "out vec4 v2;") ||
        !strstr(vert, "out vec4 v3;") || !strstr(vert, "cb5[6][2]") ||
        strstr(vert, "binding = 18") || strstr(frag, "v2[3]") || !strstr(frag, "in vec4 v2;") || !strstr(frag, "in vec4 v0;") ||
        !strstr(frag, "out vec4 c1;") || !strstr(frag, "uniform sampler2D t4;") ||
        strstr(frag, "early_fragment_tests")) return false;
    char *v = shell_wrap(vert, vertex), *f = shell_wrap(frag, fragment);
    if (!v || !f) { free(v); free(f); return false; }
    *vs = v;
    *fs = f;
    return true;
}
