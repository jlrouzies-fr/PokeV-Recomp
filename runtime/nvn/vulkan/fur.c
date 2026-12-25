#include "fur.h"
#include "grass.h"
#include <stdlib.h>
#include <string.h>

// The same body shader also covers bare skin, scales and hard surfaces.
// Only positively identified coat textures may extrude.
int starter_material(uint64_t albedo) {
    switch (albedo) {
        case 0xb95d31d14bc77cedull: return 1; // cat head
        case 0x1c4f055c3eee4d8dull: return 2;
        case 0xc0fcccc9c9758f9cull: return 3; // duck head
        case 0x1d1b7b014383264eull: return 4;
        case 0xd7d245ce0c26b2deull: return 5; // reptile body
        case 0xe736118c39902ba2ull: return 6;
        default: return 0;
    }
}

float fur_length(uint64_t albedo) {
    const float lengths[] = {0, .0035f, .0055f, .0017f, .0026f, 0, 0};
    return lengths[starter_material(albedo)];
}

// Use the otherwise unused vertex scale row to carry coat length per draw.
// Project the skinned world normal with w=0 so translation cancels.
static const char vertex[] =
    "layout(std140,set=0,binding=18) uniform Coat { vec4 coatParams; };\n"
    "layout(location=1) out vec4 offsetClip;\n"
    "layout(location=4) flat out float speciesPart;\n"
    "void main(){\n"
    "  speciesPart=coatParams.w;\n"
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
        "layout(location=4) flat in float parts[];\n"
        "layout(location=4) flat out float part;\n"
        "invariant gl_Position;\n"
        "void main(){\n"
        "  float z=min(gl_in[0].gl_Position.w,min(gl_in[1].gl_Position.w,gl_in[2].gl_Position.w));\n"
        "  int count=z<10.0 && dot(disp[0],disp[0])>0.0?10:0;\n"
        "  for(int j=0;j<=count;j++){\n"
        "    float t=float(j)*.1;\n"
        "    for(int i=0;i<3;i++){\n"
        "      vec4 p=gl_in[i].gl_Position;\n"
        "      gl_Position=p+disp[i]*(t*smoothstep(0.1,0.5,p.w)*(1.0-smoothstep(5.0,10.0,p.w)));\n"
        "      part=parts[0]; uvOut=uv[i]; normalOut=norm[i]; tangentOut=tangentIn[i]; coat=t; EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "  }\n"
        "}\n";
}

// Anchor each strand in the animated mesh's UVs. Keep material outputs
// intact apart from diffuse fiber shading. The original surface stays solid.
static const char fragment[] =
    "layout(location=1) in float coatLayer;\n"
    "layout(location=4) flat in float part;\n"
    "float strandNoise(vec2 uv){\n"
    "    vec2 f=fract(uv);\n"
    "    f=f*f*(3.-2.*f);\n"
    "    uvec2 cell=uvec2(ivec2(floor(uv)));\n"
    "    uvec4 h=cell.x*1597334677u+cell.y*3812015801u+uvec4(0u,1597334677u,3812015801u,1114383182u);\n"
    "    h=(h^(h>>16))*2246822519u; h^=h>>13;\n"
    "    vec4 n=vec4(h>>16)/65535.;\n"
    "    return (mix(mix(n.x,n.y,f.x),mix(n.z,n.w,f.x),f.y)-.5)\n"
    "          *(1.-smoothstep(.42,1.35,fwidth(uv.x)));\n"
    "}\n"
    "void main(){\n"
    "  shellOriginal();\n"
    "  if(part<0.5) return;\n"
    "  float t=coatLayer;\n"
    "  float rim=v2.w*v2.w;\n"
    "  vec3 a=c1.rgb;\n"
    "  if(part>4.5 && part<8.){\n"
    "    // Leave mouth, claws, teeth, belly and yellow markings alone.\n"
    "    float skin=smoothstep(.15,.38,a.r-a.g)*smoothstep(.0,.025,a.g-a.b)*(1.-smoothstep(.14,.28,a.g));\n"
    "    if(part>5.5) skin*=smoothstep(.21,.26,abs(fract(v0.x)-.5));\n"
    "    c1.rgb=mix(a,a*vec3(1.12,.84,.74)+rim*vec3(.16,.049,.012),skin);\n"
    "    return;\n"
    "  }\n"
    "  // A positive part above 8 selects the optional close-up coat on these four draws only.\n"
    "  bool groom=part>8.;\n"
    "  float piece=groom ? part-8. : part;\n"
    "  bool cat=piece<2.5;\n"
    "  float distanceFade=1.-smoothstep(5.,10.,1./gl_FragCoord.w);\n"
    "  float nearWeight=groom ? 1.-smoothstep(2.5,5.,1./gl_FragCoord.w) : 0.;\n"
    "  float fiber=0.;\n"
    "  if(nearWeight>0.){\n"
    "    // Filter elongated noise in the animated UVs before any shell discard.\n"
    "    vec2 uv=v0.xy*(cat ? vec2(430.,65.) : vec2(315.,69.));\n"
    "    float flow=sin(uv.y*.39+uv.x*.026)+.6*sin(uv.y*.77-uv.x*.053);\n"
    "    uv.x+=flow;\n"
    "    fiber=strandNoise(uv)*.74+strandNoise(uv*vec2(1.63,1.33)+vec2(-flow*2.7,1.))*.61;\n"
    "    float sky=clamp(v2.y*.5+.5,0.,1.);\n"
    "    float edge=smoothstep(.04,.94,rim);\n"
    "    if(!cat && t==0.){\n"
    "      // Blue crest and warm bill stay smooth. Keep the white crest marking.\n"
    "      float blue=smoothstep(.06,.32,a.b-a.r);\n"
    "      float bill=smoothstep(.08,.38,a.r-a.b)*smoothstep(.09,.28,a.g);\n"
    "      float band=exp(-65.*(sky-.76)*(sky-.76));\n"
    "      vec3 crest=a*vec3(.44,.67,1.02)*(.56+.52*sky+fiber*.45)\n"
    "                 +vec3(.10,.19,.28)*(band*.55+edge);\n"
    "      vec3 beak=a*vec3(1.05,.64,.40)+vec3(.18,.12,.065)*(edge+band*.33);\n"
    "      c1.rgb=mix(mix(a,crest,blue*nearWeight),beak,bill*nearWeight);\n"
    "      a=c1.rgb;\n"
    "    }\n"
    "  }\n"
    "  float coverage=cat ? smoothstep(.015,.09,a.g-max(a.b,a.r)) :\n"
    "    (1.-smoothstep(.055,.20,max(a.r,max(a.g,a.b))-min(a.r,min(a.g,a.b))))*smoothstep(.24,.57,a.r);\n"
    "  if(nearWeight>0.){\n"
    "    float sky=clamp(v2.y*.5+.5,0.,1.);\n"
    "    vec3 tint=cat ? vec3(.73,1.055,.90) : vec3(.89,.98,1.14);\n"
    "    vec3 root=mix(vec3(.54,.64,.78),vec3(1.09,1.06,1.),sky);\n"
    "    vec3 glint=cat ? vec3(.60,.84,.43) : vec3(.77,.86,1.);\n"
    "    vec3 coat=a*tint*root*(.93+fiber*(cat ? .91 : 1.16));\n"
    "    coat+=glint*rim*(.28+.26*sky)*(.85+fiber*.55);\n"
    "    a=mix(a,coat,coverage*nearWeight);\n"
    "  }\n"
    "  float density=coverage*distanceFade;\n"
    "  if(t==0.){\n"
    "    c1.rgb=mix(a,a*(cat ? vec3(.80,.89,.77) : vec3(.88,.9,.95))+\n"
    "               rim*(cat ? vec3(.13,.16,.065) : vec3(.16,.15,.13)),density);\n"
    "    return;\n"
    "  }\n"
    "  if(density<.1) discard;\n"
    "  // Bend neighboring fibers together, then taper each tip independently.\n"
    "  vec2 p=v0.xy*(cat ? vec2(285.,230.) : vec2(320.,200.));\n"
    "  float bend=.5*sin(p.y*.14+p.x*.08)+.28*sin(p.x*.31);\n"
    "  vec2 q=p+t*(1.+t)*vec2(bend,cat ? .63 : .89);\n"
    "  uvec2 cell=uvec2(ivec2(floor(q)));\n"
    "  uint h=cell.x*1597334677u+cell.y*3812015801u;\n"
    "  h=(h^(h>>16))*2246822519u; h^=h>>13;\n"
    "  vec2 d=fract(q)-.5-(vec2(h&255u,(h>>8)&255u)/255.0-.5)*.62;\n"
    "  float seed=float(h>>16)/65535.0;\n"
    "  d.x-=d.y*bend*.45;\n"
    "  d.y*=cat ? .78 : .58;\n"
    "  float width=(.42-.35*t)*density;\n"
    "  if(t>(.36+.7*seed)*density || dot(d,d)>width*width) discard;\n"
    "  c1.rgb=a*mix(vec3(.74,.78,.72),vec3(1.21,1.14,1.03),t)*(.89+.22*seed)\n"
    "        +rim*vec3(.16,.15,.10)*(.5+t);\n"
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

bool starter_eye(uint64_t iris, uint64_t base) {
    return base == 0xf29f6d2685ac05b6ull &&
           (iris == 0xfcd8834cadb6ad2aull || iris == 0xfec5dd10749cd7ecull ||
            iris == 0xff1075a4551d5f25ull);
}

// Reuse the game's animated iris normal sample so the glint moves with the
// pupil. This shader doesn't consume viewport offsets in scale row zero.
char *starter_eye_source(const char *frag) {
    if (!frag || !strstr(frag, "uniform sampler2D t0;") ||
        !strstr(frag, "vec4 rscale[65]") || strstr(frag, "rscale[0]") ||
        !strstr(frag, "out vec4 c1;") || !strstr(frag, "in vec4 v2;")) return NULL;
    const char *entry = strstr(frag, "void main()");
    const char *sample = strstr(frag, "texture(t0,");
    if (!entry || !sample || sample < entry || strstr(sample+1, "texture(t0,")) return NULL;
    const char prefix[] =
        "vec2 irisNormal=vec2(0);\n"
        "vec4 eyeRead(sampler2D s,vec2 uv){vec4 a=texture(s,uv); irisNormal=a.rg*2.-1.; return a;}\n";
    const char tail[] =
        "void main(){\n"
        "  shellOriginal();\n"
        "  if(rscale[0].w!=-32768.) return;\n"
        "  vec2 n=irisNormal;\n"
        "  float r=length(n);\n"
        "  float weight=smoothstep(.02,.12,r)*(1.-smoothstep(.75,.97,r));\n"
        "  float aa=min(.12,fwidth(r));\n"
        "  vec2 d=n-vec2(.31,-.34)-v2.xy*.09;\n"
        "  float gleam=1.-smoothstep(.045,.11+aa,length(d));\n"
        "  vec3 iris=c1.rgb*mix(1.09,.74,smoothstep(.40,.87,r));\n"
        "  iris+=vec3(.025,.055,.095)*smoothstep(.1,.75,n.y);\n"
        "  c1.rgb=mix(c1.rgb,mix(iris,vec3(.95,.98,1.),gleam*.83),weight);\n"
        "}\n";
    char *wrapped = shell_wrap(frag, tail);
    if (!wrapped) return NULL;
    size_t off = entry-frag;
    char *out = malloc(strlen(wrapped)+sizeof(prefix));
    if (out) {
        memcpy(out, wrapped, off);
        strcpy(out+off, prefix);
        strcat(out, wrapped+off);
        memcpy(strstr(out, "texture(t0,"), "eyeRead", 7);
    }
    free(wrapped);
    return out;
}
