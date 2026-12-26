#include "world_query.h"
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
        case 0x2cac00cc84b8ab70ull:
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
    if (outputs == 3 && (hash == 0x36be4e67b917a52eull || hash == 0x950f4f0e19af878eull)) return 2;
    if (outputs == 61 && hash == 0x3d29d0c7102a6831ull) return 6; // rock faces, unused location 1
    if (outputs == 31 && hash == 0x7445a74eeafa92f0ull) return 5;
    if (outputs == 15) {
        if (hash == 0xf6336c19a7f82989ull) return 4;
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
    "  rayEnabled=uint(rayRow.z); rayWorld=vec4(0);\n"
    "  if(rayEnabled!=0u){\n"
    "    mat4 vp=mat4(uintBitsToFloat(cb5[0]),uintBitsToFloat(cb5[1]),uintBitsToFloat(cb5[2]),uintBitsToFloat(cb5[3]));\n"
    "    rayWorld=inverse(vp)*gl_Position;\n"
    "  }\n"
    "}\n";

// Both terrain passes export their world coordinates directly. Avoid
// reconstructing distant slopes through the inverse view projection.
static const char terrain_tail[] =
    "layout(std140,set=0,binding=18) uniform RayRow { vec4 rayRow; };\n"
    "layout(location=6) out vec4 rayWorld;\n"
    "layout(location=7) flat out uint rayEnabled;\n"
    "void main(){\n"
    "  shellOriginal();\n"
    "  rayEnabled=uint(rayRow.z); rayWorld=vec4(v1.xyz,1.0);\n"
    "}\n";

char *ray_capture_vertex(const char *source, int slots) {
    if (!source || (slots != 2 && slots != 4 && slots != 5 && slots != 6) ||
        !strstr(source, slots == 2 ? "uvec4 cb5[32]" : "uvec4 cb5[16]") ||
        strstr(source, "binding = 18") || strstr(source, "gl_ClipDistance") || strstr(source, "gl_Layer")) return NULL;
    bool sparse = slots == 6 && !strstr(source, "layout(location = 1) out vec4 v1;") &&
                  !strstr(source, "layout(location = 1) out ");
    for (int i = 0; i < slots; ++i) {
        if (sparse && i == 1) continue;
        char decl[64];
        snprintf(decl, sizeof decl, "layout(location = %d) out vec4 v%d;", i, i);
        if (!strstr(source, decl)) return NULL;
    }
    // Fill the gap only for the known five-output rock variant.
    if (sparse) {
        char tail[sizeof vertex_tail + 128];
        snprintf(tail, sizeof tail, "layout(location=1) out vec4 unusedRock;\n%s", vertex_tail);
        return shell_wrap(source, tail);
    }
    return shell_wrap(source, slots == 2 || slots == 5 ? terrain_tail : vertex_tail);
}

int stone_slot(uint64_t hash) {
    if (hash == 0xc379d7e56be71f36ull || hash == 0x8417f840e720289cull) return 3;
    if (hash == 0x9be7c13124892d4full) return 5;
    return 0;
}

float stone_height(int slot, uint64_t albedo) {
    if (slot == 3 && albedo == 0x8592a4810605abf8ull) return 0.035f;
    if (slot == 3 && albedo == 0xaccd52c92c1bfb3cull) return 0.016f;
    if (slot == 5 && albedo == 0xe8527beec660be1eull) return 0.012f;
    return 0;
}

// These passes share the UV transform and tangent basis. Use the same
// sampler as the material so replacement textures also drive the relief.
// Keep the original bottom face for the depth prepass and ray proxy.
// Six-varying paths use one invocation per strip to stay below the
// geometry output limit. Invocation zero alone emits the ray proxy.
static const char relief[] =
    "layout(set=0,binding=18,std140) uniform RayRow { vec4 rayRow; };\n"
    "layout(set=0,binding=5,std140) uniform Camera { uvec4 cb5[16]; };\n"
    "layout(set=1,binding=8,std140) uniform Material { uvec4 cb8[2]; };\n"
    "layout(set=1,binding=32+STONE) uniform sampler2D albedo;\n"
    "#if SLOTS == 6\n"
    "layout(set=1,binding=7,std140) uniform Mix { uvec4 cb7[10]; };\n"
    "#define GRID 15\n"
    "#else\n"
    "#define GRID 5\n"
    "#endif\n"
    "#define BLEND(a) (a[0]*w.x+a[1]*w.y+a[2]*w.z)\n"
    "void stoneVertex(int x,int y){\n"
    "  vec3 w=vec3(GRID-x-y,x,y)/float(GRID);\n"
    "  b0=BLEND(a0); b1=BLEND(a1); b2=BLEND(a2); b3=BLEND(a3);\n"
    "  vec4 clip=gl_in[0].gl_Position*w.x+gl_in[1].gl_Position*w.y+gl_in[2].gl_Position*w.z;\n"
    "  vec4 tr=uintBitsToFloat(cb8[1]);\n"
    "  vec2 uv=(b0.xy-tr.zw)*tr.xy;\n"
    "  uv.y=1.0-uv.y;\n"
    "#if SLOTS == 6\n"
    "  b4=BLEND(a4); b5=BLEND(a5);\n"
    "  float sand=clamp(b5.w*uintBitsToFloat(cb7[9].w),0.0,1.0);\n"
    "  float height=textureLod(albedo,uv,1.0).a*(1.0-sand);\n"
    "#else\n"
    "  vec3 rgb=textureLod(albedo,uv,2.0).rgb;\n"
    "  float lum=dot(rgb,vec3(0.2126,0.7152,0.0722));\n"
    "  float height=smoothstep(0.045,0.42,lum);\n"
    "#endif\n"
    "  float h=height*rayRow.w*(1.0-smoothstep(6.0,12.0,clip.w));\n"
    "  vec3 delta=b2.xyz*(h*inversesqrt(max(0.0001,dot(b2.xyz,b2.xyz))));\n"
    "  b1.xyz+=delta;\n"
    "  gl_Position=clip+uintBitsToFloat(cb5[0])*delta.x+uintBitsToFloat(cb5[1])*delta.y+uintBitsToFloat(cb5[2])*delta.z;\n"
    "  EmitVertex();\n"
    "}\n"
    "void stonePatch(){\n"
    "  if(rayRow.w<=0.0) return;\n"
    "  vec3 z=vec3(gl_in[0].gl_Position.w,gl_in[1].gl_Position.w,gl_in[2].gl_Position.w);\n"
    "  if(all(greaterThanEqual(z,vec3(12))) || all(lessThanEqual(z,vec3(0)))) return;\n"
    "#if SLOTS == 6\n"
    "  int x=gl_InvocationID-1;\n"
    "  {\n"
    "#else\n"
    "  for(int x=0;x<GRID;x++){\n"
    "#endif\n"
    "    for(int y=0;y<GRID-x;y++){\n"
    "      stoneVertex(x,y);\n"
    "      stoneVertex(x+1,y);\n"
    "    }\n"
    "    stoneVertex(x,GRID-x);\n"
    "    EndPrimitive();\n"
    "  }\n"
    "}\n";

// The counter counts attempted writes. Consumers must clamp it to capacity.
// Exclude degenerate geometry and nonfinite positions before the AS build.
static const char leaves[] =
    "#define CANOPY\n"
    "#if SLOTS == 5\n"
    "layout(set=1,binding=33) uniform sampler2D leaf;\n"
    "#else\n"
    "layout(set=1,binding=34) uniform sampler2D leaf;\n"
    "#endif\n"
    "layout(set=1,binding=8,std140) uniform LeafMaterial { uvec4 cb8[2]; };\n"
    "// Raster triangles stay intact. Only opaque portions enter the ray proxy.\n"
    "void leafCell(vec3 p[3], vec2 uv[3], vec2 a, vec2 b, vec2 c){\n"
    "    vec2 mid=(a+b+c)/3.;\n"
    "    vec2 st=uv[0]+(uv[1]-uv[0])*mid.x+(uv[2]-uv[0])*mid.y;\n"
    "    if(textureLod(leaf,st,0.).a<.45)return;\n"
    "    uint first=atomicAdd(dst.count,1u);\n"
    "    if(first>=dst.capacity)return;\n"
    "    vec3 u=p[1]-p[0],v=p[2]-p[0];\n"
    "    dst.v[first*3+0]=vec4(p[0]+u*a.x+v*a.y,1.);\n"
    "    dst.v[first*3+1]=vec4(p[0]+u*b.x+v*b.y,1.);\n"
    "    dst.v[first*3+2]=vec4(p[0]+u*c.x+v*c.y,1.);\n"
    "}\n"
    "void leafProxy(vec3 p[3],float depth){\n"
    "    vec4 tr=uintBitsToFloat(cb8[1]);\n"
    "    vec2 uv[3];\n"
    "    for(int i=0;i<3;i++){\n"
    "        uv[i]=(a0[i].xy-tr.zw)*tr.xy;\n"
    "        uv[i].y=1.-uv[i].y;\n"
    "    }\n"
    "    int grid=depth<16.?6:depth<32.?3:1;\n"
    "    float stepSize=1./float(grid);\n"
    "    vec2 dx=vec2(stepSize,0),dy=dx.yx;\n"
    "    for(int i=0;i<grid;i++)for(int j=0;j<grid-i;j++){\n"
    "        vec2 a=vec2(i,j)*stepSize;\n"
    "        leafCell(p,uv,a,a+dx,a+dy);\n"
    "        if(i+j+1<grid)leafCell(p,uv,a+dx,a+dx+dy,a+dy);\n"
    "    }\n"
    "}\n";

static const char geometry[] =
    "#version 460\n"
    "#define SLOTS %d\n"
    "layout(triangles) in;\n"
    "#define STONE %d\n"
    "#if SLOTS == 6 && STONE\n"
    "layout(invocations=16) in;\n"
    "#endif\n"
    "layout(triangle_strip,max_vertices=%d) out;\n"
    "layout(set=0,binding=23,std430) buffer Triangles { uint count; uint capacity; vec4 v[]; } dst;\n"
    "layout(location=6) in vec4 world[];\n"
    "layout(location=7) flat in uint enabledIn[];\n"
    "layout(location=0) in vec4 a0[]; layout(location=0) out vec4 b0;\n"
    "layout(location=1) in vec4 a1[]; layout(location=1) out vec4 b1;\n"
    "#if SLOTS >= 4\n"
    "layout(location=2) in vec4 a2[]; layout(location=2) out vec4 b2;\n"
    "layout(location=3) in vec4 a3[]; layout(location=3) out vec4 b3;\n"
    "#endif\n"
    "#if SLOTS >= 5\n"
    "layout(location=4) in vec4 a4[]; layout(location=4) out vec4 b4;\n"
    "#endif\n"
    "#if SLOTS == 6\n"
    "layout(location=5) in vec4 a5[]; layout(location=5) out vec4 b5;\n"
    "#endif\n"
    "invariant gl_Position;\n"
    "%s"
    "void recordTriangle(){\n"
    "  if(enabledIn[0]==0u) return;\n"
    "  vec3 z=vec3(gl_in[0].gl_Position.w,gl_in[1].gl_Position.w,gl_in[2].gl_Position.w);\n"
    "  if(all(greaterThan(z,vec3(90))) || all(lessThan(z,vec3(-35)))) return;\n"
    "  vec3 p[3];\n"
    "  for(int i=0;i<3;i++){\n"
    "    p[i]=world[i].xyz/world[i].w;\n"
    "    if(!all(lessThan(abs(p[i]),vec3(100000.0)))) return;\n"
    "  }\n"
    "  vec3 n=cross(p[1]-p[0],p[2]-p[0]);\n"
    "  if(dot(n,n)<1e-14) return;\n"
    "#ifdef CANOPY\n"
    "  if(enabledIn[0]==2u){leafProxy(p,max(z.x,max(z.y,z.z)));return;}\n"
    "#endif\n"
    "  uint first=atomicAdd(dst.count,1u);\n"
    "  if(first<dst.capacity) for(uint i=0;i<3;i++) dst.v[first*3+i]=vec4(p[i],1);\n"
    "}\n"
    "%s"
    "void main(){\n"
    "#if SLOTS == 6 && STONE\n"
    "  if(gl_InvocationID!=0){stonePatch();return;}\n"
    "#endif\n"
    "  recordTriangle();\n"
    "  for(int i=0;i<3;i++){\n"
    "    gl_Position=gl_in[i].gl_Position;\n"
    "    b0=a0[i]; b1=a1[i];\n"
    "#if SLOTS >= 4\n"
    "    b2=a2[i]; b3=a3[i];\n"
    "#endif\n"
    "#if SLOTS >= 5\n"
    "    b4=a4[i];\n"
    "#endif\n"
    "#if SLOTS == 6\n"
    "    b5=a5[i];\n"
    "#endif\n"
    "    EmitVertex();\n"
    "  }\n"
    "  EndPrimitive();\n"
    "#if STONE && SLOTS == 4\n"
    "  stonePatch();\n"
    "#endif\n"
    "}\n";

char *ray_capture_geometry(int slots, int stone) {
    bool canopy = stone == -1 && (slots == 4 || slots == 5);
    if (canopy) stone = 0;
    if (stone && !(slots == 6 && stone == 3) && !(slots == 4 && (stone == 3 || stone == 5))) return NULL;
    if (slots != 2 && slots != 4 && slots != 5 && slots != 6) return NULL;
    size_t size = sizeof geometry + (canopy ? sizeof leaves + 32 : 0) + (stone ? sizeof relief : 0);
    char *result = malloc(size);
    if (result) snprintf(result, size, geometry, slots, stone, stone ? (slots == 6 ? 31 : 38) : 3, canopy ? leaves : "", stone ? relief : "");
    return result;
}

// Append the inverse camera transform *after* animation, skinning, wind and
// instancing. Terrain already exports world space at location 1.
char *world_vertex(const char *source, bool terrain) {
    if (!source || strstr(source, "binding = 18") || strstr(source, "gl_ClipDistance") ||
        strstr(source, "gl_Layer") || !strstr(source, terrain ? "out vec4 v1;" : "cb5[0]")) return NULL;
    static const char prefix[] =
        "layout(std140,set=0,binding=18) uniform RayRow {vec4 row;};\n"
        "layout(location=10) flat out uint objectKey;\n"
        "layout(location=8) out vec4 world;\n"
        "layout(location=9) flat out uint enabled;\n"
        "void main(){shellOriginal();enabled=uint(row.z);world=vec4(0);objectKey=row.x>0.?uint(row.x)+uint(gl_InstanceIndex)*2654435761u:0u;\n";
    static const char inverse_camera[] =
        " if(enabled!=0u){\n"
        "  mat4 vp=mat4(uintBitsToFloat(cb5[0]),uintBitsToFloat(cb5[1]),uintBitsToFloat(cb5[2]),uintBitsToFloat(cb5[3]));\n"
        "  mat3 basis=mat3(vp[0].xyw,vp[1].xyw,vp[2].xyw);\n"
        "  if(abs(determinant(basis))>.00001)world=vec4(inverse(basis)*(gl_Position.xyw-vp[3].xyw),1.);\n"
        "  else world=inverse(vp)*gl_Position;\n"
        " }\n";
    char tail[sizeof prefix + sizeof inverse_camera + 64];
    snprintf(tail,sizeof tail,"%s%s}\n",prefix,terrain ? "world=vec4(v1.xyz,1.);\n" : inverse_camera);
    return shell_wrap(source,tail);
}

// Preserve sparse varying locations. The raster triangle is always emitted,
// even for a rejected or inactive ray primitive.
int world_coverage(const char *source, int selector) {
    if (!strstr(source,"discard;")) return selector|WORLD_SOLID;
    if (strstr(source," < as_f(cb7[1][2]))") && strstr(source,"binding = 7) uniform CB7"))
        return selector|WORLD_THRESHOLD;
    return selector;
}

char *world_geometry(uint32_t outputs, int kind, int cutout) {
    int mode=cutout>0 ? cutout&~7 : 0;
    if (mode && (mode!=WORLD_THRESHOLD && mode!=WORLD_SOLID)) return NULL;
    if (mode && !(cutout&7)) return NULL;
    if (mode) cutout&=7;
    if (outputs > 255 || kind < 0 || kind > 5 || (cutout < 0 && cutout != -3 && cutout != -5) || cutout > 6 ||
        (cutout && !(outputs & 1))) return NULL;
    char *s = calloc(1, 12288);
    if (!s) return NULL;
    int pos = snprintf(s, 12288,
        "#version 460\n"
        "#extension GL_EXT_buffer_reference2 : require\n"
        "#extension GL_EXT_buffer_reference_uvec2 : require\n"
        "layout(triangles) in; layout(triangle_strip,max_vertices=3) out;\n"
        "layout(buffer_reference,std430,buffer_reference_align=16) buffer Index {uvec4 entry[];};\n"
        // An erased slot may precede a still-live displaced key. Search
        // through it before reusing it, or one triangle can be retained twice.
        "bool publishTriangle(Index table,uint mask,uint key,uint src){\n"
        "    const uint deleted=0xffffffffu;\n"
        "    uint hole=40u;\n"
        "    for(uint k=0u;k<40u;k++){\n"
        "        uint slot=(key+k*(k+1u)/2u)&mask;\n"
        "        uint old=hole==40u?atomicCompSwap(table.entry[slot].x,0u,key):atomicAdd(table.entry[slot].x,0u);\n"
        "        if(old==key||(old==0u&&hole==40u)){\n"
        "            atomicExchange(table.entry[slot].y,src);\n"
        "            return true;\n"
        "        }\n"
        "        if(old==0u)break;\n"
        "        if(old==deleted)hole=min(hole,k);\n"
        "    }\n"
        "    for(uint k=hole;k<40u;k++){\n"
        "        uint slot=(key+k*(k+1u)/2u)&mask;\n"
        "        uint old=atomicCompSwap(table.entry[slot].x,deleted,key);\n"
        "        if(old==0u)old=atomicCompSwap(table.entry[slot].x,0u,key);\n"
        "        if(old==deleted||old==0u||old==key){\n"
        "            atomicExchange(table.entry[slot].y,src);\n"
        "            return true;\n"
        "        }\n"
        "    }\n"
        "    return false;\n"
        "}\n"
        "layout(location=10) flat in uint objectKey[];\n"
        "layout(location=8) in vec4 world[]; layout(location=9) flat in uint enabled[];\n"
        "layout(set=0,binding=23,std430) buffer Mesh {uint count,cap,stats[14];uvec4 v[];} mesh;\n"
        "const int category=%d;\n", kind);
    for (int i=0;i<8;i++) if (outputs & (1u<<i))
        pos+=snprintf(s+pos,12288-pos,"layout(location=%d) in vec4 a%d[]; layout(location=%d) out vec4 v%d;\n",i,i,i,i);
    if (cutout)
        pos+=snprintf(s+pos,12288-pos,
            "layout(set=1,binding=%d) uniform sampler2D leaf;\n%s",
            32 + (cutout<0 ? -cutout : (cutout-1)%3), (cutout<0 || cutout>3) ? "layout(set=1,binding=8,std140) uniform Leaf {uvec4 cb8[2];};\n" : "");
    if (mode==WORLD_THRESHOLD)
        pos+=snprintf(s+pos,12288-pos,
            "layout(set=1,binding=7,std140) uniform Coverage {uvec4 cb7[2];};\n");
    pos+=snprintf(s+pos,12288-pos,
        "void capture(){\n"
        " if(enabled[0]==0u||mesh.stats[13]!=0u)return;\n"
        " vec3 p[3];for(int i=0;i<3;i++){\n"
        "  p[i]=world[i].xyz/world[i].w;\n"
        "  if(!all(lessThan(abs(p[i]),vec3(100000.))))return;\n"
        " }\n"
        " vec3 n=cross(p[1]-p[0],p[2]-p[0]); if(dot(n,n)<1e-18)return;\n"
        " uint rgb=packUnorm4x8(vec4(.27,.26,.23,1)); uvec2 opacity=uvec2(~0u);\n"
        );
    // The two orientations of each small triangle share a square grid.
    // Reflect the upper triangles into the otherwise unused half of the mask.
    const char *transform=(cutout<0 || cutout>3) ? "uintBitsToFloat(cb8[1])" : "vec4(1,1,0,0)";
    if (cutout<0 || mode==WORLD_SOLID)
        pos+=snprintf(s+pos,12288-pos,
            " vec4 tr=%s;\n"
            " vec2 uv=((a0[0].xy+a0[1].xy+a0[2].xy)/3.-tr.zw)*tr.xy;\n"
            " rgb=packUnorm4x8(vec4(textureLod(leaf,vec2(uv.x,1.-uv.y),3.).rgb,1.));\n",transform);
    if (cutout>0 && mode!=WORLD_SOLID)
        pos+=snprintf(s+pos,12288-pos,
            " vec4 tr=%s; vec2 uv[3];\n"
            " for(int i=0;i<3;i++){uv[i]=(a0[i].xy-tr.zw)*tr.xy; if(category!=3)uv[i].y=1.-uv[i].y;}\n"
            " float threshold=%s; opacity=uvec2(0); vec3 alb=vec3(0); float samples=0.;\n"
            " for(int j=0;j<64;j++){\n"
            "  ivec2 ij=ivec2(j&7,j>>3); bool flip=ij.x+ij.y>=8;\n"
            "  vec2 b=(vec2(ij)+1./3.)/8.; if(flip)b=1.-b;\n"
            "  vec4 c=textureLod(leaf,uv[0]+b.x*(uv[1]-uv[0])+b.y*(uv[2]-uv[0]),0.);\n"
            "  if(c.a>=threshold){opacity[j>>5]|=1u<<(j&31);alb+=c.rgb;samples++;}\n"
            " }\n"
            " if(samples==0.)return; rgb=packUnorm4x8(vec4(alb/samples,1.));\n",
            transform,mode==WORLD_THRESHOLD ? "uintBitsToFloat(cb7[1].z)" : ".5");
    pos+=snprintf(s+pos,12288-pos,
        " uint idx;\n"
        " if(category==4){\n"
        "  uint water=atomicAdd(mesh.stats[4],1u);if(water>=mesh.stats[10])return;\n"
        "  idx=mesh.cap+mesh.stats[10]+water;rgb=packUnorm4x8(vec4(.06,.18,.22,.07));\n"
        " }else{\n"
        "  idx=atomicAdd(mesh.count,1u);atomicAdd(mesh.stats[category==5?1:category],1u);\n"
        "  if(category==5)atomicAdd(mesh.stats[5],1u);\n"
        "  if(enabled[0]==4u||enabled[0]==5u)atomicAdd(mesh.stats[6],1u);\n"
        "  if(idx>=mesh.cap)return;\n"
        "  if(category!=3&&objectKey[0]!=0u&&mesh.stats[12]!=0u){\n"
        "   Index table=Index(uvec2(mesh.stats[8],mesh.stats[9]));\n"
        "   uvec3 cell=uvec3(ivec3(floor((p[0]+p[1]+p[2])/12.)));\n"
        "   uint key=objectKey[0]^(uint(gl_PrimitiveIDIn)*0x9e3779b9u)^(cell.x*73856093u)^(cell.y*19349663u)^(cell.z*83492791u);\n"
        "   key^=key>>16;key*=0x7feb352du;key^=key>>15;key*=0x846ca68bu;key^=key>>16;key=clamp(key,1u,0xfffffffeu);\n"
        "   if(!publishTriangle(table,mesh.stats[12],key,idx+1u))atomicAdd(mesh.stats[7],1u);\n"
        "  }\n"
        " }\n"
        " if((enabled[0]==4u||enabled[0]==5u)&&(rgb>>24)==255u)rgb=(rgb&0xffffffu)|((256u-enabled[0])<<24);\n"
        " if(category==3)rgb=(rgb&0xffffffu)|0xfd000000u;\n"
        " mesh.v[3*idx]=uvec4(floatBitsToUint(p[0]),rgb);\n"
        " mesh.v[3*idx+1]=uvec4(floatBitsToUint(p[1]),opacity.x);\n"
        " mesh.v[3*idx+2]=uvec4(floatBitsToUint(p[2]),opacity.y);\n"
        "}\n"
        "void main(){capture();if(enabled[0]==3u)return;for(int i=0;i<3;i++){gl_Position=gl_in[i].gl_Position;\n");
    for (int i=0;i<8;i++) if (outputs & (1u<<i))
        pos+=snprintf(s+pos,12288-pos,"v%d=a%d[i];\n",i,i);
    strcpy(s+pos,"EmitVertex();}EndPrimitive();}\n");
    return s;
}

// Local light volumes export their clip coordinates at v0, the light
// center at v1 and read scene depth from t0. Preserve the game's BRDF,
// spot cone and attenuation. Only multiply its RGB by light visibility.
char *world_point(const char *source) {
    if (!source || strncmp(source,"#version",8) || !strstr(source,"vec4 rscale[65]") ||
        !strstr(source,"in vec4 v0;") || !strstr(source,"in vec4 v1;") ||
        !strstr(source,"cb5[15]") || !strstr(source,"uniform sampler2D t0;") ||
        !strstr(source,"out vec4 c0;")) return NULL;
    static const char tail[] =
        "#define WORLD_MESH floatBitsToUint(rscale[3].zw)\n"
        "#define WORLD_SCENE floatBitsToUint(rscale[3].xy)\n"
        WORLD_QUERY
        "void main(){\n"
        "    if(rscale[4].x>0.)discard;\n"
        "    shellOriginal();\n"
        "    if(all(equal(floatBitsToUint(rscale[3].xy),uvec2(0)))||dot(c0.rgb,c0.rgb)<1e-10)return;\n"
        "    mat4 invVP=mat4(uintBitsToFloat(cb5[12]),uintBitsToFloat(cb5[13]),uintBitsToFloat(cb5[14]),uintBitsToFloat(cb5[15]));\n"
        "    float z=texelFetch(t0,clamp(ivec2(gl_FragCoord.xy),ivec2(0),textureSize(t0,0)-1),0).r;\n"
        "    vec4 h=invVP*vec4(v0.xy/v0.w,z,1.);\n"
        "    if(z<=0.||abs(h.w)<1e-6)return;\n"
        "    vec3 P=h.xyz/h.w;\n"
        "    vec3 delta=v1.xyz-P;\n"
        "    float dist=length(delta);\n"
        "    if(!(dist>.04))return;\n"
        "    vec3 L=delta/dist;\n"
        "    vec3 T=normalize(cross(L,abs(L.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"
        "    vec3 B=cross(L,T);\n"
        "    float phase=6.283185*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));\n"
        "    float sum=0.;\n"
        "    for(int s=0;s<4;s++){\n"
        "        float theta=phase+float(s)*2.39996323;\n"
        "        vec3 D=normalize(delta+min(.045,.03*dist)*sqrt((float(s)+.5)*.25)*(cos(theta)*T+sin(theta)*B));\n"
        "        uint i;float d,visibility;\n"
        "        trace(P+.008*L,D,dist-.018,true,i,d,visibility);\n"
        "        sum+=visibility;\n"
        "    }\n"
        "    c0.rgb*=sum*.25;\n"
        "}\n";
    static const char ext[] =
        "#extension GL_EXT_ray_query : require\n"
        "#extension GL_EXT_buffer_reference2 : require\n"
        "#extension GL_EXT_buffer_reference_uvec2 : require\n";
    char *result=shell_wrap(source,tail);
    if (!result) return NULL;
    char *line=strchr(result,'\n');
    if (!line) { free(result); return NULL; }
    size_t off=(size_t)(line+1-result);
    char *full=malloc(strlen(result)+sizeof ext);
    if (full) {
        memcpy(full,result,off);
        strcpy(full+off,ext);
        strcat(full,result+off);
    }
    free(result);
    return full;
}

// The 16-texture lighting variant evaluates cascades inline. Its t7 is
// depth, not visibility. Only for the matched program, replace that block
// with a read from t8 and take its normal no-cascade continuation. The
// extra scale row is zero unless the draw actually bound a new mask.
// Only attenuate the normal-indexed diffuse cube. The adjacent roughness-
// dependent reflection probe and all direct lighting remain untouched.
char *world_diffuse_probe(const char *source, bool inline_sun) {
    const char *lookup = inline_sun ? "vec4 t = textureLod(t13," : "vec4 t = textureLod(t9,";
    const char *decl = inline_sun ? "uniform samplerCube t13;" : "uniform samplerCube t9;";
    if (!source || !strstr(source,decl) || !strstr(source,"vec4 rscale[65]")) return NULL;
    const char *begin = strstr(source,lookup);
    if (!begin || strstr(begin+1,lookup)) return NULL;
    const char *end = strchr(begin,';');
    if (!end || end-begin>160 || !strstr(begin,", 0.0f);") || strstr(begin,", 0.0f);")+7!=end) return NULL;
    static const char code[] = " t.rgb *= 1.0-rscale[17].y;";
    // Keep the stencil rejection and the original background. The later
    // path pass owns every depth receiver and preserves alpha.
    static const char bypass[] =
        "if(rscale[17].z>0. && texelFetch(t2,ivec2(gl_FragCoord.xy),0).r>0.){c0=vec4(0,0,0,1);return;}\n";
    const char *entry=strstr(source,"{ vec4 t = texelFetch(t1,");
    char *result=malloc(strlen(source)+sizeof code+sizeof bypass);
    if (!result) return NULL;
    size_t n=(size_t)(end+1-source);
    memcpy(result,source,n);
    memcpy(result+n,code,sizeof code-1);
    strcpy(result+n+sizeof code-1,end+1);
    if (entry && entry<begin && strstr(source,"uniform sampler2D t2;") && strstr(source,"out vec4 c0;")) {
        char *pos=result+(entry-source);
        memmove(pos+sizeof bypass-1,pos,strlen(pos)+1);
        memcpy(pos,bypass,sizeof bypass-1);
    }
    return result;
}

char *world_inline_sun(const char *source) {
    const char *entry = "if (!p6) {\n    tgt = 6768u;";
    if (!source || !strstr(source,"vec4 rscale[65]") || !strstr(source,"uniform sampler2D t8;") ||
        !strstr(source,"uniform sampler2D t2;") || !strstr(source,"uniform sampler2DArray t9;") ||
        !strstr(source,"r34 = 0x3f800000u;") || !strstr(source,"if (tgt == 6768u)")) return NULL;
    const char *pos = strstr(source,entry);
    if (!pos || strstr(pos+1,entry)) return NULL;
    static const char branch[] =
        "if(rscale[17].x>0.){\n"
        "  vec2 uv=gl_FragCoord.xy/vec2(textureSize(t2,0));\n"
        "  r34=floatBitsToUint(textureLod(t8,uv,0.).r);\n"
        "  tgt=6768u;\n"
        "}else ";
    char *result=malloc(strlen(source)+sizeof branch);
    if (!result) return NULL;
    memcpy(result,source,pos-source);
    strcpy(result+(pos-source),branch);
    strcat(result,pos);
    return result;
}
