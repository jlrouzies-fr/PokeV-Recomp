#include "nvn/vulkan/ray_capture.h"
#include "nvn/vulkan/ray_view.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static void test_reprojection(void) {
    // Reversed depth projection at a distant world origin. The fourth row
    // requires pivoting and a column-major translation must land in X.
    float p[16] = {1,0,0,0, 0,1,0,0, 24000,520,-8070,10, 0,0,-1,0};
    float curr[16], out[16];
    for (int i=0;i<16;++i) curr[i]=p[i];
    assert(ray_clip_transform(out,p,p));
    for (int i=0;i<16;++i) assert(fabsf(out[i]-(i%5==0))<1e-6f);
    curr[8]+=2.5f;
    curr[9]-=.625f;
    assert(ray_clip_transform(out,p,curr));
    assert(fabsf(out[8]-2.5f)<1e-6f && fabsf(out[9]+.625f)<1e-6f);
    for (int c=0;c<4;c++) for (int r=0;r<4;r++) {
        double reconstructed=0;
        for (int k=0;k<4;k++) reconstructed+=p[k*4+r]*out[c*4+k];
        assert(fabs(reconstructed-curr[c*4+r])<1e-5);
    }
    curr[9]=NAN;
    assert(!ray_clip_transform(out,p,curr));
    p[0]=0;
    assert(!ray_clip_transform(out,p,p));
}

static void test_refresh(void) {
    RayView view = {0}, previous = {0};
    float pc[32] = {0};
    assert(!ray_view_update(&view, 1, pc));
    pc[0] = 2;
    pc[16] = NAN;
    assert(!ray_view_update(&view, 1, pc));
    pc[16] = 10;
    assert(ray_view_update(&view, 50, pc));
    assert(ray_needs_refresh(&previous, &view));
    previous = view;
    assert(!ray_needs_refresh(&previous, &view));
    pc[16] += 4;
    assert(ray_view_update(&view, 73, pc));
    assert(!ray_needs_refresh(&previous, &view));
    assert(ray_view_update(&view, 74, pc));
    assert(ray_needs_refresh(&previous, &view));
    pc[16] = 10;
    pc[0] = 5;
    assert(ray_view_update(&view, 80, pc));
    assert(!ray_needs_refresh(&previous, &view));
    pc[2] = 5;
    assert(ray_view_update(&view, 81, pc));
    assert(ray_needs_refresh(&previous, &view));
    pc[2] = 0;
    assert(ray_view_update(&view, 290, pc));
    assert(ray_needs_refresh(&previous, &view));
}

int main(void) {
    test_reprojection();
    test_refresh();
    const char *vert =
        "#version 460\n"
        "layout(set=0,binding=5) uniform Camera { uvec4 cb5[16]; };\n"
        "layout(location = 0) out vec4 v0;\n"
        "layout(location = 1) out vec4 v1;\n"
        "layout(location = 2) out vec4 v2;\n"
        "layout(location = 3) out vec4 v3;\n"
        "void main(){v0=v1=v2=v3=uintBitsToFloat(cb5[0]); gl_Position=vec4(0,0,0,1);}\n";
    const char *ground =
        "#version 460\n"
        "layout(set=0,binding=5) uniform Camera { uvec4 cb5[32]; };\n"
        "layout(location = 0) out vec4 v0;\n"
        "layout(location = 1) out vec4 v1;\n"
        "void main(){v0=v1=vec4(0); gl_Position=vec4(0,0,0,1);}\n";
    assert(ray_capture_slots(0x36be4e67b917a52eull,3)==2);
    assert(ray_capture_slots(0x950f4f0e19af878eull,3)==2);
    assert(ray_capture_slots(0x950f4f0e19af878eull,15)==0);
    assert(!ray_capture_vertex(vert,2));
    assert(!ray_capture_vertex(ground,4));
    assert(!ray_capture_geometry(2,3));
    assert(ray_capture_slots(0,15)==0);
    assert(ray_capture_slots(0x5621b8bfd60c963eull,15)==4);
    assert(ray_capture_slots(0x5621b8bfd60c963eull,63)==0);
    assert(ray_capture_slots(0x8417f840e720289cull,63)==6);
    assert(ray_capture_slots(0xc379d7e56be71f36ull,15)==4);
    assert(ray_capture_slots(0xc379d7e56be71f36ull,63)==0);
    assert(ray_mixed_pass(0x985783b0d6337f30ull));
    assert(!ray_mixed_pass(0x5621b8bfd60c963eull));
    assert(ray_solid_material(0x1d03a43bd8bd857aull));
    assert(!ray_solid_material(0));
    assert(!ray_solid_material(0xcf607a223af291ddull));
    assert(!ray_capture_vertex(vert,6));
    assert(!ray_capture_vertex(NULL,4));
    assert(!ray_capture_geometry(7,0));
    assert(ray_capture_slots(0x7445a74eeafa92f0ull,31)==5);
    assert(ray_capture_slots(0x7445a74eeafa92f0ull,15)==0);
    assert(ray_capture_slots(0xf6336c19a7f82989ull,15)==4);
    assert(!ray_capture_geometry(6,-1));
    assert(!ray_capture_geometry(2,-1));
    assert(stone_slot(0xc379d7e56be71f36ull)==3);
    assert(stone_slot(0x9be7c13124892d4full)==5);
    assert(stone_slot(0)==0);
    assert(stone_height(3,0xaccd52c92c1bfb3cull)>0);
    assert(stone_height(5,0xe8527beec660be1eull)>0);
    assert(stone_height(5,0xaccd52c92c1bfb3cull)==0);
    assert(!ray_capture_geometry(6,5));
    assert(stone_height(3,0x8592a4810605abf8ull)>0);
    assert(!ray_capture_geometry(4,4));
    assert(!world_vertex(NULL,false));
    assert(world_coverage("void main(){}",6)==(6|WORLD_SOLID));
    assert(world_coverage("if (a<.5)discard;",1)==1);
    assert(world_coverage("binding = 7) uniform CB7 ... < as_f(cb7[1][2])) ... discard;",4)==(4|WORLD_THRESHOLD));
    assert(!world_geometry(15,1,WORLD_THRESHOLD));
    assert(!world_geometry(15,1,WORLD_THRESHOLD|WORLD_SOLID|1));
    assert(!world_geometry(256,0,0));
    assert(!world_geometry(2,1,4));
    assert(!world_geometry(15,1,-1));
    static const char light[] =
        "#version 460\n"
        "layout(set=1,binding=18) uniform Scale {vec4 rscale[65];};\n"
        "layout(set=1,binding=5) uniform Camera {uvec4 cb5[32];};\n"
        "layout(set=1,binding=32) uniform sampler2D t0;\n"
        "layout(location=0) in vec4 v0;layout(location=1) in vec4 v1;\n"
        "layout(location=0) out vec4 c0;\n"
        "void main(){c0=uintBitsToFloat(cb5[15]);}\n";
    assert(!world_point(NULL) && !world_point(ground));
    static const char variant[] =
        "#version 460\n"
        "layout(set=1,binding=18) uniform Scale {vec4 rscale[65];};\n"
        "layout(set=1,binding=34) uniform sampler2D t2;\n"
        "layout(set=1,binding=40) uniform sampler2D t8;\n"
        "layout(set=1,binding=41) uniform sampler2DArray t9;\n"
        "layout(location=0) out vec4 c0;\n"
        "void main(){bool p6=false;uint tgt=0u;uint r34 = 0x3f800000u;\n"
        "if (!p6) {\n    tgt = 6768u;\n}\n"
        "if (tgt == 6768u) c0=vec4(uintBitsToFloat(r34));}\n";
    assert(!world_inline_sun(NULL) && !world_inline_sun(light));
    static const char diffuse[] =
        "#version 460\n"
        "layout(set=1,binding=18) uniform Scale {vec4 rscale[65];};\n"
        "layout(set=1,binding=33) uniform sampler2D t1;\n"
        "layout(set=1,binding=34) uniform sampler2D t2;\n"
        "layout(set=1,binding=41) uniform samplerCube t9;\n"
        "layout(set=1,binding=42) uniform samplerCube t10;\n"
        "layout(location=0) out vec4 c0;\n"
        "void main(){{ vec4 t = texelFetch(t1,ivec2(0),0); }\n"
        "vec4 t = textureLod(t9, vec3(0,1,0), 0.0f);\n"
        "c0=t+textureLod(t10, vec3(1,0,0), 1.0f);}\n";
    assert(!world_diffuse_probe(NULL,false) && !world_diffuse_probe(variant,true));
    assert(!world_diffuse_probe(diffuse,true));
    assert(!world_diffuse_probe("uniform samplerCube t9; vec4 rscale[65];"
        "vec4 t = textureLod(t9, n, 0.0f); vec4 t = textureLod(t9, n, 0.0f);",false));
    char *probe=world_diffuse_probe(diffuse,false);
    assert(probe && strstr(probe,"t.rgb *= 1.0-rscale[17].y;"));
    assert(strstr(probe,"rscale[17].z>0.") && strstr(probe,"texelFetch(t2,"));
    assert(strstr(probe,"c0=t+textureLod(t10, vec3(1,0,0), 1.0f);"));
    char *sources[] = {ray_capture_vertex(vert,4), ray_capture_geometry(4,0), ray_capture_geometry(6,0),
                       ray_capture_geometry(4,3), ray_capture_geometry(4,5),
                       ray_capture_vertex(ground,2), ray_capture_geometry(2,0), ray_capture_geometry(6,3),
                       ray_capture_geometry(4,-1), ray_capture_geometry(5,-1),
                       world_vertex(vert,false), world_vertex(ground,true),
                       world_geometry(0x3d,2,0), world_geometry(0xff,1,1),
                       world_geometry(3,3,1|WORLD_THRESHOLD), world_geometry(15,1,6|WORLD_THRESHOLD), world_geometry(15,1,5|WORLD_SOLID),
                       world_geometry(0x3d,2,-3), world_geometry(63,4,0), world_geometry(15,5,1), world_point(light), world_inline_sun(variant),probe};
    const char *paths[] = {"test.vert","four.geom","six.geom","paving.geom","wall.geom","ground.vert","ground.geom","path.geom","branch.geom","canopy.geom",
                          "world.vert","world_ground.vert","world_sparse.geom","world_grass.geom",
                          "world_cascade.geom","world_canopy.geom","world_solid.geom",
                          "world_stone.geom","world_water.geom","world_blades.geom","world_local.frag","world_inline.frag","world_diffuse.frag"};
    for (size_t i=0;i<sizeof paths/sizeof paths[0];i++) {
        FILE *f=fopen(paths[i],"wb");
        assert(sources[i] && f && fputs(sources[i],f)>=0);
        fclose(f);
        free(sources[i]);
    }
    return 0;
}
