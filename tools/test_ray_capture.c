#include "nvn/vulkan/ray_capture.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const char *vert =
        "#version 460\n"
        "layout(set=0,binding=5) uniform Camera { uvec4 cb5[16]; };\n"
        "layout(location = 0) out vec4 v0;\n"
        "layout(location = 1) out vec4 v1;\n"
        "layout(location = 2) out vec4 v2;\n"
        "layout(location = 3) out vec4 v3;\n"
        "void main(){v0=v1=v2=v3=vec4(0); gl_Position=vec4(0,0,0,1);}\n";
    assert(ray_capture_slots(0,15)==0);
    assert(ray_capture_slots(0x5621b8bfd60c963eull,15)==4);
    assert(ray_capture_slots(0x5621b8bfd60c963eull,63)==0);
    assert(ray_capture_slots(0x8417f840e720289cull,63)==6);
    assert(!ray_capture_vertex(vert,6));
    assert(!ray_capture_vertex(NULL,4));
    assert(!ray_capture_geometry(7));
    char *sources[] = {ray_capture_vertex(vert,4), ray_capture_geometry(4), ray_capture_geometry(6)};
    const char *paths[] = {"test.vert","four.geom","six.geom"};
    for (int i=0;i<3;i++) {
        FILE *f=fopen(paths[i],"wb");
        assert(sources[i] && f && fputs(sources[i],f)>=0);
        fclose(f);
        free(sources[i]);
    }
    return 0;
}
