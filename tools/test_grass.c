#include "nvn/vulkan/grass.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void save(const char *file, const char *src) {
    FILE *f = fopen(file, "wb");
    assert(f && fputs(src, f) >= 0);
    fclose(f);
}

int main(void) {
    const char *v =
        "#version 460\n"
        "layout(set=0, binding=5) uniform Test { uvec4 cb5[4]; };\n"
        "layout(location=0) out vec4 v0; layout(location=1) out vec4 v1;\n"
        "void main(){v0=vec4(cb5[1][3]); v1=vec4(0); gl_Position=vec4(1);}\n";
    const char *f =
        "#version 460\n"
        "layout(location=0) in vec4 v0; layout(location=1) in vec4 v1;\n"
        "layout(set=1, binding=36) uniform sampler2DArray t4;\n"
        "layout(location=1) out vec4 c1;\n"
        "void main(){c1=texture(t4,vec3(v0.xy,0.0));}\n";
    char *a, *b;
    uint64_t terrain = 0x36be4e67b917a52eull;
    assert(!grass_sources(0, 3, v, f, &a, &b));
    assert(!grass_sources(terrain, 7, v, f, &a, &b));
    assert(!grass_sources(terrain, 3, NULL, f, &a, &b));
    assert(!grass_sources(terrain, 3, v, "void main(){}", &a, &b));
    assert(!a && !b);
    assert(grass_sources(terrain, 3, v, f, &a, &b));
    assert(strstr(a, "grassOriginal()") && strstr(b, "grassOriginal()"));
    char *x, *y;
    assert(!grass_sources(terrain, 3, a, b, &x, &y));
    save("shell.vert", a);
    save("shell.frag", b);
    save("shell.geom", grass_geometry());
    free(a);
    free(b);
    return 0;
}
