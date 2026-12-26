#include "../runtime/nvn/vulkan/world_lights.h"
#include <assert.h>
#include <stdio.h>

static WorldLight lights[1024], rows[2048];
static int hits(const float *light, const float *p) {
    float d2=0;
    for (unsigned j=0;j<3;j++) {
        float d=p[j]-light[j];
        d2+=d*d;
    }
    return d2<light[3]*light[3];
}

static void check(unsigned n, int overlap) {
    for (unsigned i=0;i<n;i++) {
        for (unsigned j=0;j<3;j++) lights[i][j]=overlap ? 0 : (int)(rand()%500)-250;
        lights[i][3]=1+rand()%100;
        lights[i][4]=(float)i;
    }
    unsigned count=world_light_tree(rows,0,lights,n);
    assert(count<2048);
    for (unsigned s=0;s<400;s++) {
        int found[1024]={0};
        float p[3];
        for (unsigned j=0;j<3;j++) p[j]=(int)(rand()%600)-300;
        if (s<n) memcpy(p,lights[s],sizeof(p));
        for (unsigned i=0;i<count;i++) {
            float *r=rows[i];
            if (r[3]<0) {
                unsigned end=(unsigned)-r[3];
                assert(end>i && end<=count);
                for (unsigned j=0;j<3;j++)
                    if (p[j]<r[j] || p[j]>r[j+4]) i=end-1;
            } else if (hits(r,p)) found[(unsigned)r[4]]++;
        }
        for (unsigned i=0;i<n;i++) assert(found[(unsigned)lights[i][4]]==hits(lights[i],p));
    }
}

int main(void) {
    unsigned sizes[]={0,1,4,5,13,38,89,199,1023,1024};
    for (unsigned i=0;i<sizeof(sizes)/sizeof(*sizes);i++) check(sizes[i],0);
    check(1024,1);
    puts("Light tree matches exhaustive sphere tests");
    return 0;
}
