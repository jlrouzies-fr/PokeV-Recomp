// Plane-parallel Rayleigh atmosphere above a black lower boundary.
// Each row holds the coefficient of cos(m * relative azimuth), m=0,1,2.
// The unpolarized Rayleigh kernel has no higher azimuthal harmonics.
#pragma once
#include <math.h>
#include <string.h>

enum { AIR_LAYERS=32, AIR_HALF=12, AIR_WIDTH=257 };
typedef float WorldSky[3][AIR_WIDTH][4];

static inline void air_source(float mu, const float j[4], float s[3]) {
    const float u=mu*mu, v=1.f-u;
    s[0]=.375f*(j[0]+u*j[1]+.5f*v*(j[0]-j[1]));
    s[1]=.375f*mu*sqrtf(v)*j[2];
    s[2]=.09375f*v*j[3];
}

static inline void world_sky(WorldSky sky, const float air[7], int orders) {
    // Gauss-Legendre on [0,1] separately for each direction of propagation.
    static const float angle[AIR_HALF]={
        .009219683f,.047941372f,.115048663f,.206341023f,.316084251f,.437383296f,
        .562616704f,.683915749f,.793658977f,.884951337f,.952058628f,.990780317f};
    static const float weight[AIR_HALF]={
        .023587668f,.053469663f,.080039164f,.101583713f,.116746268f,.124573523f,
        .124573523f,.116746268f,.101583713f,.080039164f,.053469663f,.023587668f};
    memset(sky,0,sizeof(WorldSky));
    const float sun=fminf(1.f,air[3]);
    if (!(sun>0.f)) return;
    for (int c=0;c<3;c++) {
        const float tau=air[c+4], power=air[c];
        if (!(tau>0.f && power>0.f)) continue;
        const float step=tau/AIR_LAYERS, b=tau/sun;
        // A collimated beam has delta azimuth. Normalize its moments for
        // air_source, whose m>0 integration uses pi instead of 2*pi.
        const float f=power/(2.f*3.141592654f), h=1.f-sun*sun;
        const float beam[4]={f,f*sun*sun,2.f*f*sun*sqrtf(h),2.f*f*h};
        float j[AIR_LAYERS][4], sum[AIR_LAYERS][4]={0};
        for (int z=0;z<AIR_LAYERS;z++) {
            float trans=expf(-b*((AIR_LAYERS-z-.5f)/AIR_LAYERS));
            for (int k=0;k<4;k++) j[z][k]=beam[k]*trans;
        }
        for (int n=2;n<=orders;n++) {
            float next[AIR_LAYERS][4]={0};
            for (int i=0;i<2*AIR_HALF;i++) {
                int down=i<AIR_HALF, a=i%AIR_HALF;
                float mu=down ? angle[a] : -angle[a];
                float w=weight[a], t=expf(-.5f*step/angle[a]);
                float light[3]={0};
                for (int l=0;l<AIR_LAYERS;l++) {
                    int z=down ? AIR_LAYERS-1-l : l;
                    float s[3], mid[3];
                    air_source(mu,j[z],s);
                    for (int m=0;m<3;m++) {
                        mid[m]=s[m]+t*(light[m]-s[m]);
                        light[m]=s[m]+t*(mid[m]-s[m]);
                    }
                    next[z][0]+=w*mid[0];
                    next[z][1]+=w*mu*mu*mid[0];
                    next[z][2]+=w*mu*sqrtf(1.f-mu*mu)*mid[1];
                    next[z][3]+=w*(1.f-mu*mu)*mid[2];
                }
            }
            memcpy(j,next,sizeof(j));
            for (int z=0;z<AIR_LAYERS;z++)
                for (int k=0;k<4;k++) sum[z][k]+=j[z][k];
        }
        for (int i=0;i<AIR_WIDTH;i++) {
            float mu=(float)i/(AIR_WIDTH-1), a=tau/fmaxf(1e-5f,mu);
            float d=fabsf(a-b), s[3];
            // Exact single scatter, including coincident sun/view elevations.
            float scale=a*expf(-fminf(a,b))*(d>0.f ? -expm1f(-d)/d : 1.f);
            air_source(mu,beam,s);
            for (int m=0;m<3;m++) sky[m][i][c]=s[m]*scale;
            if (orders<=1) continue;
            float t=expf(-a/AIR_LAYERS), w=1.f-t;
            for (int z=0;z<AIR_LAYERS;z++,w*=t) {
                air_source(mu,sum[z],s);
                for (int m=0;m<3;m++) sky[m][i][c]+=w*s[m];
            }
        }
    }
}
