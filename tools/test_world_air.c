#include "../runtime/nvn/vulkan/world_air.h"
#include <assert.h>
#include <stdio.h>

static double flux(WorldSky sky, int c) {
    double sum=0;
    for (int i=1;i<AIR_WIDTH;i++)
        sum+=(i==AIR_WIDTH-1 ? .5 : 1.)*i*sky[0][i][c];
    return 2.*3.141592653589793*sum/((AIR_WIDTH-1)*(AIR_WIDTH-1));
}

int main(void) {
    WorldSky first, multi, reference;
    float air[7]={1,1,1,0,.043f,.1f,.244f};
    world_sky(multi,air,5);
    for (int c=0;c<3;c++) assert(!flux(multi,c));
    for (int sample=1;sample<=20;sample++) {
        air[3]=sample*.05f;
        world_sky(first,air,1);
        world_sky(multi,air,5);
        world_sky(reference,air,12);
        for (int c=0;c<3;c++) {
            double sun=air[3], b=air[4+c]/sun;
            double f=flux(first,c), g=flux(multi,c), r=flux(reference,c);
            assert(f<g && g<=r+1e-7 && r+sun*exp(-b)<=sun);
            assert(r-g<.003*r);
            if (sample==10) printf("sky channel %d: single %.6f multi %.6f reference %.6f\n",c,f,g,r);
            for (int i=0;i<AIR_WIDTH;i++) {
                double mu=i/(double)(AIR_WIDTH-1), a=air[4+c]/fmax(mu,1.e-5);
                double d=fabs(a-b), scale=a*exp(-fmin(a,b))*(d>0 ? -expm1(-d)/d : 1);
                for (int k=-8;k<=8;k++) {
                    double x=k/8., y=2*x*x-1;
                    double dot=mu*sun+sqrt((1-mu*mu)*(1-sun*sun))*x;
                    double expected=scale*3./(16.*3.141592653589793)*(1+dot*dot);
                    double one=first[0][i][c]+x*first[1][i][c]+y*first[2][i][c];
                    double all=multi[0][i][c]+x*multi[1][i][c]+y*multi[2][i][c];
                    assert(fabs(one-expected)<1e-6 && all>=one && one>=0);
                }
            }
        }
    }
    air[0]=air[1]=air[2]=0;
    world_sky(multi,air,5);
    for (int c=0;c<3;c++) assert(!flux(multi,c));
    return 0;
}
