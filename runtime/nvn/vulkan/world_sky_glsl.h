#pragma once
#define WORLD_SKY_GLSL \
            "vec3 airRow(int i,int row,float f){\n"\
            "    return mix(texelFetch(scattered,ivec2(i,row),0).rgb,texelFetch(scattered,ivec2(i+1,row),0).rgb,f);\n"\
            "}\n"\
            "vec3 airLight(vec3 D,vec3 L){\n"\
            "    float u=clamp(D.y,0.,1.)*256.;\n"\
            "    int i=min(255,int(u));\n"\
            "    float f=u-float(i);\n"\
            "    float c=clamp(dot(D.xz,L.xz)*inversesqrt(max(1e-16,dot(D.xz,D.xz)*dot(L.xz,L.xz))),-1.,1.);\n"\
            "    vec3 a=airRow(i,0,f), b=airRow(i,1,f), d=airRow(i,2,f);\n"\
            "    return max(vec3(0.),a+b*c+d*(2.*c*c-1.));\n"\
            "}\n"
