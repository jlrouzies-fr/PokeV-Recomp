#pragma once

// Shared GGX, finite light sampling and visibility for primary and reflected surfaces.
#define WORLD_BRDF_GLSL \
            "vec3 fresnel(vec3 f,float vh){\n"\
            "    return f+(1.-f)*pow(1.-clamp(vh,0.,1.),5.);\n"\
            "}\n"\
            "float smithRoot(float c,float a2){return sqrt(c*c*(1.-a2)+a2);}\n"\
            "// Visible GGX normals via a spherical cap in stretched view space.\n"\
            "// The BRDF / sampling density reduces to Fresnel * G2 / G1(V).\n"\
            "vec3 glossyDirection(mat3 basis,vec3 V,float alpha,vec3 f,vec2 xi,out vec3 weight){\n"\
            "    vec3 v=transpose(basis)*V;\n"\
            "    vec3 s=normalize(vec3(v.xy*alpha,max(v.z,1e-6)));\n"\
            "    float z=1.-xi.x*(1.+s.z), phi=6.2831853*xi.y;\n"\
            "    vec3 h=s+vec3(sqrt(max(0.,1.-z*z))*vec2(cos(phi),sin(phi)),z);\n"\
            "    vec3 H=basis*normalize(vec3(h.xy*alpha,max(h.z,1e-7)));\n"\
            "    vec3 D=reflect(-V,H);\n"\
            "    float nl=max(dot(basis[2],D),0.),nv=max(v.z,0.),a2=alpha*alpha;\n"\
            "    float sv=smithRoot(nv,a2);\n"\
            "    weight=fresnel(f,dot(V,H))*(nl*(nv+sv)/max(1e-8,nl*sv+nv*smithRoot(nl,a2)));\n"\
            "    return D;\n"\
            "}\n"\
            "vec3 microfacet(vec3 N,vec3 V,vec3 L,vec3 f,float alpha){\n"\
            "    vec3 H=normalize(V+L);\n"\
            "    float nv=max(0.,dot(N,V)),nl=max(0.,dot(N,L)),nh=clamp(dot(N,H),0.,1.);\n"\
            "    float a2=alpha*alpha,b=(1.-nh*nh)+nh*nh*a2;\n"\
            "    float G=.5/max(1e-6,nl*smithRoot(nv,a2)+nv*smithRoot(nl,a2));\n"\
            "    return fresnel(f,dot(V,H))*(a2*G/(3.14159265*b*b));\n"\
            "}\n"\
            "// Sample the subtended cone uniformly. Normalize by its projected\n"\
            "// solid angle so a facing diffuse plane keeps the point irradiance.\n"\
            "vec3 sphereSample(vec3 axis,float d,float radius,vec2 xi,out float t,out float factor){\n"\
            "    float r=min(radius,.99*d);\n"\
            "    float s=r/d;\n"\
            "    float edge=sqrt(max(0.,1.-s*s));\n"\
            "    float cap=s*s/(1.+edge);\n"\
            "    float u=xi.x*cap;\n"\
            "    float cosine=1.-u,sine=sqrt(u*(2.-u));\n"\
            "    float phi=6.2831853*xi.y;\n"\
            "    vec3 T=normalize(cross(axis,abs(axis.y)<.98?vec3(0,1,0):vec3(1,0,0)));\n"\
            "    vec3 D=axis*cosine+sine*(cos(phi)*T+sin(phi)*cross(axis,T));\n"\
            "    t=d*cosine-sqrt(max(0.,r*r-d*d*sine*sine));\n"\
            "    factor=2./(1.+edge);\n"\
            "    return D;\n"\
            "}\n"\
            "float random01(inout uint state);\n"\
            "vec3 localLight(vec3 P,vec3 N,vec3 diffuse,vec3 V,vec3 f,float alpha,float radius,inout uint rng){\n"\
            "    vec3 sum=vec3(0);\n"\
            "    int count=WORLD_LIGHT_COUNT;\n"\
            "    for(int i=0;i<count;i++){\n"\
            "        vec4 pt=texelFetch(emitters,ivec2(0,i),0);\n"\
            "        if(pt.w<0.){\n"\
            "            vec3 hi=texelFetch(emitters,ivec2(1,i),0).xyz;\n"\
            "            if(any(lessThan(P,pt.xyz))||any(greaterThan(P,hi)))i=int(-pt.w)-1;\n"\
            "            continue;\n"\
            "        }\n"\
            "        vec3 delta=pt.xyz-P;\n"\
            "        float d2=dot(delta,delta);\n"\
            "        if(d2>=pt.w*pt.w||d2<.0004||dot(N,delta)<=-radius)continue;\n"\
            "        vec4 power=texelFetch(emitters,ivec2(1,i),0);\n"\
            "        float d=sqrt(d2),fade=1.-d/pt.w;\n"\
            "        vec3 L=delta/d;\n"\
            "        float falloff=power.w>0.?min(1.,power.w*power.w/d2):1./d2;\n"\
            "        float limit=d,scale=1.;\n"\
            "        if(radius>0.){\n"\
            "            vec2 xi;\n"\
            "            xi.x=random01(rng);xi.y=random01(rng);\n"\
            "            L=sphereSample(L,d,radius,xi,limit,scale);\n"\
            "        }\n"\
            "        float nl=dot(N,L);\n"\
            "        if(nl<=0.)continue;\n"\
            "        uint id;float dist,visible=1.;\n"\
            "        if(limit>.013)trace(P,L,limit-.01,true,id,dist,visible);\n"\
            "        falloff*=scale;\n"\
            "        vec3 brdf=diffuse/3.14159265;\n"\
            "        if(alpha>0.)brdf+=microfacet(N,V,L,f,alpha);\n"\
            "        sum+=brdf*power.rgb*(visible*nl*falloff*fade);\n"\
            "    }\n"\
            "    return sum;\n"\
            "}\n"\
            "float random01(inout uint state){\n"\
            "    state=state*747796405u+2891336453u;\n"\
            "    uint word=((state>>((state>>28u)+4u))^state)*277803737u;\n"\
            "    return float((word>>22u)^word)*2.3283064e-10;\n"\
            "}\n"
