#pragma once

// Shared alpha and transmission traversal for all light paths.
#define WORLD_QUERY \
    "layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer Mesh {uvec4 v[];};\n"\
    "#ifdef WORLD_PROXY_DEPTH\n"\
    "mat4 proxyVP;\n"\
    "// A simplified shadow caster can sit in front of the real door or\n"\
    "// cutout. Reject only proxy hits contradicted by camera depth. Use\n"\
    "// the nearest of four reversed-depth samples to guard silhouettes.\n"\
    "bool falseProxy(vec3 point){\n"\
    "    vec4 clip=proxyVP*vec4(point-pc.eye.xyz,1.);\n"\
    "    if(clip.w<=0.||clip.z<=0.||clip.z>=clip.w)return false;\n"\
    "    vec2 uv=clip.xy/clip.w*vec2(.5,-.5)+.5;\n"\
    "    vec2 edge=1./vec2(textureSize(dep,0));\n"\
    "    if(any(lessThan(uv,edge))||any(greaterThan(uv,1.-edge)))return false;\n"\
    "    vec4 z=textureGather(dep,uv,0);\n"\
    "    float closest=max(max(z.x,z.y),max(z.z,z.w));\n"\
    "    return closest>0.&&clip.z>closest*(clip.w*1.0003+.008);\n"\
    "}\n"\
    "#endif\n"\
    "bool trace(vec3 origin,vec3 dir,float limit,bool shadow,out uint tri,out float t,out float visibility){\n"\
    "    visibility=1.;\n"\
    "    Mesh mesh=Mesh(WORLD_MESH);\n"\
    "    uvec2 addr=WORLD_SCENE;\n"\
    "    rayQueryEXT q;\n"\
    "    uint flags=gl_RayFlagsNoOpaqueEXT|(shadow?gl_RayFlagsTerminateOnFirstHitEXT:0u);\n"\
    "    rayQueryInitializeEXT(q,accelerationStructureEXT(addr),flags,255,origin,.003,dir,limit);\n"\
    "    while(rayQueryProceedEXT(q)){\n"\
    "        if(rayQueryGetIntersectionTypeEXT(q,false)!=gl_RayQueryCandidateIntersectionTriangleEXT)continue;\n"\
    "        uint i=3u*uint(rayQueryGetIntersectionPrimitiveIndexEXT(q,false));\n"\
    "#ifdef WORLD_LIVE_ONLY\n"\
    "        if(i>=lastTriangle)continue;\n"\
    "#endif\n"\
    "        vec2 b=rayQueryGetIntersectionBarycentricsEXT(q,false)*8.;\n"\
    "        ivec2 k=clamp(ivec2(b),ivec2(0),ivec2(7));\n"\
    "        if(fract(b.x)+fract(b.y)>1.)k=7-k;\n"\
    "        int j=k.x+8*k.y;\n"\
    "#ifdef WORLD_IGNORE_WATER\n"\
    "        if((mesh.v[i].w>>24)==18u)continue;\n"\
    "#endif\n"\
    "        bool payload=(mesh.v[i].w>>24)==254u;\n"\
    "        if(!payload&&(mesh.v[i+1+(j>>5)].w&(1u<<(j&31)))==0u)continue;\n"\
    "        bool proxy=(mesh.v[i].w>>24)==253u;\n"\
    "#ifdef WORLD_PROXY_DEPTH\n"\
    "        if(proxy&&falseProxy(origin+dir*rayQueryGetIntersectionTEXT(q,false)))continue;\n"\
    "#endif\n"\
    "        float opacity=(mesh.v[i].w>>24)>=251u?1.:unpackUnorm4x8(mesh.v[i].w).a;\n"\
    "        if(!shadow&&opacity<1.){\n"\
    "            float xi=fract(52.982*fract(dot(dir,vec3(19.231,7.17,42.59))+float(i%997u)*.173));\n"\
    "            if(xi>=opacity)continue;\n"\
    "        }\n"\
    "        if(shadow){\n"\
    "            visibility*=1.-opacity;\n"\
    "            if(visibility>.01)continue;\n"\
    "        }\n"\
    "        rayQueryConfirmIntersectionEXT(q);\n"\
    "    }\n"\
    "    if(rayQueryGetIntersectionTypeEXT(q,true)!=gl_RayQueryCommittedIntersectionTriangleEXT)return false;\n"\
    "    tri=3u*uint(rayQueryGetIntersectionPrimitiveIndexEXT(q,true));\n"\
    "    t=rayQueryGetIntersectionTEXT(q,true);\n"\
    "    return true;\n"\
    "}\n"\
    "float sunlit(vec3 origin,vec3 dir){\n"\
    "    uint i;float d,visibility;\n"\
    "    trace(origin,dir,3000.,true,i,d,visibility);\n"\
    "    return visibility;\n"\
    "}\n"
