#pragma once

// Shared alpha and transmission traversal for all light paths.
#define WORLD_QUERY \
    "layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer Mesh {uvec4 v[];};\n"\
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
    "        bool emissive=(mesh.v[i].w>>24)==254u;\n"\
    "        if(!emissive&&(mesh.v[i+1+(j>>5)].w&(1u<<(j&31)))==0u)continue;\n"\
    "        float opacity=emissive?1.:unpackUnorm4x8(mesh.v[i].w).a;\n"\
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
