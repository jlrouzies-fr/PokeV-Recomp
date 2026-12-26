#pragma once
#include <stdlib.h>
#include <string.h>

// Flat preorder tree. Positive w identifies a source. Negative w skips
// directly to the row after a missed subtree. At most 2*n-1 rows fit
// the 11-bit count in pc.opts.y for the game's 1024 source slots.
typedef float WorldLight[8];

static int light_compare(const void *a, const void *b, unsigned k) {
    float x=((const float *)a)[k], y=((const float *)b)[k];
    return (x>y)-(x<y);
}
static int light_x(const void *a,const void *b) { return light_compare(a,b,0); }
static int light_y(const void *a,const void *b) { return light_compare(a,b,1); }
static int light_z(const void *a,const void *b) { return light_compare(a,b,2); }

static unsigned world_light_tree(WorldLight *rows, unsigned pos, WorldLight *src, unsigned n) {
    if (n<=4) {
        memcpy(rows+pos,src,n*sizeof(*src));
        return pos+n;
    }
    float *box=rows[pos++];
    for (unsigned k=0;k<3;k++) {
        box[k]=src[0][k]-src[0][3];
        box[k+4]=src[0][k]+src[0][3];
        for (unsigned i=1;i<n;i++) {
            float lo=src[i][k]-src[i][3], hi=src[i][k]+src[i][3];
            if (lo<box[k]) box[k]=lo;
            if (hi>box[k+4]) box[k+4]=hi;
        }
    }
    float x=box[4]-box[0], y=box[5]-box[1], z=box[6]-box[2];
    qsort(src,n,sizeof(*src),x>=y && x>=z ? light_x : y>=z ? light_y : light_z);
    pos=world_light_tree(rows,pos,src,n/2);
    pos=world_light_tree(rows,pos,src+n/2,n-n/2);
    box[3]=-(float)pos;
    box[7]=0;
    return pos;
}
