#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <math.h>

typedef struct {
    float eye[3], right[3];
    uint64_t frame;
} RayView;

static inline bool ray_view_update(RayView *view, uint64_t frame, const float *pc) {
    float len2 = 0;
    for (int i = 0; i < 3; i++) {
        if (!isfinite(pc[16 + i])) return false;
        len2 += pc[i] * pc[i];
    }
    if (!isfinite(len2) || len2 < 1e-10f) return false;
    float inv = 1.0f / sqrtf(len2);
    for (int i = 0; i < 3; i++) {
        view->eye[i] = pc[16 + i];
        view->right[i] = pc[i] * inv;
    }
    view->frame = frame;
    return true;
}

static inline float ray_distance2(const RayView *a, const RayView *b) {
    float sum = 0;
    for (int i = 0; i < 3; i++) {
        float d = a->eye[i] - b->eye[i];
        sum += d * d;
    }
    return sum;
}

// Keep the last complete scene while a new one builds. Walking four units,
// turning about 35 degrees, or streaming new objects eventually refreshes it.
static inline bool ray_needs_refresh(const RayView *last, const RayView *now) {
    if (!now->frame || now->frame <= last->frame) return false;
    if (!last->frame) return true;
    uint64_t age = now->frame - last->frame;
    if (age < 24) return false;
    float dot = 0;
    for (int i = 0; i < 3; i++) dot += last->right[i] * now->right[i];
    return age >= 240 || dot < .82f || ray_distance2(last, now) >= 16;
}
