#pragma once
#include <stdint.h>

// Capture only opaque, verified triangle passes. Both stages remain original
// if their varying layout or camera buffer changes.
int ray_capture_slots(uint64_t hash, uint32_t outputs);
char *ray_capture_vertex(const char *source, int slots);
char *ray_capture_geometry(int slots);
