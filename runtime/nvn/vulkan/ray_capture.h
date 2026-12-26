#pragma once
#include <stdint.h>
#include <stdbool.h>

// Capture only opaque, verified triangle passes. Both stages remain original
// if their varying layout or camera buffer changes.
bool ray_mixed_pass(uint64_t hash);
bool ray_solid_material(uint64_t albedo);
int ray_capture_slots(uint64_t hash, uint32_t outputs);
char *ray_capture_vertex(const char *source, int slots);
int stone_slot(uint64_t hash);
float stone_height(int slot, uint64_t albedo);
char *ray_capture_geometry(int slots, int stone);

char *world_vertex(const char *source, bool terrain);
// Positive selectors carry slot+1 (+3 for transformed UVs) and one coverage mode.
enum { WORLD_THRESHOLD=8, WORLD_SOLID=16 };
int world_coverage(const char *source, int selector);
char *world_geometry(uint32_t outputs, int kind, int cutout);
char *world_point(const char *source);
char *world_diffuse_probe(const char *source, bool inline_sun);
char *world_inline_sun(const char *source);
