#pragma once
#include <stdbool.h>
#include <stdint.h>

// Optional grass on the two known layered terrain passes. The generated sources
// own their memory. Keep both game stages unchanged when any precondition fails.
bool grass_arrays(uint64_t a, uint64_t b);
bool grass_sources(uint64_t hash, uint32_t outputs, const char *vert, const char *frag,
                   char **out_vert, char **out_frag);
const char *grass_geometry(void);
char *shell_wrap(const char *source, const char *tail);
