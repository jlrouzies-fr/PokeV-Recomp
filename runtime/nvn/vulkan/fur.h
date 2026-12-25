#pragma once
#include <stdbool.h>
#include <stdint.h>

#define FUR_SHADER_HASH 0x3ae37283c5b5471bull

float fur_length(uint64_t albedo);
bool fur_sources(uint32_t outputs, const char *vert, const char *frag, char **vs, char **fs);
const char *fur_geometry(void);
