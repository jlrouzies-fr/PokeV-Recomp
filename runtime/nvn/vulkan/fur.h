#pragma once
#include <stdbool.h>
#include <stdint.h>

#define FUR_SHADER_HASH 0x3ae37283c5b5471bull

int starter_material(uint64_t albedo);
float fur_length(uint64_t albedo);
bool fur_sources(uint32_t outputs, const char *vert, const char *frag, char **vs, char **fs);
const char *fur_geometry(void);

#define STARTER_EYE_HASH 0xde30f36c8aa49b6full
bool starter_eye(uint64_t iris, uint64_t base);
char *starter_eye_source(const char *frag);
