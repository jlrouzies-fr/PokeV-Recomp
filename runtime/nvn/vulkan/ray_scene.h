#pragma once
#include <stdint.h>

// Address remains valid until reset. Zero selects the original GTAO pass.
uint64_t vk_ray_scene_address(void);
void vk_ray_scene_reset(void);
