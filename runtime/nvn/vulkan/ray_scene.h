#pragma once
#include <stdbool.h>
#include <stdint.h>

// Zero selects the original GTAO pass. Scene retirement follows the timeline.
uint64_t vk_ray_scene_address(const float *camera);
bool vk_ray_capture_due(uint64_t frame);
void vk_ray_scene_reset(void);
