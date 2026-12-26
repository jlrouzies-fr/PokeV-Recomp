#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>
void vk_ray_remember_color(VkImageView dep,VkImageView albedo,VkImageView surface,VkImageView normals,unsigned flags,const float *inverse);

extern bool vk_ray_sun, vk_ray_ao;

// Zero selects the original GTAO pass. Scene retirement follows the timeline.
uint64_t vk_ray_scene_address(const float *camera,VkImageView depth);
bool vk_ray_capture_due(uint64_t frame);
void vk_ray_scene_reset(void);

extern bool vk_ray_world;
extern uint64_t vk_world_from, vk_world_pair;
uint64_t vk_ray_vertices(void);
uint64_t vk_ray_mesh_lights(void);
uint32_t vk_ray_history_first(void);
