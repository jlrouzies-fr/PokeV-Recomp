#pragma once
#include <SDL3/SDL.h>

#ifdef __cplusplus
extern "C" {
#endif

// Called on the SDL main thread for the single game window.
void game_window_fullscreen(SDL_Window *window, bool enabled);

#ifdef __cplusplus
}
#endif
