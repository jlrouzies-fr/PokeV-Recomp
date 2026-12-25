#include "ui/window_mode.h"
#include <cassert>
#include <cstdio>

int main() {
    SDL_SetEnvironmentVariable(SDL_GetEnvironment(), "LARECOMP_BORDERLESS", "1", true);
    assert(SDL_Init(SDL_INIT_VIDEO));
    SDL_Window *w = SDL_CreateWindow("Window mode test", 800, 450, SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE);
    assert(w);
    SDL_Rect bounds;
    assert(SDL_GetDisplayBounds(SDL_GetDisplayForWindow(w), &bounds));
    int x, y, width, height;
    for (int i = 0; i < 2; ++i) {
        game_window_fullscreen(w, true);
        game_window_fullscreen(w, true);
        SDL_SyncWindow(w);
        assert(SDL_GetWindowPosition(w, &x, &y));
        assert(SDL_GetWindowSize(w, &width, &height));
        printf("Borderless (%d,%d) %dx%d\n", x, y, width, height);
        assert(x == bounds.x && y == bounds.y && width == bounds.w && height == bounds.h);
        assert(SDL_GetWindowFlags(w) & SDL_WINDOW_BORDERLESS);
        assert(!(SDL_GetWindowFlags(w) & SDL_WINDOW_FULLSCREEN));
        game_window_fullscreen(w, false);
        SDL_SyncWindow(w);
        assert(SDL_GetWindowSize(w, &width, &height));
        assert(width == 800 && height == 450);
        assert(SDL_GetWindowFlags(w) & SDL_WINDOW_RESIZABLE);
        assert(!(SDL_GetWindowFlags(w) & SDL_WINDOW_BORDERLESS));
    }
    SDL_DestroyWindow(w);
    SDL_Quit();
    return 0;
}
