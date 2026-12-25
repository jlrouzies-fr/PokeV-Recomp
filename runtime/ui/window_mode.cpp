#include "window_mode.h"

void game_window_fullscreen(SDL_Window *w, bool enabled) {
#ifdef _WIN32
    // Keep an ordinary desktop window on the current monitor. Never enter
    // SDL fullscreen or change the display mode on this path.
    static SDL_WindowID active;
    static SDL_Rect saved;
    static bool maximized, resizable;
    const char *opt = SDL_getenv("LARECOMP_BORDERLESS");
    if (opt && SDL_atoi(opt)) {
        SDL_WindowID id = SDL_GetWindowID(w);
        if (!id) return;
        if (enabled) {
            SDL_Rect bounds;
            if (!SDL_GetDisplayBounds(SDL_GetDisplayForWindow(w), &bounds)) return;
            if (active != id) {
                SDL_WindowFlags flags = SDL_GetWindowFlags(w);
                maximized = (flags & SDL_WINDOW_MAXIMIZED) != 0;
                resizable = (flags & SDL_WINDOW_RESIZABLE) != 0;
                if (maximized) {
                    SDL_RestoreWindow(w);
                    SDL_SyncWindow(w);
                }
                SDL_GetWindowPosition(w, &saved.x, &saved.y);
                SDL_GetWindowSize(w, &saved.w, &saved.h);
                active = id;
                SDL_SetWindowResizable(w, false);
                SDL_SetWindowBordered(w, false);
            }
            SDL_SetWindowPosition(w, bounds.x, bounds.y);
            SDL_SetWindowSize(w, bounds.w, bounds.h);
        } else if (active == id) {
            active = 0;
            SDL_SetWindowBordered(w, true);
            SDL_SetWindowResizable(w, resizable);
            SDL_SetWindowSize(w, saved.w, saved.h);
            SDL_SetWindowPosition(w, saved.x, saved.y);
            if (maximized) SDL_MaximizeWindow(w);
        }
        return;
    }
#endif
    SDL_SetWindowFullscreen(w, enabled);
}
