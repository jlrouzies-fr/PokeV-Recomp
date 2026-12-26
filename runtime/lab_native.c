// Battle Lab, Scarlet 4.0.0. The game still computes locomotion, contact
// resolution, gravity, root motion and facing. Never write a transform.
#include "rt.h"
#include "hle.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

extern uint64_t renderer_present_count(void);
_Atomic int native_picker, native_overlay, native_pause, native_mode, native_battle, native_x, native_y, native_close;
static int wanted, verbose, armed, group_view;
static uint64_t started;
enum MotionPhase { PENDING, REQUESTED, DISPATCH, FIELD, UNAVAILABLE };
static enum MotionPhase phase;
static uint64_t request_frame, ready_frame;
static uint64_t word(uint64_t a) { return *(const uint64_t *)a; }
static uint32_t u32(uint64_t a) { return *(const uint32_t *)a; }

// Lua 5.4. Match the live prototype and the exact operation, only on the
// script thread. No writes to the filesystem or to the game archive.
typedef struct {
    unsigned line, count, at, dest, expected;
    uint64_t proto;
} Gate;
static Gate gates[] = {
    {357990, 231, 7, 17, 0x01008194},  // field movement update
    {358043, 78, 16, 24, 0x03008114},  // post-physics update
    {365269, 307, 33, 36, 0x0700048d}, // player input
    {130310, 263, 5, 15, 0x0200018d},  // battle trainer's zero-velocity writes
    {365430, 142, 69, 141, 0x0402040d} // keep field buttons (ride, jump, send out) inactive
};
#define NG (sizeof gates / sizeof gates[0])
static uint32_t skip(Gate g) { return 56u | ((16777215u + g.dest - g.at - 1) << 7); }
static uint32_t *site(Gate g) {
    if (!g.proto || u32(g.proto + 44) != g.line || u32(g.proto + 24) != g.count)
        return NULL;
    return (uint32_t *)word(g.proto + 64) + g.at;
}
static void identify(uint64_t ci) {
    for (int depth = 0; ci && word(ci + 16) && depth < 10; ci = word(ci + 16), depth++) {
        if (*(uint16_t *)(ci + 62) & 2)
            continue;
        uint64_t p = word(word(word(ci)) + 24);
        for (unsigned j = 0; j < NG; j++) {
            Gate g = gates[j];
            if (g.proto || u32(p + 44) != g.line || u32(p + 24) != g.count)
                continue;
            g.proto = p;
            uint32_t *op = site(g);
            if (op && *op == g.expected)
                gates[j] = g;
        }
    }
}

static double pos[3], camera_shift[3], original[3], zoom;
static double center_x, center_z, right_x, right_z;
static int have_center;
static double enemy_pos[3];
static uint64_t enemy_frame;
static uint64_t last_pos, cam_frame, changed;
// Reuse the game's normal trainer animation setter for a single call.
// The request redirects the next update. Restore only our own changes,
// including an interrupted request during exit.
#define MOVE_KEY ((6u << 7) | (3u << 16))
static uint32_t motion_jump(unsigned at, unsigned dest) {
    Gate g = gates[3];
    g.at = at;
    g.dest = dest;
    return skip(g);
}
static void restore_motion(void) {
    if (phase != REQUESTED && phase != DISPATCH)
        return;
    uint32_t *op = site(gates[3]);
    if (!op)
        return;
    if (op[0] == motion_jump(5, 56))
        op[0] = skip(gates[3]);
    if (op[55] == MOVE_KEY)
        op[55] = 0x70303;
    if (op[58] == motion_jump(63, 262))
        op[58] = 0x500020b;
}
void native_toggle(int battle) {
    if (native_battle)
        restore_motion();
    wanted = battle;
    phase = PENDING;
    request_frame = ready_frame = 0;
    if (!battle && native_battle) {
        for (unsigned j = 0; j < NG; j++) {
            uint32_t *op = site(gates[j]);
            if (op && *op == skip(gates[j]))
                *op = gates[j].expected;
        }
        LOG("[native] restored field and battle scripts\n");
    }
    native_battle = native_x = native_y = native_close = 0;
    have_center = armed = 0;
    native_picker = 0;
    enemy_frame = 0;
    started = renderer_present_count();
    changed = cam_frame = 0;
    zoom = 0;
}
static void enable(void) {
    if (!wanted || native_battle)
        return;
    for (unsigned j = 0; j < NG; j++) {
        uint32_t *op = site(gates[j]);
        if (!op || *op != gates[j].expected)
            return;
    }
    for (unsigned j = 0; j < NG; j++)
        *site(gates[j]) = skip(gates[j]);
    native_battle = 1;
    LOG("[native] field controller enabled at %llu\n", (unsigned long long)renderer_present_count());
}
RT_ON_RESET(lab_native_reset) {
    for (unsigned j = 0; j < NG; j++)
        gates[j].proto = 0;
    native_picker = native_overlay = native_pause = 0;
    native_mode = native_battle = native_x = native_y = native_close = wanted = 0;
    have_center = armed = 0;
    phase = PENDING;
    request_frame = ready_frame = 0;
    last_pos = enemy_frame = cam_frame = changed = 0;
}
static uint8_t *vec3(uint64_t a) {
    if ((*(uint8_t *)(a + 8) & 15) != 5)
        return NULL;
    uint64_t t = word(a);
    if (u32(t + 12) < 3)
        return NULL;
    uint8_t *v = (void *)word(t + 16);
    for (int j = 0; j < 3; j++)
        if (v[16 * j + 8] != 19)
            return NULL;
    return v;
}
// Each point constrains each axis of camera translation to an interval
// that grows with camera distance. Intersect the intervals and back up
// only far enough for the subjects to fit. All lengths are world units.
typedef struct {
    double low, high, neg, positive;
} FitAxis;
static FitAxis axis(double neg, double positive) { return (FitAxis){-INFINITY, INFINITY, neg, positive}; }
static void include_point(FitAxis *axis, double point, double depth) {
    axis->low = fmax(axis->low, point - depth * axis->positive);
    axis->high = fmin(axis->high, point + depth * axis->neg);
}
static double distance_for(FitAxis a) { return (a.low - a.high) / (a.neg + a.positive); }
static double closest_fit(FitAxis a, double distance, double preferred) {
    return fmax(a.low - distance * a.positive, fmin(a.high + distance * a.neg, preferred));
}
static void subject(FitAxis *h, FitAxis *v, double x, double y, double z, double pitch, double horizontal) {
    double across = x * right_x + z * right_z;
    double along = x * right_z - z * right_x;
    double depth = along * horizontal + y * pitch;
    include_point(h, across, depth);
    include_point(v, y * horizontal - along * pitch, depth);
}
static void fit_group(const double *delta, const double *enemy, double pitch, double horizontal, double base,
                      double *shift, double *extension) {
    FitAxis h = axis(.76 / 1.325, .43 / 1.325), v = axis(.48 / 2.355, .73 / 2.355);
    for (int k = -1; k <= 1; k += 2) {
        subject(&h, &v, delta[0], delta[1] + k * .86, delta[2], pitch, horizontal);
        // Keep both sides of the field visible, even between label updates.
        subject(&h, &v, k * enemy[0], -.9, k * enemy[2], pitch, horizontal);
        subject(&h, &v, k * enemy[0], fmax(.4, enemy[1]), k * enemy[2], pitch, horizontal);
    }
    double distance = fmax(base, fmax(distance_for(h), distance_for(v)) * 1.065);
    // Reserve room for the nameplate and the grass at a low angle.
    // These are lower bounds on eye-to-subject depth, not orbit radius.
    double nearest = (delta[0] * right_z - delta[2] * right_x) * horizontal + delta[1] * pitch;
    nearest = fmin(nearest, -fabs(enemy[0] * right_z - enemy[2] * right_x) * horizontal);
    distance = fmax(distance, 4.1 - nearest);
    double sx = closest_fit(h, distance, (delta[0] * right_x + delta[2] * right_z) * .36);
    double sy = closest_fit(v, distance, -.18);
    shift[0] = right_x * sx - right_z * pitch * sy;
    shift[1] = horizontal * sy;
    shift[2] = right_z * sx + right_x * pitch * sy;
    // Sliding the target along the viewing ray leaves projection unchanged.
    // Keep the obstruction sweep centred above the slope between the actors.
    double depth = (delta[0] * right_z - delta[2] * right_x) * horizontal + delta[1] * pitch;
    double slide = fmax(base - distance, .48 * depth);
    if (pitch < -.1) {
        double floor = .48 * delta[1] - .22;
        slide = fmax(base - distance, fmin(slide, (floor - shift[1]) / pitch));
    }
    shift[0] += slide * horizontal * right_z;
    shift[1] += slide * pitch;
    shift[2] -= slide * horizontal * right_x;
    *extension = fmax(0., fmin(42., distance + slide) / base - 1.);
}
// The battle orbit uses an eye and a target. Pass them through Scarlet's
// own obstruction check. Restore the shared target after the look vector
// has been calculated, so later frames never accumulate our offset.
static void orbit(uint64_t prev, uint64_t frame) {
    uint8_t *eye = vec3(word(prev) + 32), *at = vec3(word(prev) + 48);
    if (!eye || !at || frame - last_pos > 4 || changed || !last_pos)
        return;
    double delta[3], radius = 0;
    for (int i = 0; i < 3; i++) {
        delta[i] = pos[i] - *(double *)(at + i * 16) + (i == 1 ? .86 : 0);
        radius += delta[i] * delta[i];
    }
    if (!isfinite(radius) || radius > 1600)
        return;
    if (frame - cam_frame > 5) {
        memset(camera_shift, 0, sizeof camera_shift);
        zoom = 0;
    }
    cam_frame = frame;
    // Use the unmodified orbit for the stick basis. A gentle limit stops
    // the field streaming away during a battle. Never teleport the actor.
    double dx = *(double *)at - *(double *)eye;
    double dz = *(double *)(at + 32) - *(double *)(eye + 32);
    double len = hypot(dx, dz);
    if (len > .1) {
        center_x = *(double *)at;
        center_z = *(double *)(at + 32);
        right_x = -dz / len;
        right_z = dx / len;
        have_center = 1;
    }
    int close = native_close;
    if (!group_view && len > .1) {
        // Keep the original battle center for the movement boundary only.
        // Match field framing by aiming slightly above the trainer's chest.
        double dy = *(double *)(eye + 16) - *(double *)(at + 16);
        double slope = fmin(1.35, fmax(.13, dy / len));
        double distance = close ? 3.8 : 4.95;
        double scale = distance / hypot(len, len * slope);
        double arm[] = {-dx * scale, len * slope * scale, -dz * scale};
        for (int i = 0; i < 3; i++) {
            original[i] = *(double *)(at + i * 16);
            double aim = pos[i] + (i == 1 ? 1.02 : 0.);
            *(double *)(eye + i * 16) = aim + arm[i];
            *(double *)(at + i * 16) = aim;
        }
        changed = (uint64_t)at;
        return;
    }
    double side = delta[0] * right_x + delta[2] * right_z;
    double approach = delta[0] * right_z - delta[2] * right_x;
    // Leave room for the bottom-right command list as the trainer
    // approaches the camera on its right.
    double focus = .48 + fmin(.18, fmax(0., (side - 1.) * .038)) + fmin(.09, fmax(0., -approach * .025));
    double extension = close ? -.08 : fmin(1.6, .11 * sqrt(radius));
    double target[3], enemy[3];
    for (int i = 0; i < 3; i++) {
        target[i] = (close ? .9 : focus) * delta[i];
        enemy[i] = enemy_pos[i] - *(double *)(at + i * 16);
    }
    double dy = *(double *)(at + 16) - *(double *)(eye + 16);
    double base = hypot(len, dy), span = hypot(enemy[0], enemy[2]);
    int fit =
        enemy_frame && frame - enemy_frame < 180 && span > 1 && span < 5 && fabs(enemy[1]) < 3 && base > 1 && len > .1;
    // A ground-level orbit puts tall grass between both fighters.
    // Raise the eye slightly on the far side of the battle.
    if (!close && fit) {
        double slope = .38 + .25 * fmin(1., hypot(delta[0], delta[2]) / 11.);
        if (dy > -len * slope) {
            dy = -len * slope;
            *(double *)(eye + 16) = *(double *)(at + 16) - dy;
            base = hypot(len, dy);
        }
    }
    if (!close && fit)
        fit_group(delta, enemy, dy / base, len / base, base, target, &extension);
    if (verbose && frame % 20 == 0)
        LOG("[fit] %llu %d enemy %.2f %.2f %.2f base %.2f extension %.2f\n", frame, fit, enemy[0], enemy[1], enemy[2],
            base, extension);
    zoom += (extension > zoom ? .46 : .18) * (extension - zoom);
    for (int i = 0; i < 3; i++) {
        double a = *(double *)(eye + i * 16), b = *(double *)(at + i * 16);
        original[i] = b;
        camera_shift[i] += (target[i] - camera_shift[i]) * .21;
        *(double *)(eye + i * 16) = a + camera_shift[i] + zoom * (a - b);
        *(double *)(at + i * 16) = b + camera_shift[i];
    }
    changed = (uint64_t)at;
}
static double movement(double *px, double *py, uint64_t frame) {
    double x = *px, y = *py;
    double mag = hypot(x, y), gain = mag > 6200 ? fmin(1, (mag - 6200) / 26567.) / mag : 0;
    if (native_picker || native_overlay || native_pause)
        armed = 0;
    else if (mag < 6200)
        armed = 1;
    // A held stick must not slide the actor while its battle pose is active.
    if (!armed || frame - started < 90 || phase != FIELD || frame < ready_frame || !last_pos || frame - last_pos > 8)
        gain = 0;
    if (have_center && gain > 0) {
        double dx = pos[0] - center_x, dz = pos[2] - center_z;
        double radius = hypot(dx, dz);
        if (radius > 11) {
            double sx = (dx * right_x + dz * right_z) / radius;
            double sy = (dx * right_z - dz * right_x) / radius;
            double outward = fmax(0., x * sx + y * sy) * fmin(1., (radius - 11.) * .5);
            x -= sx * outward;
            y -= sy * outward;
        }
    }
    *px = x;
    *py = y;
    return gain;
}
// Lua 5.4 global string table. Only borrow a short string from the
// current state for the next instruction on the script thread.
static uint64_t field_name(uint64_t L) {
    uint64_t g = word(L + 24);
    uint64_t list = word(g + 48);
    unsigned count = u32(g + 56), size = u32(g + 60);
    if (!size || size > 4194304 || (size & (size - 1)) || !list || count > size * 2)
        return 0;
    for (unsigned i = 0; i < size; i++) {
        uint64_t t = word(list + 8ull * i);
        for (unsigned j = 0; t && j < 128; j++, t = word(t + 16)) {
            if (*(uint8_t *)(t + 11) == 13 && !memcmp((void *)(t + 24), "field_trigger", 13))
                return t;
        }
    }
    return 0;
}

void lab_trace(uint64_t L, uint64_t fn, uint64_t ci, uint64_t n) {
    // Avoid inspecting every Lua frame during a fight. These are the
    // observed Scarlet 4.0.0 native calls for the script sites below.
    int picker_call = fn == 0x7000d535f0ull || fn == 0x7000e33210ull || fn == 0x7000e508a0ull;
    int discover = fn == 0x7000d64410ull || fn == 0x70019776c0ull;
    if (fn != 0x7000ceea10ull && fn != 0x7000f3fea0ull && !discover && fn != 0x7001975680ull &&
        (!native_battle || (!picker_call && fn != 0x7002428da0ull && fn != 0x7001ac2760ull && fn != 0x7002411b20ull)))
        return;
    uint64_t prev = word(ci + 16);
    if (!prev || !word(prev + 16) || (*(uint16_t *)(prev + 62) & 2))
        return;
    if (!native_battle && discover) {
        int pending = wanted;
        for (unsigned j = 0; j < NG && !pending; j++)
            pending = !gates[j].proto;
        if (pending)
            identify(prev);
        if (wanted)
            enable();
    }
    uint64_t frame = renderer_present_count();
    uint64_t p = word(word(word(prev)) + 24);
    unsigned line = u32(p + 44), pc = (word(prev + 32) - word(p + 64)) / 4 - 1;
    if (native_battle && line == 365430 && pc == 29 && fn == 0x7000d64410ull) {
        if (phase == PENDING && frame >= started + 90 && cam_frame && frame - cam_frame < 5) {
            uint32_t *op = site(gates[3]);
            if (op && op[0] == skip(gates[3]) && op[51] == 0x600020d && op[53] == 0x2020244 && op[55] == 0x70303 &&
                op[56] == 0x80000381 && op[57] == 0x1040244 && op[58] == 0x500020b && op[257] == 0x10247 &&
                field_name(L)) {
                op[0] = motion_jump(5, 56);
                phase = REQUESTED;
                request_frame = frame;
            } else {
                phase = UNAVAILABLE;
                LOG("[motion] unsupported animation site or field key\n");
            }
        } else if (phase == DISPATCH || (phase == REQUESTED && frame > request_frame + 6)) {
            restore_motion();
            phase = phase == DISPATCH ? FIELD : UNAVAILABLE;
            if (phase == FIELD)
                ready_frame = frame + 3;
        }
    }
    if (native_battle && line == 130310 && p == gates[3].proto) {
        if (phase == REQUESTED && pc == 58 && fn == 0x7000ceea10ull) {
            uint32_t *op = site(gates[3]);
            op[0] = skip(gates[3]);
            uint64_t key = field_name(L);
            if (key) {
                // r3 is below the result slot and unused by the setter.
                uint64_t slot = word(prev) + 16 * 4;
                *(uint64_t *)slot = key;
                *(uint8_t *)(slot + 8) = 0x44;
                op[55] = MOVE_KEY;
                op[58] = motion_jump(63, 262);
                phase = DISPATCH;
            } else {
                phase = UNAVAILABLE;
            }
        } else if (phase == DISPATCH && pc == 62 && fn == 0x7000f3fea0ull) {
            if (verbose)
                LOG("[motion] field trigger delivered at %llu\n", frame);
        }
    }
    if (picker_call && line == 136781 && u32(p + 24) == 225 && native_battle) {
        extern int lab_picker_state(uint64_t);
        int state = lab_picker_state(word(prev) + 16);
        static int before = -2;
        if (verbose && before != state)
            LOG("[picker] %llu %d pc %u fn %llx\n", frame, state, pc, fn);
        before = state;
        // State 7 hides the ball shortcut while choosing a move.
        native_picker = state >= 2 && state != 7 && state != 6;
    }
    if (line == 365430 && pc == 29 && fn == 0x7000d64410ull && native_battle && n == 2) {
        double x = native_x, y = native_y;
        double gain = movement(&x, &y, frame);
        uint64_t v = word(L + 16) - 32;
        if (*(uint8_t *)(v + 8) == 19 && *(uint8_t *)(v + 24) == 19) {
            *(double *)v = x * gain;
            *(double *)(v + 16) = y * gain;
        }
    }
    if (line == 127364 && pc == 61 && fn == 0x7002428da0ull && n == 3 && native_battle) {
        uint64_t up = word(prev + 16);
        if (!word(up + 16) || (*(uint16_t *)(up + 62) & 2))
            return;
        uint64_t parent = word(word(word(up)) + 24);
        if (u32(parent + 44) != 138649)
            return;
        uint64_t v = word(L + 16) - 48;
        for (int i = 0; i < 3; i++)
            if (*(uint8_t *)(v + 16 * i + 8) != 19 || !isfinite(*(double *)(v + 16 * i)))
                return;
        for (int i = 0; i < 3; i++)
            enemy_pos[i] = *(double *)(v + i * 16);
        enemy_frame = frame;
    }
    if (line == 254680 && n == 3 && fn == 0x7001975680ull) {
        uint64_t up = word(prev + 16);
        if (!word(up + 16) || (*(uint16_t *)(up + 62) & 2))
            return;
        uint64_t parent = word(word(word(up)) + 24);
        if (u32(parent + 44) != 357941)
            return;
        uint64_t v = word(L + 16) - 48;
        for (int i = 0; i < 3; i++)
            if (*(uint8_t *)(v + 16 * i + 8) != 19 || !isfinite(*(double *)(v + 16 * i)))
                return;
        for (int i = 0; i < 3; i++)
            pos[i] = *(double *)(v + i * 16);
        last_pos = frame;
        if (verbose && frame % 10 == 0)
            LOG("[position] %llu %.3f %.3f %.3f\n", frame, pos[0], pos[1], pos[2]);
    }
    if (line == 123523 && pc == 224 && fn == 0x7002411b20ull && changed) {
        uint8_t *at = vec3(word(prev) + 16 * 16);
        if (verbose && at && frame % 20 == 0) {
            uint8_t *eye = vec3(word(prev) + 15 * 16);
            if (eye)
                LOG("[pose] %llu %.3f %.3f %.3f %.3f %.3f %.3f %.2f %.2f %.2f\n", frame, *(double *)eye,
                    *(double *)(eye + 16), *(double *)(eye + 32), *(double *)at, *(double *)(at + 16),
                    *(double *)(at + 32), pos[0], pos[1], pos[2]);
        }
        if ((uint64_t)at == changed)
            for (int i = 0; i < 3; i++)
                *(double *)(at + i * 16) = original[i];
        changed = 0;
    }
    if (line == 123961 && native_battle && fn == 0x7001ac2760ull && pc == 5)
        orbit(prev, frame);
}
void native_init(void) {
    group_view = getenv("LAB_GROUP_VIEW") != NULL;
    verbose = getenv("LAB_TRACE") != NULL;
}
