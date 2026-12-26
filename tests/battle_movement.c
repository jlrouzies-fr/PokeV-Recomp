#include "../runtime/lab_native.c"
#include <assert.h>

int lab_picker_state(uint64_t slot) { return 1; }
uint64_t renderer_present_count(void) { return 1000; }
static uint64_t fake[NG][10];
static uint32_t code[NG][320];

static void checks(void) {
    int cases = 0;
    for (int angle = 0; angle < 360; angle += 5) {
        right_x = cos(angle * .017453293);
        right_z = sin(angle * .017453293);
        for (int lens = 0; lens < 3; lens++)
            for (int grade = -1; grade <= 1; grade++)
                for (int p = -9; p <= 1; p++) {
                    double base = lens == 0 ? 3.5 : lens == 1 ? 5. : 10.63;
                    double pitch = p * .1, horizontal = sqrt(1 - pitch * pitch);
                    for (int az = 0; az < 360; az += 15)
                        for (int r = 1; r <= 13; r += 3) {
                            double delta[] = {r * cos(az * .017453293), r * grade * .28, r * sin(az * .017453293)};
                            double enemy[] = {-2.95, .68, .14}, shift[3], ext;
                            fit_group(delta, enemy, pitch, horizontal, base, shift, &ext);
                            for (int k = -1; k <= 1; k += 2)
                                for (int i = -1; i <= 1; i++) {
                                    double x = (i ? i * enemy[0] : delta[0]) - shift[0];
                                    double z = (i ? i * enemy[2] : delta[2]) - shift[2];
                                    double y = (i ? (k > 0 ? .68 : -.9) : delta[1] + k * .86) - shift[1];
                                    double along = x * right_z - z * right_x;
                                    double depth = base * (1 + ext) + along * horizontal + y * pitch;
                                    double u = 1.325 * (x * right_x + z * right_z) / depth;
                                    double v = 2.355 * (y * horizontal - along * pitch) / depth;
                                    assert(depth > 0 && isfinite(depth));
                                    assert(u >= -.76001 && u <= .43001);
                                    assert(v >= -.48001 && v <= .73001);
                                }
                            cases++;
                        }
                }
    }
    printf("Optional group camera passed %d poses\n", cases);
    double x = 0, y = 0;
    started = 1000;
    last_pos = 1000;
    assert(!movement(&x, &y, 1010));
    x = 32767;
    assert(!movement(&x, &y, 1090)); // stale position must stop input
    last_pos = 1089;
    assert(!movement(&x, &y, 1089));
    phase = PENDING;
    assert(!movement(&x, &y, 1090));
    phase = REQUESTED;
    assert(!movement(&x, &y, 1090));
    phase = DISPATCH;
    assert(!movement(&x, &y, 1090));
    phase = FIELD;
    ready_frame = 1091;
    assert(!movement(&x, &y, 1090));
    assert(movement(&x, &y, 1091) > 0);
    last_pos = 1100;
    _Atomic int *modal[] = {&native_overlay, &native_pause, &native_picker};
    for (size_t n = 0; n < 3; n++) {
        *modal[n] = 1;
        assert(!movement(&x, &y, 1100));
        *modal[n] = 0;
        assert(!movement(&x, &y, 1101));
        x = 0;
        assert(!movement(&x, &y, 1102));
        x = 32767;
        assert(movement(&x, &y, 1103) > 0);
    }
    have_center = 1;
    right_x = 1;
    right_z = 0;
    pos[0] = 13;
    movement(&x, &y, 1104);
    assert(x == 0);
    x = -32767;
    assert(movement(&x, &y, 1105) > 0 && x < 0);
    for (int i = 0; i < 360; i++) {
        right_x = cos(i * .017453293);
        right_z = sin(i * .017453293);
        for (int j = 0; j < 360; j++) {
            pos[0] = 13.1 * cos(j * .017453293);
            pos[2] = 13.1 * sin(j * .017453293);
            x = 22000;
            y = 19500;
            movement(&x, &y, 1106);
            double dx = right_x * x + right_z * y, dz = right_z * x - right_x * y;
            assert(dx * pos[0] + dz * pos[2] < .000001);
        }
    }
    puts("Entry, menu handoff and 129600 boundary directions passed");
}
// A small Lua stack fixture exercises both callbacks without game assets.
typedef struct {
    double number;
    uint64_t type;
} LabNum;
typedef struct {
    uint64_t header[2];
    LabNum *array;
} LabVector;
static void check_orbit_restore(void) {
    LabNum eye[3] = {{-3, 19}, {2, 19}, {4, 19}}, aim[3] = {{0, 19}, {.9, 19}, {0, 19}};
    LabVector a = {{0, 3ull << 32}, eye}, b = {{0, 3ull << 32}, aim};
    uint64_t stack[40] = {0}, closure[4] = {0}, proto[10] = {0};
    uint64_t caller[10] = {0}, ci[4] = {0};
    uint32_t ops[256] = {0};
    ci[2] = (uint64_t)caller;
    caller[0] = (uint64_t)stack;
    caller[2] = (uint64_t)ci;
    stack[0] = (uint64_t)closure;
    closure[3] = (uint64_t)proto;
    proto[8] = (uint64_t)ops;
    stack[4] = stack[30] = (uint64_t)&a;
    stack[6] = stack[32] = (uint64_t)&b;
    stack[5] = stack[7] = stack[31] = stack[33] = 69;
    lab_native_reset();
    native_mode = native_battle = 1;
    last_pos = 1000;
    pos[0] = 4;
    pos[1] = .5;
    pos[2] = 1;
    for (int i = 0; i < 500; i++) {
        double theta = i * .031, tilt = sin(.019 * i);
        eye[0].number = 4 * cos(theta);
        eye[1].number = .9 + 4 * tilt;
        eye[2].number = 4 * sin(theta);
        pos[0] = 4 + 3 * sin(.033 * i);
        pos[1] = 1.7 * cos(.017 * i);
        pos[2] = 6 * sin(.011 * i);
        native_close = (i / 20) % 2;
        proto[5] = 123961ull << 32;
        caller[4] = (uint64_t)&ops[6];
        lab_trace(0, 0x7001ac2760ull, (uint64_t)ci, 0);
        assert(changed == (uint64_t)aim);
        assert(aim[0].number == pos[0] && aim[2].number == pos[2]);
        assert(fabs(aim[1].number - pos[1] - 1.02) < 1.e-6);
        double reach =
            hypot(hypot(eye[0].number - aim[0].number, eye[2].number - aim[2].number), eye[1].number - aim[1].number);
        assert(fabs(reach - (native_close ? 3.8 : 4.95)) < 1.e-6);
        assert(eye[1].number > aim[1].number);
        assert(center_x == 0 && center_z == 0);
        double once = aim[0].number;
        lab_trace(0, 0x7001ac2760ull, (uint64_t)ci, 0);
        assert(aim[0].number == once);
        proto[5] = 123523ull << 32;
        caller[4] = (uint64_t)&ops[225];
        lab_trace(0, 0x7002411b20ull, (uint64_t)ci, 0);
        assert(!changed && aim[0].number == 0 && aim[1].number == .9 && aim[2].number == 0);
    }
    aim[0].type = 3;
    orbit((uint64_t)caller, 1000);
    assert(!changed);
    aim[0].type = 19;
    last_pos = 950;
    orbit((uint64_t)caller, 1000);
    assert(!changed);
    lab_native_reset();
    puts("500 trainer-centered orbit update/restore cycles, malformed vectors and stale position passed");
}
static void check_motion_request(void) {
    // Minimal table containing one unrelated string and the field key.
    uint64_t state[6] = {0}, global[16] = {0}, buckets[2] = {0};
    uint64_t other[8] = {0}, field[8] = {0};
    state[3] = (uint64_t)global;
    global[6] = (uint64_t)buckets;
    global[7] = (2ull << 32) | 2;
    buckets[0] = (uint64_t)other;
    other[2] = (uint64_t)field;
    ((uint8_t *)field)[11] = 13;
    memcpy((uint8_t *)field + 24, "field_trigger", 13);
    assert(field_name((uint64_t)state) == (uint64_t)field);
    global[7] = (3ull << 32) | 2;
    assert(!field_name((uint64_t)state));
    global[7] = (2ull << 32) | 2;
    other[2] = 0;
    assert(!field_name((uint64_t)state));

    uint32_t *op = site(gates[3]);
    op[55] = 0x70303;
    op[58] = 0x500020b;
    native_toggle(1);
    enable();
    phase = REQUESTED;
    op[0] = motion_jump(5, 56);
    native_toggle(0);
    assert(*op == gates[3].expected);
    native_toggle(1);
    enable();
    phase = DISPATCH;
    op[55] = MOVE_KEY;
    op[58] = motion_jump(63, 262);
    native_toggle(0);
    assert(*op == gates[3].expected && op[55] == 0x70303 && op[58] == 0x500020b);
    // Replay the complete call order, beginning with a held analog stick.
    uint64_t stack[32] = {0}, closure[4] = {0}, caller[10] = {0}, ci[4] = {0};
    LabNum results[2] = {{0, 19}, {0, 19}};
    state[2] = (uint64_t)&results[2];
    other[2] = (uint64_t)field;
    ci[2] = (uint64_t)caller;
    caller[0] = (uint64_t)stack;
    caller[2] = (uint64_t)ci;
    stack[0] = (uint64_t)closure;
    op[51] = 0x600020d;
    op[53] = 0x2020244;
    op[56] = 0x80000381;
    op[57] = 0x1040244;
    op[257] = 0x10247;
    native_toggle(1);
    enable();
    started = 900;
    last_pos = 1000;
    cam_frame = 1000;
    native_x = 32767;
    armed = 1;
    closure[3] = gates[4].proto;
    caller[4] = (uint64_t)&code[4][30];
    lab_trace((uint64_t)state, 0x7000d64410ull, (uint64_t)ci, 2);
    assert(phase == REQUESTED && op[0] == motion_jump(5, 56) && results[0].number == 0);
    closure[3] = gates[3].proto;
    caller[4] = (uint64_t)&code[3][59];
    lab_trace((uint64_t)state, 0x7000ceea10ull, (uint64_t)ci, 1);
    assert(phase == DISPATCH && op[55] == MOVE_KEY && op[58] == motion_jump(63, 262));
    assert(stack[8] == (uint64_t)field && stack[9] == 0x44);
    caller[4] = (uint64_t)&code[3][63];
    lab_trace((uint64_t)state, 0x7000f3fea0ull, (uint64_t)ci, 0);
    closure[3] = gates[4].proto;
    caller[4] = (uint64_t)&code[4][30];
    lab_trace((uint64_t)state, 0x7000d64410ull, (uint64_t)ci, 2);
    assert(phase == FIELD && op[55] == 0x70303 && op[58] == 0x500020b);
    assert(results[0].number == 0 && ready_frame == 1003);
    double held = 32767, neutral = 0;
    assert(movement(&held, &neutral, 1002) == 0);
    assert(movement(&held, &neutral, 1003) > 0);
    native_toggle(0);
    assert(*op == gates[3].expected);
    puts("Complete transition with held input and delayed movement passed");
    puts("Animation key lookup and interrupted battle exit passed");
}
int main(void) {
    checks();
    check_orbit_restore();
    // No script may change if even one signature fails to match.
    for (unsigned i = 0; i < NG; i++) {
        Gate *g = &gates[i];
        g->proto = (uint64_t)&fake[i][0];
        *(uint32_t *)(g->proto + 44) = g->line;
        *(uint32_t *)(g->proto + 24) = g->count;
        fake[i][8] = (uint64_t)code[i];
        code[i][g->at] = g->expected;
    }
    check_motion_request();
    for (unsigned bad = 0; bad < NG; bad++) {
        native_toggle(1);
        (*site(gates[bad]))++;
        enable();
        assert(!native_battle);
        for (unsigned i = 0; i < NG; i++)
            assert(*site(gates[i]) == gates[i].expected + (i == bad));
        (*site(gates[bad]))--;
    }
    for (int trial = 0; trial < 3; trial++) {
        native_toggle(1);
        enable();
        assert(native_battle);
        assert(!armed && !have_center && !enemy_frame && !cam_frame && !changed);
        assert(!native_x && !native_y && !native_picker && !native_close && zoom == 0);
        assert(phase == PENDING);
        phase = FIELD;
        double x = 32767, y = 0;
        last_pos = 1200;
        assert(!movement(&x, &y, 1200)); // held through encounter transition
        x = 0;
        assert(!movement(&x, &y, 1201));
        x = 32767;
        assert(movement(&x, &y, 1202) > 0);
        native_x = 26700;
        native_y = -12000;
        native_close = native_picker = have_center = 1;
        enemy_frame = cam_frame = 1202;
        zoom = 1.5;
        for (unsigned i = 0; i < NG; i++) {
            uint32_t ins = *site(gates[i]);
            assert((ins & 127) == 56);
            assert((ins >> 7) - 16777215 + gates[i].at + 1 == gates[i].dest);
        }
        native_toggle(0);
        assert(!native_battle && !wanted && !armed && !have_center && !enemy_frame);
        assert(!native_x && !native_y && !native_picker && !native_close && zoom == 0);
        for (unsigned i = 0; i < NG; i++)
            assert(*site(gates[i]) == gates[i].expected);
    }
    // If another hook replaced one site, leave that operation alone.
    native_toggle(1);
    enable();
    *site(gates[1]) = 0x12345678;
    native_toggle(0);
    assert(*site(gates[1]) == 0x12345678);
    for (unsigned i = 0; i < NG; i++)
        if (i != 1)
            assert(*site(gates[i]) == gates[i].expected);
    lab_native_reset();
    for (unsigned i = 0; i < NG; i++)
        assert(!gates[i].proto);
    puts("Native gate validation and restore tests passed");
}
