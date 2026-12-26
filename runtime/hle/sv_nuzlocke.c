// Pokémon Scarlet / Violet 4.0.0: Nuzlocke mode. The player picks it for a new adventure, on the enrollment screen
// (sv_prologue.c), and the choice stays with that save (STATE_FILE); in any other nothing here changes a thing.
// LARECOMP_NUZLOCKE=1: on whatever the save says, 0: off and never asked. The rules, and how each works: docs/NUZLOCKE.md.
//
// Death. A Pokémon of the player's party whose HP reaches 0 is dead: its HP stays 0 whatever heals it. The game writes a
// Pokémon's current HP in one place, f_7000e14810(CoreParam*, hp). The hook (tools/sv_patches.py) is its store,
// 0x7000e149ac: the Pokémon's data is decrypted there and the function holds its lock, so the old HP, the EC and the level
// are read without a race. A Pokémon is known by its EC, which evolving doesn't change and which the copies a battle works
// on share. During a battle the HP is the battle's own; it reaches the party (caller 0x700133b124) as the battle ends, some
// 1.4 s before the scripts read the result (seen in the running game, 2026-12-23).
//
// The Battle Tower (sv_battle_tower.c) is no part of the run: from the draw of its opponents until TOWER_TAIL_NS after its
// last battle closed, no HP that reaches 0 is a death (tower_update). Its end is told by that result, after the HP is
// written, but nothing here relies on the order: the exemption outlasts the battle either way.
//
// The whole party dead is the end of the run, and the rule stops there: outside a battle the game counts on a Pokémon
// that can fight (it brings the player to a Pokémon Center and heals the party, and its boxes don't let the last one
// go). Without one its scripts look for the first, get none, and using a Revive crashed (f_7001c9af84 compares two
// Pokémon's looks, the second null). The game over screen (runtime/ui/menu.mm) is then up, and again whenever that save
// is loaded, until the player starts a new game (rt_request_new_game, runtime/main.c: the save becomes a backup) or gives
// the run up (the adventure goes on without the rules).
//
// The items that revive have no effect during a run (items_off): the game itself refuses them, with its own message,
// so neither the item nor a turn is spent. Only blocking the heal let the game say the Pokémon had recovered. The move
// that revives, Revival Blessing, has 0 PP (for whoever knows it, opponents too).
//
// Nothing applies before the player first has a Poké Ball (started; user 2026-12-23, and the usual rule): the prologue's
// battle against Nemona may be lost, with only one Pokémon and no way to catch another.
//
// One catch per area (rt_sv_nuzlocke_script). An area is a place name of the map, by the game's own label for it. Only a
// catch uses it up: the Pokémon walk about in the open, so which one to go for is the player's choice, and fleeing, winning
// or a ball that fails costs nothing. In an area used up the game's own "Poké Balls allowed" of the battle's interface is
// turned off, as in a battle against a trainer. A shiny Pokémon may always be caught and uses nothing up. An area is
// written down with the game's next save: without it the caught Pokémon is lost as well.
//
// Dupes Clause (family_of): once one is caught, in the wild, shiny or in a Tera Raid, no other of its evolutionary family may
// be, and meeting one leaves the area free: Poké Balls are off as in an area used up. Only a shiny one still may be caught.
// The families are the record's own list, so where the Pokémon went since (Boxes, dead, released) makes no difference.
//
// The story's own catches (Ogerpon, Terapagos; also Bloodmoon Ursaluna and Pecharunt, of side stories) are never refused and
// use nothing up, as a Tera Raid's: no Poké Balls during the battle, and after it the game asks for one. The game marks
// the battles whose question can't be declined (MUST_CATCH), so there is no list of species here.
//
// Level cap: experience stops at the level of the strongest Pokémon of the next boss (BOSSES), whatever gives it: the game
// stores it in one place too, f_7000df07a4 (hook 0x7000df0938), and works the level out from it.
//
// Battles: no "switch Pokémon?" question and no bag, both done by sv_battle_tower.c (rt_sv_nuzlocke_strict). Poké Balls have
// a window of their own.
//
// Others: no local wireless during a run (services/ldn.c asks rt_sv_nuzlocke_active), and should a room be open all the
// same, nothing here touches a Pokémon.
//
// LARECOMP_NUZLOCKE_TEST=1: any loss of HP kills (to test with a strong team), except down to the maximum: the game
// works out the stats again when it loads a save (f_7000e13b9c), and HP over a smaller maximum is cut to it.
// LARECOMP_NUZLOCKE_LOG=1: every change of a party Pokémon's HP and experience. LARECOMP_NUZLOCKE_CAP=<level>: this cap, 0: none.
#include "../hle.h"
#include "../rt.h"
#include "sv_battle_tower.h"
#include "sv_nuzlocke.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <io.h>
#define fsync _commit
#define fileno _fileno
#else
#include <unistd.h>
#endif

#define MAX_DEAD 4096
#define MAX_AREAS 512
#define MAX_FAMILIES 1024  // (the game has 380)
#define MAX_EVENTS 200
#define STATE_FILE "nuzlocke.txt"
#define TOWER_TAIL_NS 5000000000ull

// The player's party, as the save's party block (0x3AA1A9AD) is loaded into it (0x70017fb574): *PARTY_OWNER + 0x28.
// The object: its vtable, the members at +0x30 (PokeParam*, +0x70: CoreParam*), how many at +0x90.
#ifndef PARTY_OWNER
#define PARTY_OWNER 0x7004740570ull
#define PARTY_VTABLE 0x70044a9150ull
#define BLOCK_ORDER 0x7003c62e18ull  // where the data's four blocks are, 4 bytes for each (EC >> 13) & 31
#endif
// The item table (world/data/item/itemdata/itemdata_array.bin, FlatBuffers), where the game keeps the file after loading
// it (0x7002012f54): *ITEM_OWNER is the owner, +0x1b38 the file's asset, +0x1f0 its bytes. Each item the game knows
// points straight at its row there (seen in the running game), so a value changed in place is what it uses.
#ifndef ITEM_OWNER
#define ITEM_OWNER 0x7004734e50ull
#endif
#define ITEM_F_ID 0
#define ITEM_F_HP 56      // HP healed (254: half, 255: all)
#define ITEM_F_REVIVE 57  // works on a fainted Pokémon (also set for Rare Candy and the Exp. Candies: left alone)
// The moves in memory: *MOVE_TABLE is a hash map by move number (buckets +0x68, how many +0x70; node: next, hash, +0x10 the
// number, +0x18 its FlatBuffers row), as f_7000bf60cc looks one up. Every maximum PP comes from the row's (f_7000bf5fe0,
// f_7001c46a7c: base + base * PP Ups / 5), and the game cuts a Pokémon's PP to it whenever its data is loaded
// (f_7000e14018, right after the stats: the HP hook has been through by then).
#ifndef MOVE_TABLE
#define MOVE_TABLE 0x7004742568ull
#endif
#define MOVE_F_PP 7
// The species in memory (avalon/data/personal_array.bin), as f_7000b860e0 looks one up: **PERSONAL_TABLE is a hash map like the
// moves', by species * 10000 + form. A row's field 15 is what hatches from its eggs, a species first.
#ifndef PERSONAL_TABLE
#define PERSONAL_TABLE 0x70046d7438ull
#endif
#define PERSONAL_F_HATCH 15
#define REVIVAL_BLESSING 863
// The bag, found as the game finds it (f_7001a6c1e0 looks for another one so): *SAVE_OWNER has the list of the save's
// parts, pointers from +0x1c0 to +0x1c8, and the bag is the one of its class. At +0x40 it is as in the save (block
// 0x21C9BD44): 16 bytes for each item number, the count at +4.
#ifndef SAVE_OWNER
#define SAVE_OWNER 0x70047350d8ull
#define BAG_VTABLE 0x70044810e0ull
#endif
#define BALL_LAST 16  // (items 1 to 16: Master Ball to Cherish Ball, the Poké Ball 4)
// Who heals outside a battle: the scripts' full heal (f_7000ceb174: Pokémon Centers, after a lost battle), an item
#define HEAL_FULL 0x7000ceb198ull
#define HEAL_ITEM 0x7001c3a310ull

// The level a Pokémon has at some experience: f(species, form, experience), from the game's growth tables
#define LEVEL_FN 0x7000e13da0ull
#define EXP_MAX 1640000u  // (level 100, the slowest to grow)

// The bosses of the three stories, in the order of their levels: the strongest Pokémon's of each, from the game's own tables
// (world/data/trainer/trdata: gym_*_leader_01, dan_*_boss_01; world/data/battle/eventBattlePokemon: nusi_*). flag: the scripts'
// count of the times it was beaten. They can be fought in any order: the cap is that of the lowest one left.
static const struct { const char *flag, *name; uint8_t level; } BOSSES[] = {
    {"WEVT_GYM_MUSHI_CLEAR", "Katy", 15},       {"WEVT_NUSHI_IWA_CLEAR", "Klawf", 16},      {"WEVT_GYM_KUSA_CLEAR", "Brassius", 17},
    {"WEVT_NUSHI_HIKOU_CLEAR", "Bombirdier", 20}, {"WEVT_DAN_AKU_CLEAR", "Giacomo", 21},    {"WEVT_GYM_DENKI_CLEAR", "Iono", 24},
    {"WEVT_DAN_HONOO_CLEAR", "Mela", 27},       {"WEVT_NUSHI_HAGANE_CLEAR", "Orthworm", 29}, {"WEVT_GYM_MIZU_CLEAR", "Kofu", 30},
    {"WEVT_DAN_DOKU_CLEAR", "Atticus", 33},     {"WEVT_GYM_NORMAL_CLEAR", "Larry", 36},     {"WEVT_GYM_GHOST_CLEAR", "Ryme", 42},
    {"WEVT_GYM_ESPER_CLEAR", "Tulip", 45},      {"WEVT_NUSHI_JIMEN_CLEAR", "Great Tusk / Iron Treads", 45},
    {"WEVT_GYM_KOORI_CLEAR", "Grusha", 48},     {"WEVT_DAN_FAIRY_CLEAR", "Ortega", 51},     {"WEVT_DAN_KAKUTOU_CLEAR", "Eri", 56},
    {"WEVT_NUSHI_DRAGON_CLEAR", "Dondozo", 57},
};
#define NBOSSES (int)(sizeof BOSSES / sizeof *BOSSES)
// All of them beaten: the stories' last battles are left (Champion 62, Nemona 66, the professor 67); no cap after the credits
#define LAST_FLAG "FSYS_SCENARIO_GAME_CLEAR"
#define LAST_LEVEL 67

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int mode = -1;  // 0 off, 1 on, 2 on and any damage kills
static bool over;      // the whole party died: the rules no longer apply
static bool started;   // the player has had a Poké Ball
static bool given_up;  // ... and the player went on without it
static int choice = -1;  // the mode picked for a new adventure (0, 1), until its first save: it has no folder of its own before
static uint32_t dead[MAX_DEAD];
static struct { uint8_t level; char name[40]; } dead_info[MAX_DEAD];
static int ndead;
static struct { char label[64]; bool unsaved; } areas[MAX_AREAS];  // used up
static int nareas;
static struct { uint16_t id; bool unsaved; char name[40]; } families[MAX_FAMILIES];  // caught; name: the first one's
static int nfamilies;
static struct { long long when; char kind[8], text[80]; bool unsaved; } events[MAX_EVENTS];  // the latest, oldest first
static int nevents;
static struct { uint64_t view; bool counts, blocked, dupe, shiny, caught, tower; char area[64], name[40]; int level, family; } battle;  // the one being fought
static struct { bool on; uint64_t end; } tower;  // the exemption; end: when it stops (0: not known yet)
static int cap, cap_boss = -1;  // the level cap (0: none), whose it is
static bool cap_known;
static struct { uint32_t ec; uint16_t species, form; int cap; uint32_t exp; bool told; } limits[6];  // the party's experience at the cap
static uint32_t last_party;  // (a hash of the party last seen: log_party)
static _Atomic bool screen;  // the game over screen is up
static _Atomic int applies;  // for others, without the lock: 1 a run is on, 2 and its rules apply already

extern const char *g_save_dir;  // runtime/services/fs.c
extern bool linkplay_in_room(void);  // runtime/services/linkplay.c

static uint64_t rd64(uint64_t a) { return *(const uint64_t *)(uintptr_t)a; }
static uint32_t rd32(uint64_t a) { return *(const uint32_t *)(uintptr_t)a; }

static bool tracing(void) {
    static int on = -1;
    if (on < 0) on = getenv("LARECOMP_NUZLOCKE_LOG") != NULL;
    return on;
}
static bool running(void) { return mode > 0 && !over && !given_up; }
static void publish(void) { atomic_store_explicit(&applies, running() ? 1 + started : 0, memory_order_relaxed); }
bool rt_sv_nuzlocke_active(void) { return atomic_load_explicit(&applies, memory_order_relaxed) > 0; }
bool rt_sv_nuzlocke_strict(void) { return atomic_load_explicit(&applies, memory_order_relaxed) == 2 && !linkplay_in_room(); }

static bool is_dead(uint32_t ec) {
    for (int i = 0; i < ndead; i++) if (dead[i] == ec) return true;
    return false;
}
static bool area_spent(const char *label) {
    for (int i = 0; i < nareas; i++) if (!strcmp(areas[i].label, label)) return true;
    return false;
}

static bool family_caught(int id) {
    for (int i = 0; i < nfamilies; i++) if (families[i].id == id) return true;
    return false;
}
static void family_add(int id, const char *name, bool unsaved) {
    if (id <= 0 || id > 0xffff || nfamilies == MAX_FAMILIES || family_caught(id)) return;
    families[nfamilies].id = (uint16_t)id, families[nfamilies].unsaved = unsaved;
    snprintf(families[nfamilies++].name, sizeof families[0].name, "%.39s", name);
}

// ---- the run's record, in the save's own folder, so that a backup of the save, or another save put in its place, brings
// its own. Lines of text: "nuzlocke 2", "started", "<EC> Lv.<level> <name>" (a dead one), "area <label>", "family <number>
// <name>" (the species its eggs hatch, the first one caught), "event <time> <kind>
// <text>", "over", "given up", and last "check <FNV-1a of all before it>". It is written whole to STATE_FILE.new, which
// then takes the old one's place, so a crash or a power cut leaves the one or the other. A death counts at once; what comes
// of a catch waits for the game's save (rt_sv_nuzlocke_saved).
//   Version 1 ("nuzlocke" alone, or no such line; before 2026-12-23, never released) had neither check nor events, and its
// areas were used up by any battle: under today's rule a catch isn't known of, so they are free again.
static const char *state_path(const char *suffix) {
    static char path[2][1100];
    static int k;
    k ^= 1;
    snprintf(path[k], sizeof path[k], "%s/save_0/" STATE_FILE "%s", g_save_dir, suffix);
    return path[k];
}
static uint32_t fnv(const char *p, size_t n) {
    uint32_t h = 0x811c9dc5u;
    while (n--) h = (h ^ (uint8_t)*p++) * 0x01000193u;
    return h;
}
static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap_ = 1 << 20;
    char *b = malloc(cap_ + 1);
    *n = b ? fread(b, 1, cap_, f) : 0;
    if (b) b[*n] = 0;
    fclose(f);
    return b;
}
enum { STATE_BAD, STATE_V1, STATE_OK };
static int state_check(const char *b, size_t n) {
    if (strncmp(b, "nuzlocke 2", 10)) return strncmp(b, "nuzlocke ", 9) && n ? STATE_V1 : STATE_BAD;
    const char *at = NULL;
    for (const char *p = b; (p = strstr(p, "\ncheck ")); p++) at = p + 1;
    unsigned sum;
    return at && sscanf(at, "check %8x", &sum) == 1 && sum == fnv(b, (size_t)(at - b)) ? STATE_OK : STATE_BAD;
}
static bool keep_damaged;  // the file on disk isn't whole: kept aside before it is written over

static void state_write(void) {
    char *b = NULL;
    size_t n = 0, room = 256 + 64 * (size_t)ndead + 80 * (size_t)nareas + 64 * (size_t)nfamilies + 160 * (size_t)nevents;
    if (!(b = malloc(room))) return;
#define PUT(...) n += (size_t)snprintf(b + n, room - n, __VA_ARGS__)
    PUT("nuzlocke 2\n");
    if (started) PUT("started\n");
    for (int i = 0; i < ndead; i++) PUT("%08x Lv.%u %s\n", dead[i], dead_info[i].level, dead_info[i].name);
    for (int i = 0; i < nareas; i++) if (!areas[i].unsaved) PUT("area %s\n", areas[i].label);
    for (int i = 0; i < nfamilies; i++) if (!families[i].unsaved) PUT("family %u %s\n", families[i].id, families[i].name);
    for (int i = 0; i < nevents; i++) if (!events[i].unsaved) PUT("event %lld %s %s\n", events[i].when, events[i].kind, events[i].text);
    if (over) PUT("over\n");
    if (given_up) PUT("given up\n");
    PUT("check %08x\n", fnv(b, n));
#undef PUT
    FILE *f = fopen(state_path(".new"), "wb");
    bool ok = f && fwrite(b, 1, n, f) == n && !fflush(f) && !fsync(fileno(f));
    if (f) ok = !fclose(f) && ok;
    if (ok && keep_damaged) {  // (only now: with no room on the disk, the damaged one is all there is)
        remove(state_path(".damaged"));
        if (!rename(state_path(""), state_path(".damaged"))) LOG("[nuzlocke] the damaged record is kept as " STATE_FILE ".damaged\n");
        keep_damaged = false;
    }
#ifdef _WIN32
    if (ok) remove(state_path(""));  // (rename doesn't replace there; between the two, start() takes the .new one)
#endif
    if (!ok || rename(state_path(".new"), state_path(""))) LOG("[nuzlocke] can't write %s\n", state_path(""));
    free(b);
}

static void event(const char *kind, bool unsaved, const char *text) {
    if (nevents == MAX_EVENTS) memmove(events, events + 1, sizeof events[0] * --nevents);
    events[nevents].when = (long long)time(NULL), events[nevents].unsaved = unsaved;
    snprintf(events[nevents].kind, sizeof events[0].kind, "%s", kind);
    snprintf(events[nevents++].text, sizeof events[0].text, "%s", text);
}

static void state_line(char *line, bool v1) {
    unsigned level = 0, ec;
    int at = 0;
    if (!strcmp(line, "over")) over = true;
    else if (!strcmp(line, "given up")) given_up = true;
    else if (!strcmp(line, "started")) started = true;
    else if (!strncmp(line, "area ", 5)) {
        if (!v1 && line[5] && nareas < MAX_AREAS && !area_spent(line + 5)) snprintf(areas[nareas++].label, sizeof areas[0].label, "%.63s", line + 5);
    } else if (!strncmp(line, "family ", 7)) {
        unsigned id = 0;
        if (sscanf(line + 7, "%u%n", &id, &at) == 1) family_add(id > 0xffff ? 0 : (int)id, line + 7 + at + (line[7 + at] == ' '), false);
    } else if (!strncmp(line, "event ", 6)) {
        long long when;
        char kind[8];
        if (sscanf(line + 6, "%lld %7s %n", &when, kind, &at) >= 2 && at) event(kind, false, line + 6 + at), events[nevents - 1].when = when;
    } else if (sscanf(line, "%8x%n", &ec, &at) == 1 && at == 8 && ec && ndead < MAX_DEAD && !is_dead(ec) &&
               (!line[8] || !strncmp(line + 8, " Lv.", 4))) {
        char name[40] = "";
        sscanf(line + 8, " Lv.%u %39[^\n]", &level, name);
        dead[ndead] = ec, dead_info[ndead].level = (uint8_t)(level > 100 ? 100 : level);
        memcpy(dead_info[ndead++].name, name, sizeof name);
    }
}

static void start(void) {
    const char *e = getenv("LARECOMP_NUZLOCKE"), *t = getenv("LARECOMP_NUZLOCKE_TEST");
    mode = 0;
    if (e && e[0] == '0') { publish(); return; }
    size_t n = 0, nn = 0;
    char *b = slurp(state_path(""), &n), *fresh = slurp(state_path(".new"), &nn);
    int is = b ? state_check(b, n) : STATE_BAD;
    if (fresh && is == STATE_BAD && state_check(fresh, nn) == STATE_OK) {  // (stopped while it was being written)
        free(b), b = fresh, n = nn, fresh = NULL, is = STATE_OK;
        LOG("[nuzlocke] the record was being written as the game stopped: taken from " STATE_FILE ".new\n");
    }
    free(fresh);
    if (!b && !(e && e[0] == '1')) { publish(); return; }  // (only a Nuzlocke's save has the file)
    mode = t && t[0] == '1' ? 2 : 1;
    if (b && is == STATE_BAD) keep_damaged = true, LOG("[nuzlocke] the record is damaged or was edited: every line that can be read counts\n");
    for (char *p = b, *end; p && *p; p = end) {
        end = p + strcspn(p, "\r\n");
        while (*end == '\r' || *end == '\n') *end++ = 0;
        state_line(p, is == STATE_V1);
    }
    free(b);
    if (ndead || over) started = true;
    publish();
    LOG("[nuzlocke] on%s%s, %d dead, %d areas used, %d families caught%s%s\n", mode == 2 ? " (any damage kills)" : "", started ? "" : ", no Poké Ball yet", ndead, nareas, nfamilies, over ? ", run over" : "",
        given_up ? ", given up" : "");
}

// The party's CoreParams; 0: no party (yet)
static int party_of(uint64_t p, uint64_t core[6]) {
    if (!p || rd64(p) != PARTY_VTABLE) return 0;
    int n = *(const uint8_t *)(uintptr_t)(p + 0x90), k = 0;
    for (int i = 0; i < n && i < 6; i++) {
        uint64_t m = rd64(p + 0x30 + 8 * i), c = m ? rd64(m + 0x70) : 0;
        if (c && rd64(c + 0x10)) core[k++] = c;
    }
    return k;
}
static int party(uint64_t core[6]) {
    uint64_t owner = rd64(PARTY_OWNER);
    return party_of(owner ? rd64(owner + 0x28) : 0, core);
}
static uint32_t core_ec(uint64_t core) { return *(const uint32_t *)(uintptr_t)rd64(core + 0x10); }

// A copy of a Pokémon's data, decrypted here (the game's own lock isn't taken: a copy whose checksum doesn't hold is
// taken again). Returns where one of its four blocks is (0 A, 1 B...), in 16-bit words; 0: no good copy
static int read_block(uint64_t core, uint16_t w[0x148 / 2], int block) {
    for (int tries = 0; tries < 100; tries++) {
        uint16_t sum = 0;
        bool encrypted = *(const volatile uint8_t *)(uintptr_t)(core + 0x18);
        memcpy(w, (const void *)(uintptr_t)rd64(core + 0x10), 0x148);
        uint32_t ec = w[0] | (uint32_t)w[1] << 16, x = ec;
        for (int i = 4; i < 0x148 / 2; i++) {
            x = x * 0x41c64e6du + 0x6073u;
            if (encrypted) w[i] ^= x >> 16;
            sum += w[i];
        }
        if (sum == w[3]) return (8 + 0x50 * *(const uint8_t *)(uintptr_t)(BLOCK_ORDER + 4 * (ec >> 13 & 31) + (uint32_t)block)) / 2;
    }
    return 0;
}

static int read_mon(uint64_t core, uint16_t w[0x148 / 2]) { return read_block(core, w, 1); }

static bool is_egg(uint64_t core) {
    uint16_t w[0x148 / 2];
    int b = read_mon(core, w);
    return b && w[b + 0x36 / 2] >> 14 & 1;  // (+0x34: the IVs, bit 30)
}

// Its nickname (the species' name without one), UTF-8; "": unreadable
static void mon_name(uint64_t core, char *out, size_t n) {
    uint16_t w[0x148 / 2];
    int b = read_mon(core, w);
    size_t o = 0;
    for (int i = 0; b && i < 12 && w[b + i]; i++) {
        uint32_t c = w[b + i];
        if (c >= 0xd800 && c < 0xe000) continue;  // (none in the game's font)
        if (c < 0x20 || o + 4 > n) break;
        if (c < 0x80) out[o++] = (char)c;
        else if (c < 0x800) out[o++] = (char)(0xc0 | c >> 6), out[o++] = (char)(0x80 | (c & 63));
        else out[o++] = (char)(0xe0 | c >> 12), out[o++] = (char)(0x80 | (c >> 6 & 63)), out[o++] = (char)(0x80 | (c & 63));
    }
    out[o] = 0;
}

// Block A: species, item, the trainer's two numbers (+4, +6), experience (+8), ..., +0x14 the PID; shiny as the games tell it
static bool is_shiny(uint64_t core) {
    uint16_t w[0x148 / 2];
    int a = read_block(core, w, 0);
    return a && (w[a + 2] ^ w[a + 3] ^ w[a + 10] ^ w[a + 11]) < 16;
}

// Its level, the first of the stats worked out from the data (+8), hidden as the data is (+0x18: is it?)
static int core_level(uint64_t core) {
    uint64_t calc = rd64(core + 8);
    if (!calc) return 0;
    uint8_t key = *(const uint8_t *)(uintptr_t)(core + 0x18) ? (uint8_t)((core_ec(core) * 0x41c64e6du + 0x6073u) >> 16) : 0;
    return *(const uint8_t *)(uintptr_t)calc ^ key;
}

static uint64_t in_party(uint32_t ec) {  // -> its CoreParam, 0: not there
    uint64_t c[6];
    for (int i = party(c); i-- > 0;) if (core_ec(c[i]) == ec) return c[i];
    return 0;
}

static bool party_dead(void) {
    uint64_t c[6];
    int n = party(c), k = 0;
    for (int i = 0; i < n; i++) {
        if (is_dead(core_ec(c[i]))) k++;
        else if (!is_egg(c[i])) return false;
    }
    return k > 0;
}

// The mode picked on the enrollment screen. Whatever file is there is of an adventure deleted since
static void choice_write(void) {
    if (choice == 1) {
        remove(state_path("")), keep_damaged = false;
        state_write();
    } else if (!choice) remove(state_path("")), remove(state_path(".new"));
    choice = -1;
}

static uint64_t find_bag(void) {
    uint64_t owner = rd64(SAVE_OWNER), at = owner ? rd64(owner + 0x1c0) : 0, end = owner ? rd64(owner + 0x1c8) : 0;
    for (; at && at < end && end - at <= 8 * 512; at += 8) {
        uint64_t part = rd64(at);
        if (part && rd64(part) == BAG_VTABLE) return part;
    }
    return 0;
}

static void start_check(void) {
    if (started) return;
    uint64_t c[6], bag = find_bag();
    if (!bag) {
        if (!party(c)) return;  // (no save's data yet)
        LOG("[nuzlocke] the bag can't be found: the rule applies from now on\n");
        started = true, publish();
        return;
    }
    for (int i = 1; i <= BALL_LAST && !started; i++) started = *(const uint32_t *)(uintptr_t)(bag + 0x40 + 16 * i + 4) != 0;
    if (!started) return;
    publish(), state_write();
    LOG("[nuzlocke] the player has a Poké Ball: the rule applies from now on\n");
    menu_nuzlocke_started();
}

// ---- the items that revive
static struct { uint32_t id; uint8_t *revive, *hp, hp_was; } items[] = {{28}, {29}, {37}};  // Revive, Max Revive, Revival Herb
static bool items_are_off, items_unknown;

static uint8_t *row_field(uint64_t row, int field) {
    uint64_t vt = row - *(const int32_t *)(uintptr_t)row;
    if (*(const uint16_t *)(uintptr_t)vt < 6 + 2 * field) return NULL;
    uint16_t at = *(const uint16_t *)(uintptr_t)(vt + 4 + 2 * field);
    return at ? (uint8_t *)(uintptr_t)(row + at) : NULL;
}
static bool items_find(void) {  // false: not loaded yet
    uint64_t owner = rd64(ITEM_OWNER), asset = owner ? rd64(owner + 0x1b38) : 0, t = asset ? rd64(asset + 0x1f0) : 0;
    if (!t) return false;
    uint8_t *f = row_field(t + rd32(t), 0);
    if (!f) return false;
    uint64_t rows = (uint64_t)(uintptr_t)f;
    rows += rd32(rows);
    for (uint32_t i = 0, n = rd32(rows); i < n && n < 65536; i++) {
        uint64_t at = rows + 4 + 4 * (uint64_t)i, row = at + rd32(at);
        const uint8_t *id = row_field(row, ITEM_F_ID);
        for (int k = 0; id && k < 3; k++)
            if (rd32((uint64_t)(uintptr_t)id) == items[k].id)
                items[k].revive = row_field(row, ITEM_F_REVIVE), items[k].hp = row_field(row, ITEM_F_HP);
    }
    return true;
}
static void items_off(bool off) {
    if (off == items_are_off || items_unknown) return;
    if (off && !items_find()) return;  // (the next call tries again)
    for (int i = 0; off && i < 3; i++) {  // (all of them or none)
        if (items[i].revive && items[i].hp && *items[i].revive == 1) continue;
        items_unknown = true;
        LOG("[nuzlocke] item %u isn't as expected: revives stay usable\n", items[i].id);
        return;
    }
    for (int i = 0; i < 3; i++) {
        if (off) items[i].hp_was = *items[i].hp;
        *items[i].revive = !off;
        *items[i].hp = off ? 0 : items[i].hp_was;
    }
    items_are_off = off;
    LOG("[nuzlocke] items that revive: %s\n", off ? "no effect" : "as usual");
}

// ---- the move that revives
static uint8_t *blessing_pp, blessing_was;  // (its PP in the table; NULL: not changed)
static bool blessing_unknown;
static void blessing_off(bool off) {
    if (off == !!blessing_pp || blessing_unknown) return;
    if (!off) {
        *blessing_pp = blessing_was, blessing_pp = NULL;
        LOG("[nuzlocke] Revival Blessing: as usual\n");
        return;
    }
    uint64_t map = rd64(MOVE_TABLE), n = map ? rd64(map + 0x70) : 0;
    if (!n) return;  // (not loaded yet: the next call tries again)
    uint64_t at = rd64(rd64(map + 0x68) + 8 * (REVIVAL_BLESSING % n));  // (a power of two buckets: the same as its mask)
    for (at = at ? rd64(at) : 0; at; at = rd64(at)) {
        if (rd64(at + 8) % n != REVIVAL_BLESSING % n) break;
        if (*(const uint16_t *)(uintptr_t)(at + 0x10) != REVIVAL_BLESSING) continue;
        uint8_t *pp = row_field(rd64(at + 0x18), MOVE_F_PP);
        if (!pp || *pp != 1) break;
        blessing_pp = pp, blessing_was = *pp, *pp = 0;
        LOG("[nuzlocke] Revival Blessing: 0 PP\n");
        return;
    }
    blessing_unknown = true;
    LOG("[nuzlocke] Revival Blessing isn't as expected: it keeps its PP\n");
}

// ---- the Battle Tower: not a part of the run. Under the lock (sv_battle_tower.c takes its own and never comes here)
static void tower_update(void) {
    uint64_t now = plat_now_ns();
    if (sv_tower_state() == TOWER_RUNNING) {
        if (!tower.on) LOG("[nuzlocke] the Battle Tower: no faint counts\n");
        tower.on = true, tower.end = 0, battle.tower = battle.view != 0;
        return;
    }
    if (!tower.on) return;
    if (battle.view && battle.tower) { tower.end = 0; return; }  // (its last battle, still closing)
    if (!tower.end) tower.end = now + TOWER_TAIL_NS;
    if (now < tower.end && !battle.view) return;  // (a battle that began since is the adventure's: at once)
    memset(&tower, 0, sizeof tower);
    LOG("[nuzlocke] the Battle Tower is over: faints count again\n");
}

// ---- the game over screen (runtime/ui/menu.mm, render thread)
bool rt_sv_nuzlocke_screen(void) { return atomic_load_explicit(&screen, memory_order_relaxed); }
// The i-th dead one, for the list; returns how many there are
int rt_sv_nuzlocke_dead(int i, char *name, size_t n, int *level) {
    pthread_mutex_lock(&lock);
    int k = ndead;
    if (i >= 0 && i < k) snprintf(name, n, "%s", dead_info[i].name[0] ? dead_info[i].name : "?"), *level = dead_info[i].level;
    pthread_mutex_unlock(&lock);
    return k;
}
void rt_sv_nuzlocke_give_up(void) {  // the adventure goes on without the rule
    pthread_mutex_lock(&lock);
    if (!given_up) given_up = true, event("quit", false, ""), publish(), state_write();
    items_off(false), blessing_off(false);
    screen = false;
    pthread_mutex_unlock(&lock);
}

static void forget(void) {  // all of a run but its mode
    started = over = given_up = keep_damaged = cap_known = false, ndead = nareas = nfamilies = nevents = cap = 0, cap_boss = -1;
    memset(dead_info, 0, sizeof dead_info), memset(areas, 0, sizeof areas), memset(families, 0, sizeof families), memset(events, 0, sizeof events);
    memset(&battle, 0, sizeof battle), memset(&tower, 0, sizeof tower), memset(limits, 0, sizeof limits);
}
void rt_sv_nuzlocke_choose(bool nuzlocke, bool saved) {  // saved: the adventure has been saved already
    const char *t = getenv("LARECOMP_NUZLOCKE_TEST");
    pthread_mutex_lock(&lock);
    items_off(false), blessing_off(false);
    forget();
    mode = !nuzlocke ? 0 : t && t[0] == '1' ? 2 : 1, choice = nuzlocke, publish();
    LOG("[nuzlocke] new adventure: %s\n", nuzlocke ? "Nuzlocke" : "normal");
    if (saved) choice_write();
    pthread_mutex_unlock(&lock);
}
void rt_sv_nuzlocke_saved(void) {  // the save folder was committed
    pthread_mutex_lock(&lock);
    if (choice >= 0) choice_write();
    bool any = false;
    for (int i = 0; i < nareas; i++) any |= areas[i].unsaved, areas[i].unsaved = false;
    for (int i = 0; i < nfamilies; i++) any |= families[i].unsaved, families[i].unsaved = false;
    for (int i = 0; i < nevents; i++) any |= events[i].unsaved, events[i].unsaved = false;
    if (mode > 0 && any) state_write();
    pthread_mutex_unlock(&lock);
}
// Now and then, on the scripts' thread (framepace.c rt_sv_lua_call): the first Poké Ball is told as the player gets it, not
// at the next Pokémon's HP
void rt_sv_nuzlocke_frame(void) {
    pthread_mutex_lock(&lock);
    if (mode < 0) start();
    if (mode > 0) tower_update();
    if (mode && !started && !given_up && find_bag()) start_check();
    pthread_mutex_unlock(&lock);
}

// ---- read from the game's scripts, on their thread
const uint8_t *rt_lua_find(uint64_t t, const char *name);  // framepace.c: t.name, its value first and the value's tag at +8
uint64_t rt_sv_view(uint64_t globals, const char *cls, int nth);  // sv_prologue.c: the nth open view of this class, 0: none
#define LUA_FALSE 0x01
#define LUA_TRUE 0x11
static uint8_t *lua_at(uint64_t t, uint32_t i) {  // t[i] (Table: flags 0xa, lsizenode 0xb, alimit 0xc, array 0x10, node 0x18)
    if (!t) return NULL;
    const uint8_t *p = (const uint8_t *)(uintptr_t)t;
    uint32_t array = rd32(t + 0xc);
    if (p[0xa] & 0x80) {  // (alimit is only a hint then: the array goes on to the next power of two)
        uint32_t n = 1;
        while (n < array) n *= 2;
        array = n;
    }
    if (i && i <= array) return (uint8_t *)(uintptr_t)(rd64(t + 0x10) + 16ull * (i - 1));
    for (uint32_t k = 0; k < 1u << p[0xb]; k++) {
        uint8_t *n = (uint8_t *)(uintptr_t)(rd64(t + 0x18) + 24ull * k);
        if (n[9] == 0x03 && rd64((uint64_t)(uintptr_t)n + 16) == i) return n;
    }
    return NULL;
}
static uint64_t lua_table(const uint8_t *v) { return v && (v[8] & 0x0f) == 5 ? rd64((uint64_t)(uintptr_t)v) : 0; }
static uint64_t lua_field(uint64_t t, const char *name) { return t ? lua_table(rt_lua_find(t, name)) : 0; }
static bool lua_true(const uint8_t *v) { return v && v[8] == LUA_TRUE; }
// the game's object behind a userdata: it holds a pointer to {u8 kind, pointer}
static uint64_t lua_native(const uint8_t *v) {
    if (!v || (v[8] & 0x7f) != 0x47) return 0;
    uint64_t u = rd64((uint64_t)(uintptr_t)v);
    uint16_t nuv = *(const uint16_t *)(uintptr_t)(u + 10);
    uint64_t holder = rd64(u + (nuv ? 40 + 16ull * nuv : 32));
    return holder ? rd64(holder + 8) : 0;
}

// Where the player is: the place name the game shows for it on the map (F0D7...('locationNameMain')), the first area of the
// list that has one, by its label (PLACENAME_...: the same in every language). Places without one count as one area for
// each of the three maps, or they would be a way around the rule
static void area_now(uint64_t globals, char out[64]) {
    uint64_t list = lua_table(lua_at(lua_table(lua_at(lua_field(lua_field(globals, "CA082DAF0BF113D67"), "SC8223E31D3163519"), 4)), 1));
    for (uint32_t i = 0; list && i < 64; i++) {
        uint64_t area = lua_table(lua_at(list, i)), h = lua_field(lua_field(area, "paramStringTable"), "h");
        if (!area) break;
        const uint8_t *v = h ? rt_lua_find(h, "locationNameMain") : NULL;
        if (!v || v[8] != 0x44) continue;  // (a short string: length 0xb, bytes 0x18)
        uint64_t str = rd64((uint64_t)(uintptr_t)v);
        uint8_t n = *(const uint8_t *)(uintptr_t)(str + 0xb);
        if (!n || n >= 64) continue;
        memcpy(out, (const void *)(uintptr_t)(str + 0x18), n), out[n] = 0;
        return;
    }
    const uint8_t *field = lua_at(lua_field(lua_field(lua_field(globals, "C8F93126DACB9F8DD"), "S93A2C11A3020463D"), "currentFieldId"), 2);
    snprintf(out, 64, "unnamed_%u", field && field[8] == 0x03 ? (unsigned)rd64((uint64_t)(uintptr_t)field) & 0xff : 0);
}

// The one the balls are thrown at: the battle's setup ([13]) has the parties ([5]: a list, from 0), the player's first
static uint64_t opponent(uint64_t view) {
    uint64_t c[6];
    int n = party_of(lua_native(lua_at(lua_table(lua_at(lua_table(lua_at(view, 13)), 5)), 1)), c);
    for (int i = 0; i < n; i++) if (is_shiny(c[i])) return c[i];
    return n ? c[0] : 0;
}

// The evolutionary family of a Pokémon, as the species its eggs hatch: the first of its line, one for every branch (Eevee's), and
// the same for every form (field 15's species; regional forms evolve apart, Wooper's to Quagsire or Clodsire, and are one family
// still). Checked over the whole table, the 733 species in the game: each group of species joined by evolutions has one, and no two
// groups share one but Manaphy and Phione. One line alone has no egg's species, 0 in the table: Gimmighoul (976 here, 999 in the
// Pokédex) and its evolution Gholdengo. 0: not known
#define NO_EGG_FAMILY 976
static int family_of(uint64_t core) {
    uint16_t w[0x148 / 2];
    int a = core ? read_block(core, w, 0) : 0;
    uint64_t at_ = a ? rd64(PERSONAL_TABLE) : 0, map = at_ ? rd64(at_) : 0, n = map ? rd64(map + 0x70) : 0;
    for (int form = a ? w[a + 14] & 0xff : 0; n; form = 0) {  // (a form without a row of its own: the first one's, as the game does)
        uint64_t key = w[a] * 10000ull + (uint64_t)form, at = rd64(rd64(map + 0x68) + 8 * (key % n));
        for (at = at ? rd64(at) : 0; at && rd64(at + 8) % n == key % n; at = rd64(at)) {
            if (rd64(at + 0x10) != key) continue;
            const uint8_t *hatch = row_field(rd64(at + 0x18), PERSONAL_F_HATCH);
            return !hatch ? 0 : *(const uint16_t *)hatch ? *(const uint16_t *)hatch : NO_EGG_FAMILY;
        }
        if (!form) break;
    }
    return 0;
}

// A field of the battle's setup, from the game's scripts (the same file in Scarlet and Violet): set, the question of which Poké
// Ball to use after the battle doesn't listen to the cancel button. Off in every battle but the four its scripts set it for
// (F1B0A36067FF65EE8, F3D5DCC0345B8B9A4, FBBDC581299AD6FCE, F593041F55EF1C9B7), which have Poké Balls off until then as well
#define MUST_CATCH 124
static void battle_begins(uint64_t globals, uint64_t view, bool allowed) {
    battle.view = view;
    area_now(globals, battle.area);
    uint64_t mon = opponent(view);
    if (mon) battle.shiny = is_shiny(mon), mon_name(mon, battle.name, sizeof battle.name), battle.level = core_level(mon), battle.family = family_of(mon);
    bool must = lua_true(lua_at(lua_table(lua_at(view, 13)), MUST_CATCH));
    battle.counts = allowed && !battle.shiny && !must;
    battle.dupe = battle.counts && family_caught(battle.family);
    battle.blocked = battle.counts && (battle.dupe || area_spent(battle.area));
    LOG("[nuzlocke] battle in %s, %s Lv.%d, family %d: %s\n", battle.area, battle.name[0] ? battle.name : "opponent not read", battle.level, battle.family,
        must ? "the story's own catch, always allowed" : !allowed ? "no Poké Balls in it" : battle.shiny ? "shiny, may be caught" : !battle.blocked ? "may be caught" :
        area_spent(battle.area) ? "area used up, Poké Balls off" : "family caught before, Poké Balls off, the area stays free");
    if (allowed && !must) menu_nuzlocke_area(battle.shiny ? 2 : area_spent(battle.area) ? 1 : battle.dupe ? 3 : 0);
}
static void battle_over(void) {
    if (battle.caught) {
        char text[80];
        snprintf(text, sizeof text, "Lv.%d %s", battle.level, battle.name[0] ? battle.name : "?");
        event(battle.shiny ? "shiny" : "caught", true, text);
        family_add(battle.family, battle.name, true);
        if (battle.counts && !area_spent(battle.area) && nareas < MAX_AREAS)
            snprintf(areas[nareas].label, sizeof areas[0].label, "%s", battle.area), areas[nareas++].unsaved = true;
    }
    LOG("[nuzlocke] battle over in %s: %s\n", battle.area, !battle.caught ? "nothing caught" : battle.counts ? "caught, area used up" : "caught, area not used up");
    memset(&battle, 0, sizeof battle);
}
// The class of view a battle is; another of it, never ready, is always there. [12]: its interface, made some time into the battle
// ([5]: ready, until the battle is over; [13]: Poké Balls allowed), [14]: its result ([6]: caught)
static void battle_update(uint64_t globals) {
    uint64_t view = 0, ui = 0;
    for (int i = 0; !ui && (view = rt_sv_view(globals, "CA5A5606298DDCB29", i)); i++)
        if (!lua_true(lua_at(ui = lua_table(lua_at(view, 12)), 5)) || (battle.view && view != battle.view)) ui = 0;
    if (ui && !battle.view) battle_begins(globals, view, lua_true(lua_at(ui, 13)));
    uint8_t *balls = ui ? lua_at(ui, 13) : NULL;
    if (battle.blocked && lua_true(balls)) balls[8] = LUA_FALSE;
    if (!battle.view || ui) return;
    for (int i = 0; (view = rt_sv_view(globals, "CA5A5606298DDCB29", i)); i++)
        if (view == battle.view) battle.caught = lua_true(lua_at(lua_table(lua_at(view, 14)), 6));
    battle_over();
}

// ---- the level cap
static void cap_update(uint64_t globals) {
    uint64_t save = lua_field(globals, "C10578806AC30DCA3"), counts = lua_field(lua_field(save, "S971699EB064C6350"), "h"),
             flags = lua_field(lua_field(save, "SBA6FF574C1C9AA09"), "h");
    const char *e = getenv("LARECOMP_NUZLOCKE_CAP");
    int now = LAST_LEVEL, who = -1, seen = 0;
    for (int i = NBOSSES; counts && i-- > 0;) {
        const uint8_t *v = rt_lua_find(counts, BOSSES[i].flag);
        if (v && v[8] == 0x03) seen++;
        else continue;
        if (!rd64((uint64_t)(uintptr_t)v)) now = BOSSES[i].level, who = i;
    }
    if (seen < NBOSSES) now = 0, who = -1;  // (not as expected: no cap rather than a wrong one)
    if (seen == NBOSSES && who < 0 && flags && lua_true(rt_lua_find(flags, LAST_FLAG))) now = 0;
    if (e && *e) now = atoi(e), who = -1;
    if (cap_known && now == cap && who == cap_boss) return;
    if (cap_known && now > cap && cap) menu_nuzlocke_cap(now);
    cap_known = true, cap = now, cap_boss = who;
    LOG("[nuzlocke] level cap %d%s%s (%d of %d bosses' flags read)\n", cap, who < 0 ? "" : ": ", who < 0 ? "" : BOSSES[who].name, seen, NBOSSES);
}

#ifndef GUEST_LEVEL
// On a copy of this thread's registers and further down its stack (as sv_prologue.c lua_run)
static uint32_t guest_level(uint32_t species, uint32_t form, uint32_t exp) {
    bool trusted = false;
    Cpu *c = kernel_diag_cpu(&trusted), *mine = trusted ? malloc(sizeof(Cpu)) : NULL;
    if (!mine) return 0;
    memcpy(mine, c, sizeof *mine);
    mine->sp = (c->sp - 0x1000) & ~15ull;
    mine->x[0] = species, mine->x[1] = form, mine->x[2] = exp;
    guest_call(mine, LEVEL_FN);
    uint32_t level = (uint32_t)mine->x[0] & 0xff;
    free(mine);
    return level;
}
#define GUEST_LEVEL guest_level
#endif
static uint32_t exp_at(uint32_t species, uint32_t form, int level) {  // the least it has at that level; 0: not known
    uint32_t lo = 0, hi = EXP_MAX;
    if (level <= 1 || GUEST_LEVEL(species, form, hi) != 100) return 0;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if ((int)GUEST_LEVEL(species, form, mid) >= level) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
// The party's experience at the cap, worked out here, on a thread of the game's and without the lock: the store itself
// (rt_sv_nuzlocke_exp) comes with the Pokémon's lock held, in the middle of anything
static void limits_update(void) {
    uint64_t c[6];
    typeof(limits[0]) now[6] = {0};
    int n = party(c), level = cap;
    for (int i = 0; i < n; i++) {
        uint16_t w[0x148 / 2];
        int a = read_block(c[i], w, 0);
        if (!a) continue;
        now[i].ec = w[0] | (uint32_t)w[1] << 16, now[i].species = w[a], now[i].form = w[a + 14] & 0xff, now[i].cap = level;
        int k = 0;  // (its place in the party may be another one than before)
        while (k < 6 && (limits[k].ec != now[i].ec || limits[k].cap != level)) k++;
        if (k < 6 && limits[k].species == now[i].species && limits[k].form == now[i].form) {
            now[i].exp = limits[k].exp;
            continue;
        }
        if (now[i].ec && level) now[i].exp = exp_at(now[i].species, now[i].form, level);
        if (tracing() && now[i].ec) LOG("[nuzlocke] %08x species %u form %u, family %d: experience %u at level %d\n", now[i].ec, now[i].species, now[i].form, family_of(c[i]), now[i].exp, level);
    }
    if (!memcmp(now, limits, sizeof now)) return;
    pthread_mutex_lock(&lock);  // (all at once: a Pokémon moved in the party is never without its limit)
    for (int i = 0; i < 6; i++)  // (what the player was told already stays told)
        for (int k = 0; k < 6; k++) if (limits[k].told && limits[k].ec == now[i].ec && limits[k].cap == now[i].cap) now[i].told = true;
    memcpy(limits, now, sizeof limits);
    pthread_mutex_unlock(&lock);
}

bool rt_sv_nuzlocke_wants_scripts(void) { return rt_sv_nuzlocke_strict(); }
void rt_sv_nuzlocke_script(uint64_t globals) {  // (every 4th game frame)
    static unsigned n;
    bool slow = n++ % 16 == 0;
    pthread_mutex_lock(&lock);
    bool on = running() && started;
    if (on) battle_update(globals), tower_update();
    if (on && slow) sv_battle_rules_hook(), cap_update(globals);
    pthread_mutex_unlock(&lock);
    if (on && slow) limits_update();
}

RT_ON_RESET(sv_nuzlocke_reset) {  // (back at the start screen: the next game reads the file again; its memory is new)
    pthread_mutex_lock(&lock);
    forget();
    mode = choice = -1, items_are_off = items_unknown = blessing_unknown = screen = false, last_party = 0;
    blessing_pp = NULL;
    publish();
    pthread_mutex_unlock(&lock);
}

// ---- for the F1 menu
void rt_sv_nuzlocke_status(NuzlockeStatus *st) {
    uint64_t c[6];
    memset(st, 0, sizeof *st);
    pthread_mutex_lock(&lock);
    st->on = mode > 0, st->started = started, st->over = over, st->given_up = given_up;
    st->dead = ndead, st->areas = nareas, st->families = nfamilies, st->cap = cap, st->boss = cap_boss < 0 ? NULL : BOSSES[cap_boss].name;
    st->tower = tower.on, st->events = nevents;
    for (int i = mode > 0 ? party(c) : 0; i-- > 0;)
        if (!is_egg(c[i])) st->party++, st->alive += !is_dead(core_ec(c[i]));
    pthread_mutex_unlock(&lock);
}
bool rt_sv_nuzlocke_event(int i, NuzlockeEvent *out) {  // the i-th latest
    pthread_mutex_lock(&lock);
    bool ok = i >= 0 && i < nevents;
    if (ok) {
        const int k = nevents - 1 - i;
        out->when = events[k].when;
        memcpy(out->kind, events[k].kind, sizeof out->kind), memcpy(out->text, events[k].text, sizeof out->text);
    }
    pthread_mutex_unlock(&lock);
    return ok;
}

static void log_party(void) {  // (the party, whenever it changes)
    uint64_t c[6];
    int n = party(c), o = 0;
    uint32_t h = (uint32_t)n;
    for (int i = 0; i < n; i++) h = h * 31 + core_ec(c[i]);
    if (h == last_party) return;
    last_party = h;
    if (n && over && !given_up) screen = true;  // (a save whose run is over, loaded)
    char line[200] = "";
    for (int i = 0; i < n; i++)
        o += snprintf(line + o, sizeof line - o, " %08x%s%s", core_ec(c[i]), is_egg(c[i]) ? " egg" : "", is_dead(core_ec(c[i])) ? " dead" : "");
    LOG("[nuzlocke] party of %d:%s\n", n, line);
}

// The HP to store. ec, level, max: the Pokémon's; old: its HP now; hp: what the game stores; caller: who asked.
uint32_t rt_sv_nuzlocke_hp(uint32_t ec, uint32_t level, uint32_t max, uint32_t old, uint32_t hp, uint64_t caller) {
    pthread_mutex_lock(&lock);
    if (mode < 0) start();
    uint32_t out = hp;
    const bool room = mode > 0 && linkplay_in_room();
    if (mode) log_party(), tower_update(), items_off(!given_up && !room), blessing_off(!given_up && !room && !tower.on), start_check();
    if (mode && ec && started && !over && !given_up && !room) {  // (EC 0: a Pokémon being made, not one yet)
        const char *what = NULL;
        if (is_dead(ec)) {
            if (hp && !tower.on && (caller == HEAL_FULL || caller == HEAL_ITEM) && party_dead()) {
                over = true, screen = true, what = "THE WHOLE PARTY IS DEAD: game over";
                event("over", false, ""), publish(), state_write();
            } else {
                out = 0;
                if (hp) what = "heal blocked";
            }
        } else if (old && (!hp || (mode == 2 && hp < old && hp != max)) && in_party(ec)) {
            if (tower.on) what = "in the Battle Tower: not a death";
            else {
                char name[40], line[96];
                mon_name(in_party(ec), name, sizeof name);
                out = 0, what = "DIED";
                if (ndead < MAX_DEAD) {
                    dead_info[ndead].level = (uint8_t)level;
                    memcpy(dead_info[ndead].name, name, sizeof name);
                    dead[ndead++] = ec;
                }
                snprintf(line, sizeof line, "Lv.%u %s", level, name);
                event("dead", false, line), state_write();
                menu_nuzlocke_died(name, (int)level);
            }
        }
        if (what || (tracing() && hp != old && in_party(ec)))
            LOG("[nuzlocke] ec %08x Lv.%u HP %u -> %u of %u, stored %u, from %#llx: %s\n", ec, level, old, hp, max, out,
                (unsigned long long)caller, what ? what : "as it is");
    }
    pthread_mutex_unlock(&lock);
    return out;
}

// The experience to store (hook: tools/sv_patches.py). Up to the cap and not a point more; one past it already stays where it is
uint32_t rt_sv_nuzlocke_exp(uint32_t ec, uint32_t old, uint32_t exp) {
    if (!rt_sv_nuzlocke_strict() || !ec || exp <= old) return exp;
    pthread_mutex_lock(&lock);
    uint32_t out = exp;
    uint64_t core = running() && started && cap ? in_party(ec) : 0;
    for (int i = 0; core && i < 6; i++) {
        if (limits[i].ec != ec || !limits[i].exp || exp <= limits[i].exp) continue;
        out = old > limits[i].exp ? old : limits[i].exp;
        LOG("[nuzlocke] ec %08x experience %u -> %u, stored %u: level cap %d\n", ec, old, exp, out, limits[i].cap);
        if (!limits[i].told) {
            limits[i].told = true;
            menu_nuzlocke_cap(-limits[i].cap);
        }
        break;
    }
    if (tracing() && core && out == exp) LOG("[nuzlocke] ec %08x experience %u -> %u\n", ec, old, exp);
    pthread_mutex_unlock(&lock);
    return out;
}

// BattleLab only reads the battle UI. Do not enable the challenge rules.
#include <stdatomic.h>

static int last_lab_view;
RT_ON_RESET(lab_view_reset){last_lab_view=0;}
// The ball selector is drawn in the command HUD and does not create
// a modal view. Its state enum is stored on the selector instance.
int lab_picker_state(uint64_t slot){
    uint64_t self=lua_table((const uint8_t*)slot);
    const uint8_t *state=lua_at(lua_table(lua_at(self,3)),1);
    return state&&state[8]==3?(int)rd64((uint64_t)state):-1;
}

void lab_view(uint64_t globals) {
    extern uint64_t renderer_present_count(void);
    if (renderer_present_count()<650) return;
    extern _Atomic int native_mode;
    if (!native_mode) {
        extern void native_init(void);
        native_init();
        native_mode=1;
    }
    int status = 0;
    for (int i = 0; i < 8; i++) {
        uint64_t v = rt_sv_view(globals, "CA5A5606298DDCB29", i);
        if (!v) break;
        status = 1;
        uint64_t ui = lua_table(lua_at(v, 12));
        if (!lua_true(lua_at(ui, 5))) continue;
        status = lua_true(lua_at(ui, 13)) && !lua_true(lua_at(lua_table(lua_at(v,13)), MUST_CATCH)) ? 3 : 2;
        break;
    }
    extern _Atomic int native_overlay;
    native_overlay=status==3&&lua_table(lua_at(rt_sv_view(globals,"CF1BC0419D30C42CE",0),14));
    if (status != last_lab_view) {
        LOG("[walk] frame %llu view %d\n", (unsigned long long)renderer_present_count(),status);
        last_lab_view = status;
        extern void native_toggle(int);
        native_toggle(status==3);
    }
}
