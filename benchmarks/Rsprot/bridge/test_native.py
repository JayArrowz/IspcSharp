"""Exercise native batch boundaries that are uncommon on the timed traces."""
import ctypes as c
from random import Random

lib = c.CDLL("target/aot/Visibility.so")
# Match the JVM host and initialise NativeAOT before the first batch.
if lib.lanes() <= 1 or not __debug__:
    raise RuntimeError("Requires vector lanes and enabled Python assertions")
lib.players.argtypes = [c.POINTER(t) for t in (c.c_int, c.c_int, c.c_ushort, c.c_ubyte, c.c_uint64)] + [c.c_int]
lib.npcs.argtypes = [c.POINTER(c.c_int)] * 3 + [c.c_int]
lib.rebuild.argtypes = [c.POINTER(t) for t in (c.c_ubyte, c.c_uint64, c.c_ushort, c.c_ushort)] + [c.c_int]
rng = Random(243)
slots = 2048
view = (c.c_int * (11 + 3 * slots))()
data = (c.c_int * (slots * 5))()
view[:7] = [100, 200, 1, 87, 185, 114, 215]


def player_case(radius, preferred, move_every=11, ordered=False):
    # Random order, both previous activity states, hidden/offline slots,
    # global and viewer-specific priority, and coarse position changes.
    ids = list(range(1, slots))
    if not ordered:
        rng.shuffle(ids)
    order = (c.c_ushort * slots)(*(i | (rng.randrange(2) << 15) for i in ids))
    flags = (c.c_uint64 * 32)(*(rng.getrandbits(64) for _ in range(32)))
    view[7:11] = [radius, preferred, len(ids), 42]
    for i in ids:
        data[i::slots] = [rng.randrange(82, 119), rng.randrange(182, 219),
                          rng.choice([-1, 0, 1, 1]), rng.randrange(2), int(i % move_every == 0)]
    data[4 * slots] = sum(data[4 * slots + 1:])
    expected = [[], []]
    visible = [False] * slots
    state = [0] * slots
    for which in (0, 1):
        skips = 0
        for entry in order[:len(ids)]:
            if entry >> 15 == which:
                continue
            i = entry & 2047
            x, z, level, normal, moved = data[i::slots]
            priority = normal or flags[i // 64] & (1 << (i % 64))
            distance = preferred if priority else radius
            in_view = level == 1 and max(abs(x - 100), abs(z - 200)) <= distance
            hit = i != 42 and level >= 0 and (distance == 2147483647 or
                  (in_view and 87 <= x <= 114 and 185 <= z <= 215))
            visible[i] = hit
            state[i] = entry >> 15
            if hit or moved:
                expected[which].append((skips << 12) | (hit << 11) | i)
                skips = 0
            else:
                skips += 1
                state[i] |= 2
        expected[which].append(skips << 12)
    for mode in (0, 1):
        stationary = (c.c_ubyte * slots)()
        for entry in order[:len(ids)]:
            stationary[entry & 2047] = entry >> 15
        assert lib.players(data, view, order, stationary, flags, mode) == len(ids)
        assert list(stationary) == state
        assert list(map(bool, view[12 + 2 * slots:])) == visible[1:]
        for p, plan in enumerate(expected):
            start = 11 + p * slots
            assert view[start:start+len(plan)] == plan


def npc_case(count):
    # Cover signed JVM shorts, including indices above 32,767.
    ids = rng.sample(range(65535), count)
    tracked = set(ids[:149:2])
    previous = (c.c_int * 65536)()
    for index in ids:
        previous[index] = 17 if index in tracked else 16
    view[7:11] = [12, 0, count, 17]
    expected = []
    for i, index in enumerate(ids):
        x, z = rng.randrange(80, 121), rng.randrange(180, 221)
        level, radius = rng.choice([-1, 0, 1, 1]), rng.randrange(24)
        data[i::slots] = [x, z, level, radius, index]
        hit = level == 1 and 87 <= x <= 114 and 185 <= z <= 215
        hit = hit and max(abs(x - 100), abs(z - 200)) <= max(12, radius)
        expected.append(0 if not hit else 2 if index in tracked else 1)
    for mode in (0, 1):
        view[11:11+count] = [-1] * count
        assert lib.npcs(data, view, previous, mode) == count
        assert view[11:11+count] == expected


def rebuild_case(probability):
    members = (c.c_uint64 * 32)()
    state = [rng.randrange(4) for _ in range(slots)]
    expected = [[], []]
    for i in range(1, slots):
        high = rng.random() < probability
        if high:
            members[i // 64] |= 1 << (i % 64)
        expected[high].append(i | ((state[i] >> 1) << 15))
    for mode in (0, 1):
        flags = (c.c_ubyte * slots)(*state)
        low, high = (c.c_ushort * slots)(), (c.c_ushort * slots)()
        n = lib.rebuild(flags, members, low, high, mode)
        assert n == len(expected[1])
        assert high[:n] == expected[1] and low[:slots - 1 - n] == expected[0]
        assert list(flags) == [state[0]] + [s >> 1 for s in state[1:]]


for probability in (0, 0.01, 0.5, 1):
    rebuild_case(probability)
player_case(0, 0, move_every=slots, ordered=True)
player_case(0, 0, move_every=37, ordered=True)
player_case(15, 15, move_every=4, ordered=True)
for r in (0, 1, 15, 16384, 2147483646, 2147483647):
    player_case(r, r)
for radius in (0, 3, 9, 14):
    player_case(radius, 15, ordered=True)
player_case(5, 15, move_every=1)
player_case(6, 2147483647)
for n in (0, 1, 7, 8, 9, 15, 16, 17, 80, 125, 149, slots):
    npc_case(n)
print("Scalar and IspcSharp batch checks passed")
