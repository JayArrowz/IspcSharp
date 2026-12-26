"""Exercise native batch boundaries that are uncommon on the timed traces."""
import ctypes as c
from random import Random

lib = c.CDLL("target/aot/Visibility.so")
# Match the JVM host and initialise NativeAOT before the first batch.
if lib.lanes() <= 1 or not __debug__:
    raise RuntimeError("Requires vector lanes and enabled Python assertions")
lib.plan_players.argtypes = [c.POINTER(t) for t in (
    c.c_int, c.c_int, c.c_ushort, c.c_ubyte, c.c_uint64, c.c_uint64, c.c_int64)] + [c.c_int]
lib.pack.argtypes = [c.POINTER(c.c_int), c.POINTER(c.c_ubyte), c.c_int, c.c_int]
lib.npcs.argtypes = [c.POINTER(c.c_int)] * 3 + [c.c_int]
lib.rebuild.argtypes = [c.POINTER(t) for t in (c.c_ubyte, c.c_uint64, c.c_ushort, c.c_ushort)] + [c.c_int]
rng = Random(243)
slots = 2048
view = (c.c_int * (11 + 2 * slots))()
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
        cache = (c.c_uint64 * 75)()
        changes = (c.c_int64 * 97)(1)
        assert lib.plan_players(data, view, order, stationary, flags, cache, changes, mode) == len(ids)
        assert list(stationary) == state
        assert [bool(cache[i // 64] >> (i % 64) & 1) for i in range(1, slots)] == visible[1:]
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


def incremental(mode):
    # A full scalar rebuild is the reference for each state transition.
    initial = view[:11]
    state = (c.c_uint64 * 75)()
    flags = (c.c_uint64 * 32)()
    order = (c.c_ushort * slots)()
    stationary = (c.c_ubyte * slots)()
    view[7:11] = [5, 15, 0, 42]
    for i in range(1, slots):
        data[i::slots] = [200, 200, 1, 0, 0]
    for tick in range(1, 50):
        changes = (c.c_int64 * 97)(tick)
        changes[33:65] = [20000] * 32
        changes[65:97] = [-1] * 32
        if tick == 10:
            view[0] += 1
        if tick == 15:
            view[7] += 2
        if tick == 20:
            view[5] -= 4
        if tick == 25:
            view[2] = 0
        if tick == 30:
            view[10] = 65
        if tick % 3 == 0:
            flags[1] ^= 1 << 1
        for i in rng.sample(range(1, slots), (0, 2, 100, 1200)[tick % 4]):
            x = rng.randrange(83, 200)
            data[i::slots] = [x, 200, rng.choice([-1, 0, 1]), rng.randrange(2), 0]
            word = i // 64
            changes[1 + word] |= 1 << (i % 64)
            changes[33 + word] = min(changes[33 + word], x)
            changes[65 + word] = max(changes[65 + word], x)
        if tick == 13:
            continue  # gap in root-world processing invalidates all words
        fresh = (c.c_uint64 * 75)()
        for cache, engine in ((fresh, 0), (state, mode)):
            assert lib.plan_players(data, view, order, stationary, flags, cache, changes, engine) == 0
        assert state[:32] == fresh[:32], (tick, mode)
    view[:11] = initial


def priority_transitions(mode):
    # The last bit of a word, including a change to only the viewer override.
    state = (c.c_uint64 * 75)()
    flags = (c.c_uint64 * 32)()
    order = (c.c_ushort * slots)()
    stationary = (c.c_ubyte * slots)()
    view[7:11] = [5, 15, 0, 42]
    index = 127
    for tick, (x, level, normal, priority, expected) in enumerate([
        (110, 1, 0, 0, False),  # beyond the reduced radius
        (110, 1, 0, 1, True),   # viewer override only
        (110, 1, 0, 0, False),
        (110, 1, 1, 0, True),   # global priority only
        (110, -1, 1, 0, False), # hidden
        (105, 1, 0, 0, True),
        (200, 1, 0, 0, False),  # leaving must clear a cached hit
        (201, 1, 0, 0, False),  # distant and previously invisible
        (100, 1, 0, 0, True),
        (100, 1, 0, 0, True),   # no changes
    ], 1):
        flags[1] = priority << 63
        changes = (c.c_int64 * 97)(tick)
        if data[index::slots][:4] != [x, 200, level, normal]:
            data[index::slots] = [x, 200, level, normal, 0]
            changes[2] = 1 << 63
            changes[34] = changes[66] = x
        assert lib.plan_players(data, view, order, stationary, flags, state, changes, mode) == 0
        assert bool(state[1] >> 63) == expected, (mode, tick)


def overflow(cap, extra, hidden=None):
    # Reference implementation of RSProt's first-lowest replacement rule.
    n = cap + extra
    ids = rng.sample(range(65535), n)
    seen = (c.c_int * 65536)()
    entries = []
    for k, index in enumerate(ids):
        data[k::slots] = [100, 200, -1 if k == hidden else 1, 15, index]
        seen[index] = rng.randrange(2)
        entries.append((index << 2) | (0 if k == hidden else 1 + seen[index]))
    selected = entries[:cap]
    for entry in entries[cap:]:
        if entry & 3 == 2:
            for k, existing in enumerate(selected):
                if existing & 3 == 1:
                    selected[k] = entry
                    break
    for mode in (0, 1):
        view[7:11] = [15, cap, n, 1]
        assert lib.npcs(data, view, seen, mode) == n
        if (hidden is not None and hidden < cap) or extra > 16:
            assert view[8] == 0
            assert view[11:11+n] == [entry & 3 for entry in entries]
        else:
            assert view[8] == cap and view[11:11+cap] == selected


def movement(count, wide, npc_widths=()):
    npc = bool(npc_widths)
    capacity = slots * 6
    fields = (c.c_int * (capacity * 2))()
    stream = []
    for i in range(count):
        prefix = 0 if npc else rng.choice([0, 2, 3])
        width = rng.choice([2, 5, 6, 8, 11, 13, 15])
        if npc:
            width = npc_widths[i % len(npc_widths)]
        if wide and i % 7 == 0:
            width = 32 if prefix == 0 else 30
        bits = rng.getrandbits(width)
        fields[i] = width | (prefix << 8)
        fields[capacity + i] = bits
        stream.append((f"{prefix:02b}" if prefix else "") + f"{bits:0{width}b}")
    binary = "".join(stream)
    binary += "0" * (-len(binary) % 8)
    expected = int(binary or "0", 2).to_bytes(len(binary) // 8, "big")
    for mode in (0, 1):
        dest = (c.c_ubyte * (capacity * 4 + 1))()
        dest[len(expected)] = 0xab
        assert lib.pack(fields, dest, count, mode | (2 if npc else 0)) == len(expected)
        assert bytes(dest[:len(expected)]) == expected and dest[len(expected)] == 0xab


for mode in (0, 1):
    incremental(mode)
    priority_transitions(mode)
for n in (0, 1, 7, 8, 9, 15, 16, 31, 32, 65, 2047, slots * 6):
    movement(n, False)
    movement(n, True)
    for layout in ((18, 17, 13), (16, 32)):
        movement(n, False, layout)
        movement(n, True, layout)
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
for limit in (1, 3, 8, 16, 33, 149):
    for excess in (1, 4, 8, 16, 17):
        overflow(limit, excess)
        overflow(limit, excess, 0)
        overflow(limit, excess, limit)
print("Scalar and IspcSharp batch checks passed")
