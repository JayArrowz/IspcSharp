"""Exercise native batch boundaries that are uncommon on the timed traces."""
import ctypes as c
import sys
from random import Random

lib = c.CDLL("target/aot/Visibility.so")
# Match the JVM host and initialise NativeAOT before the first batch.
if lib.lanes() <= 1 or not __debug__:
    raise RuntimeError("Requires vector lanes and enabled Python assertions")
lib.plan_players.argtypes = [c.POINTER(t) for t in (
    c.c_int, c.c_int, c.c_uint64, c.c_ubyte, c.c_uint64, c.c_uint64, c.c_int64)] + [c.c_int]
lib.pack.argtypes = [c.POINTER(c.c_uint), c.POINTER(c.c_ubyte), c.POINTER(c.c_ubyte), c.c_int, c.c_int, c.c_int]
lib.npcs.argtypes = [c.POINTER(c.c_int)] * 3 + [c.c_int]
gpu = "--gpu" in sys.argv
if gpu:
    lib.gpu_batch.argtypes = [c.c_int, c.POINTER(c.c_int), c.c_int, c.c_int]
lib.rebuild.argtypes = [c.POINTER(t) for t in (c.c_ubyte, c.c_uint64, c.c_ushort, c.c_ushort)] + [c.c_int]
rng = Random(243)
slots = 2048
view = (c.c_int * (11 + 2 * slots))()
data = (c.c_int * (slots * 5))()
view[:7] = [100, 200, 1, 87, 185, 114, 215]


def snapshot(tick):
    changes = (c.c_int64 * 257)(tick)
    for word in range(32):
        for axis in range(2):
            start = axis * slots + word * 64
            coords = data[start + (word == 0):start + 64]
            changes[129 + axis * 64 + word] = min(coords)
            changes[161 + axis * 64 + word] = max(coords)
        changes[97 + word] = sum(data[4 * slots + word * 64 + j] << j
                                 for j in range(64) if word or j)
    return changes


def player_gpu(flags):
    prefix, words = 13 * slots, slots * 64
    block = (c.c_int * (prefix + words))()
    viewer = view[10]
    offset = (prefix + viewer * 64) * 4
    c.memmove(c.byref(block, offset), flags, c.sizeof(flags))
    assert lib.gpu_batch(0, block, len(block), words) == words
    # The next tick updates coordinates and view, retaining overrides on device.
    c.memset(c.byref(block, offset), 0, c.sizeof(flags))
    block[:4 * slots] = data[:4 * slots]
    start = 4 * slots + viewer * 9
    block[start:start + 9] = view[:9]
    assert lib.gpu_batch(0, block, prefix, words) == words


def player_case(radius, preferred, move_every=11, high_probability=0.3):
    # Root-world low lists are sorted and exclude high-resolution members.
    members = (c.c_uint64 * 32)()
    ids = []
    for i in range(1, slots):
        if rng.random() < high_probability:
            members[i // 64] |= 1 << (i % 64)
        else:
            ids.append(i)
    order = [i | (rng.randrange(2) << 15) for i in ids]
    flags = (c.c_uint64 * 32)(*(rng.getrandbits(64) for _ in range(32)))
    view[7:11] = [radius, preferred, len(ids), 42]
    for i in range(1, slots):
        data[i::slots] = [rng.randrange(82, 119), rng.randrange(182, 219),
                          rng.choice([-1, 0, 1, 1]), rng.randrange(2), int(i % move_every == 0)]

    expected = [[], []]
    visible = [False] * slots
    for i in range(1, slots):
        x, z, level, normal, _ = data[i::slots]
        distance = preferred if normal or flags[i // 64] & (1 << (i % 64)) else radius
        visible[i] = i != 42 and level >= 0 and (distance == 2147483647 or
            (level == 1 and max(abs(x - 100), abs(z - 200)) <= distance and 87 <= x <= 114 and 185 <= z <= 215))
    state = [0] * slots
    for which in (0, 1):
        skips = 0
        for entry in order:
            if entry >> 15 == which:
                continue
            i = entry & 2047
            hit, moved = visible[i], data[4 * slots + i]
            state[i] = entry >> 15
            if hit or moved:
                expected[which].append((skips << 12) | (hit << 11) | i)
                skips = 0
            else:
                skips += 1
                state[i] |= 2
        expected[which].append(skips << 12)
    if gpu:
        player_gpu(flags)
    for mode in ((0, 1, 2) if gpu else (0, 1)):
        stationary = (c.c_ubyte * slots)()
        for entry in order:
            stationary[entry & 2047] = entry >> 15
        # Existing high entries must never be marked by the low passes.
        for i in range(1, slots):
            if members[i // 64] & (1 << (i % 64)):
                stationary[i] = state[i] = i & 1
        cache = (c.c_uint64 * 75)()
        changes = snapshot(1)
        assert lib.plan_players(data, view, members, stationary, flags, cache, changes, mode) == len(ids)
        assert list(stationary) == state
        assert [bool(cache[i // 64] >> (i % 64) & 1) for i in range(1, slots)] == visible[1:]
        for p, plan in enumerate(expected):
            start = 11 + p * slots
            assert view[start:start+len(plan)] == plan


def quiet_pass(mode, prior):
    # A whole pass of skips reaches the 11-bit limit. A final movement
    # consumes one slot and flushes the run, even at bit 63 of the last word.
    columns = (c.c_int * (slots * 4))()
    members = (c.c_uint64 * 32)()
    priority = (c.c_uint64 * 32)()
    cache = (c.c_uint64 * 75)()
    view[7:11] = [15, 15, slots - 1, 42]
    first = 11 + (1 - prior) * slots
    other = 11 + prior * slots
    for tick in (1, 2):
        flags = (c.c_ubyte * slots)(0, *([prior] * (slots - 1)))
        changes = (c.c_int64 * 257)(tick)
        if tick == 2:
            changes[97 + 31] = 1 << 63
        assert lib.plan_players(columns, view, members, flags, priority, cache, changes, mode) == slots - 1
        assert view[other] == flags[0] == 0
        if tick == 1:
            assert view[first] == 2047 << 12
            assert flags[1:] == [prior | 2] * 2047
        else:
            assert view[first:first + 2] == [(2046 << 12) | 2047, 0]
            assert flags[1:-1] == [prior | 2] * 2046 and flags[-1] == prior


def npc_gpu(count, tracked):
    blocks = (count + 31) // 32
    membership = 11 * slots
    base = membership + 2048
    queries = base + blocks * 160
    block = (c.c_int * (queries + blocks + 1))()
    viewer = slots - 1
    block[viewer * 11:viewer * 11 + 11] = [*view[:8], 0, 2048, membership]
    for index in tracked:
        block[membership + (index >> 5)] |= 1 << (index & 31)
    # A different viewer occupies the first mask. Check nonzero offsets.
    block[queries] = base
    for b in range(blocks):
        start = base + b * 160
        block[queries + 1 + b] = (viewer << 21) | start
        for column in range(5):
            src = slots * column + b * 32
            dest = start + 32 * column
            block[dest:dest + 32] = data[src:src + 32]
    assert lib.gpu_batch(1, block, len(block), blocks + 1) == blocks + 1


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
    if gpu and count:
        npc_gpu(count, tracked)
    for mode in ((0, 1, 3) if gpu and count else (0, 1)):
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
    members = (c.c_uint64 * 32)(*([-1] * 32))
    stationary = (c.c_ubyte * slots)()
    view[7:11] = [5, 15, 0, 42]
    for i in range(1, slots):
        data[i::slots] = [200, 200, 1, 0, 0]
    for tick in range(1, 50):
        changes = (c.c_int64 * 257)(tick)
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
        changes[97:] = snapshot(tick)[97:]
        if tick == 13:
            continue  # gap in root-world processing invalidates all words
        fresh = (c.c_uint64 * 75)()
        for cache, engine in ((fresh, 0), (state, mode)):
            assert lib.plan_players(data, view, members, stationary, flags, cache, changes, engine) == 0
        assert state[:32] == fresh[:32], (tick, mode)
    view[:11] = initial


def priority_transitions(mode):
    # The last bit of a word, including a change to only the viewer override.
    state = (c.c_uint64 * 75)()
    flags = (c.c_uint64 * 32)()
    members = (c.c_uint64 * 32)(*([-1] * 32))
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
        changes = (c.c_int64 * 257)(tick)
        if data[index::slots][:4] != [x, 200, level, normal]:
            data[index::slots] = [x, 200, level, normal, 0]
            changes[2] = 1 << 63
            changes[34] = changes[66] = x
        changes[97:] = snapshot(tick)[97:]
        assert lib.plan_players(data, view, members, stationary, flags, state, changes, mode) == 0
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
    widths = (c.c_ubyte * count)()
    values = (c.c_uint * count)()
    stream = []
    for i in range(count):
        width = npc_widths[i % len(npc_widths)] if npc_widths else rng.choice([2, 5, 6, 8, 11, 13, 15])
        if wide and i % 7 == 0:
            width = 32
        widths[i] = width
        values[i] = rng.getrandbits(width)
        stream.append(f"{values[i]:0{width}b}")

    def encode(parts):
        binary = "".join(parts)
        binary += "0" * (-len(binary) % 8)
        return int(binary or "0", 2).to_bytes(len(binary) // 8, "big")

    for split in {0, count // 2, count}:
        expected = encode(stream[:split]) + encode(stream[split:])
        for mode in (0, 1):
            dest = (c.c_ubyte * (count * 4 + 1))()
            dest[len(expected)] = 0xab
            assert lib.pack(values, widths, dest, count, split, mode | (2 if npc_widths else 0)) == len(expected)
            assert bytes(dest[:len(expected)]) == expected and dest[len(expected)] == 0xab


for mode in (0, 1):
    quiet_pass(mode, 0)
    quiet_pass(mode, 1)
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
player_case(0, 0, move_every=slots, high_probability=0)
player_case(0, 0, move_every=37, high_probability=0)
player_case(15, 15, move_every=4, high_probability=0)
for r in (0, 1, 15, 16384, 2147483646, 2147483647):
    player_case(r, r)
for radius in (0, 3, 9, 14):
    player_case(radius, 15, high_probability=0)
player_case(5, 15, move_every=1)
for ratio in (0, 0.01, 0.5, 0.99, 1):
    player_case(15, 15, move_every=slots, high_probability=ratio)
player_case(6, 2147483647)
for n in (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 80, 125, 149, slots):
    npc_case(n)
for limit in (1, 3, 8, 16, 33, 149):
    for excess in (1, 4, 8, 16, 17):
        overflow(limit, excess)
        overflow(limit, excess, 0)
        overflow(limit, excess, limit)
if gpu:
    assert lib.gpu_batch(-1, None, 0, 0) == 0
    print("GPU visibility and device data reuse checks passed")
print("Scalar and IspcSharp batch checks passed")
