"""Build an overlay from the exact Maven sources, leaving the stock jar unchanged."""
import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile

from stream_overlay import add_stream
from resident_overlay import add_resident, driver

parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--resident", action="store_true")
mode.add_argument("--pipeline", action="store_true", help="Generate the separate GPU packet overlay")
args = parser.parse_args()
pipeline = args.pipeline or args.resident
adapt = add_resident if args.resident else add_stream

source = Path("target/model-sources.jar")
if hashlib.sha256(source.read_bytes()).hexdigest() != "f9146e87c4c207281af2beb1f7027554a7e7f9287fc9954009dd632195333665":
    raise SystemExit("Unexpected RSProt sources")
out = Path("target/resident-overlay" if args.resident else "target/stream-overlay" if pipeline else "target/overlay")
out.mkdir(exist_ok=True)
for path in ("bridge/GpuBatch.kt", "bridge/Batch.kt", "bridge/Bits.kt", "bridge/Zones.kt", "bridge/NpcBits.kt",
             "bridge/RetainedNpcs.kt", "jvm/ViewerWorker.kt"):
    if pipeline and path == "bridge/Batch.kt":
        (out / "Batch.kt").write_text(adapt("Batch", Path(path).read_text()))
    else:
        shutil.copy(path, out)
if args.resident:
    shutil.copy("bridge/Resident.kt", out)
    (out / "Bench.kt").write_text(driver())
elif pipeline:
    shutil.copy("bridge/Stream.kt", out)
jar = zipfile.ZipFile(source)


def patch(name, changes):
    path, = [p for p in jar.namelist() if p.endswith("/" + name + ".kt")]
    code = jar.read(path).decode().replace("\r\n", "\n")
    for before, after in changes:
        if code.count(before) != 1:
            raise SystemExit(f"Unexpected {name} source at {before}")
        code = code.replace(before, after)
    if name == "PlayerInfo":
        code = code.replace("buffer: BitBuf,", "buffer: bench.Bits,")
        code = code.replace("bitBuf.use {", "bitBuf.pass(buffer) {")
        start = code.index("        for (i in 1 until PROTOCOL_CAPACITY)", code.index("internal fun postUpdate()"))
        end = code.index("        observerExtendedInfoFlags.reset()", start)
        code = code[:start] + """        highResolutionCount = bench.Batch.rebuild(stationary, highResolutionPlayers,
            lowResolutionIndices, highResolutionIndices)
        lowResolutionCount = PROTOCOL_CAPACITY - 1 - highResolutionCount
""" + code[end:]
    if name in ("NpcInfoProtocol", "NpcInfo"):
        # Preserve the original ascending world order, including the separate
        # registration pass that must follow every removal.
        indent = " " * (12 if name == "NpcInfoProtocol" else 8)
        before = f"""for (details in this.details) {{
{indent}    if (details == null) {{
{indent}        continue
{indent}    }}"""
        assert code.count(before) == (3 if name == "NpcInfoProtocol" else 1)
        code = code.replace(before, "for (details in activeWorlds) {")
    if name == "NpcInfo":
        assert code.count("buffer: BitBuf,") == 5
        code = code.replace("buffer: BitBuf,", "buffer: bench.NpcBits,")
        start = code.index("        val topKArray =", code.index("private fun isSelected("))
        end = code.index("    }\n", code.index("return topKArray.contains", start))
        code = code[:start] + "        return bench.Batch.scratch.contains(avatar.details.index)\n" + code[end:]
    (out / (name + ".kt")).write_text(adapt(name, code) if pipeline else code)


# Recycle only when the recycler owns the last reference. Timeout and
# multi-owner cases retain the published release semantics.
patch("ByteBufRecycler", [
    ("                    if (refCount > 0) {", """                    if (refCount == 1 && bench.Batch.recycle(next.buffer)) {
                        iterator.remove()
                        continue
                    }
                    if (refCount > 0) {"""),
])
allocation = ("allocator.buffer(BUF_CAPACITY, BUF_CAPACITY)", "bench.Batch.acquire(allocator, BUF_CAPACITY)")


def cache_masks(name, allowed, index, observer):
    arguments = f"            {index},\n            {observer},"
    original = "        writer.pExtendedInfo(\n            buffer,\n" + arguments + """
            flag,
            blocks,
        )"""
    # Keep the real writer for the first occurrence, other clients and
    # observer-dependent blocks. Filter and chat/appearance tracking run first.
    guard = ""
    extra = []
    if name == "NpcAvatarExtendedInfo":
        # A hit has a distinct encoding for its player source. Only share
        # the common variant, never a source's version, even for multiple hits.
        guard = """ &&
            (flag and HITMARKS == 0 ||
                (writer is net.rsprot.protocol.game.outgoing.codec.npcinfo.extendedinfo.writer.NpcAvatarExtendedInfoDesktopWriter &&
                 blocks.hitmarkList.elements.none { it.sourceIndex == observerIndex + 0x10000 }))"""
        extra = [
            ("        maskCache.reset()", "        maskCache.reset()\n        promotionFlags = -1"),
            ("    internal fun getLowToHighResChangeExtendedInfoFlags(): Int {", """
    // The protocol publishes immutable blocks before the compute phase.
    // Concurrent first readers may compute the same value.
    @Volatile private var promotionFlags = -1
    internal fun getLowToHighResChangeExtendedInfoFlags(): Int {
        val cached = promotionFlags
        if (cached != -1) return cached
        return computePromotionFlags().also { promotionFlags = it }
    }

    private fun computePromotionFlags(): Int {"""),
        ]
    patch(name, [
        ("    internal fun postUpdate() {", """    private val maskCache = bench.MaskCache()

    internal fun postUpdate() {
        maskCache.reset()"""),
        (original, f"""        val reusable = oldSchoolClientType == OldSchoolClientType.DESKTOP &&
            flag and ({allowed}).inv() == 0{guard}
        val out = buffer.buffer
        if (!reusable || !maskCache.copyTo(out, flag)) {{
            val start = out.writerIndex()
            writer.pExtendedInfo(buffer, {index}, {observer}, flag, blocks)
            if (reusable) maskCache.remember(out, start, flag)
        }}"""),
    ] + extra)


cache_masks("PlayerAvatarExtendedInfo", "SAY or SEQUENCE or APPEARANCE or MOVE_SPEED or FACE",
            "localIndex", "observer.localIndex")
cache_masks("NpcAvatarExtendedInfo", "SAY or SEQUENCE or HITMARKS",
            "avatarIndex", "observerIndex")

patch("WorldEntityInfo", [
    ("private var rootBuildArea:", "internal var rootBuildArea:"),
])
patch("PlayerInfoProtocol", [
    ("        prepare()\n        putBitcodes()", """        prepare()
        bench.Batch.beginPlayers()
        for (i in 1 until PROTOCOL_CAPACITY) {
            val info = getPlayerInfo(i)
            if (bench.Batch.gpuPlayers) info?.prepareGpuView()
            bench.Batch.snapshot(i, info, worldEntityIndices[i],
                lowResolutionPositionRepository.getBuffer(i))
        }
        bench.Batch.dispatchPlayers()
        putBitcodes()"""),
])
patch("PlayerInfo", [
    allocation,
    # 32 visibility words, 32 priority words, 11 view/tick fields.
    ("    private val stationary = ByteArray(PROTOCOL_CAPACITY)", """    private val stationary = ByteArray(PROTOCOL_CAPACITY)
    private val visibilityState = LongArray(2 * (PROTOCOL_CAPACITY ushr 6) + 11)

    internal fun prepareGpuView() {
        avatar.resize(highResolutionCount)
        bench.GpuBatch.player(localIndex, avatar.currentCoord, checkNotNull(worldEntityInfo).rootBuildArea,
            avatar.resizeRange, avatar.preferredResizeRange, highPriorityPlayers)
    }"""),
    # GPU visibility needs this tick's radius before dispatch. Resize exactly once.
    ("        avatar.resize(highResolutionCount)\n        val worldEntityInfo =",
     "        if (!bench.Batch.gpuPlayers) avatar.resize(highResolutionCount)\n        val worldEntityInfo ="),
    ("        val bitBuf = buffer.toBitBuf()", """        val bitBuf = bench.Batch.scratch.bits
        if (bench.Batch.rootOnly) {
            bench.Batch.plan(this, worldEntityInfo.rootBuildArea, highResolutionPlayers, lowResolutionCount,
                stationary, highPriorityPlayers, visibilityState)
        }"""),
    # Login/reallocation, hidden and self checks above this point still apply.
    ("        if (other.avatar.allocateCycle == PlayerInfoProtocol.cycleCount) {\n            return false\n        }",
     """        if (other.avatar.allocateCycle == PlayerInfoProtocol.cycleCount) {
            return false
        }
        if (bench.Batch.rootOnly) return bench.Batch.visible(other.localIndex)"""),
    # Snapshot raw movement once before worker tasks read it. Only the
    # observer-specific prefix is added while building a viewer's stream.
    ("    private var highResMovementBuffer: UnsafeLongBackedBitBuf? = null", """
    private var highResMovementBuffer: UnsafeLongBackedBitBuf? = null
    private var movementWidth = 2
    private var movementCode = 0L"""),
    ("        this.highResMovementBuffer = prepareHighResMovement()", """        val movement = prepareHighResMovement()
        this.highResMovementBuffer = movement
        movementWidth = movement?.readableBits() ?: 2
        movementCode = movement?.gBitsLong(movement.readerIndex(), movementWidth) ?: 0L"""),
    ("""        bitBuf.use { processHighResolution(worldEntityInfo, sourceCoord, sourceWorldIndex, it, skipStationary = true) }
        bitBuf.use { processHighResolution(worldEntityInfo, sourceCoord, sourceWorldIndex, it, skipStationary = false) }""",
     """        bitBuf.high(buffer) { output, skip ->
            processHighResolution(worldEntityInfo, sourceCoord, sourceWorldIndex, output, skip)
        }"""),
    ("pHighRes(buffer, index, hasExtendedInfoBlock, highResBuf)", "pHighRes(buffer, index, hasExtendedInfoBlock, other)"),
    ("        highResBuf: UnsafeLongBackedBitBuf?,", "        other: PlayerInfo,"),
    ("@param highResBuf", "@param other"),
    ("""        buffer.pBits(1, 1)
        if (extendedInfo) {
            extendedInfoIndices[extendedInfoCount++] = index.toShort()
            buffer.pBits(1, 1)
        } else {
            buffer.pBits(1, 0)
        }
        if (highResBuf != null) {
            buffer.pBits(highResBuf)
        } else {
            buffer.pBits(2, 0)
        }""", """        if (extendedInfo) extendedInfoIndices[extendedInfoCount++] = index.toShort()
        buffer.movement(if (extendedInfo) 3 else 2, other.movementWidth, other.movementCode)"""),
    ("        bitBuf.use { processLowResolution(worldEntityInfo, sourceCoord, sourceWorldIndex, it, skipStationary = false) }",
     """        if (bench.Batch.rootOnly) {
            for (pass in 0..1) {
                bitBuf.use { output ->
                    var cursor = bench.Batch.HEADER + pass * bench.Batch.SLOTS
                    while (true) {
                        val event = bench.Batch.scratch.result[cursor++]
                        val run = event ushr 12
                        if (run > 0) pStationary(output, run - 1)
                        val index = event and 2047
                        if (index == 0) break
                        if (event and 2048 != 0) {
                            pLowResToHighRes(output, checkNotNull(protocol.getPlayerInfo(index)))
                        } else {
                            bench.Batch.lowMovement(output, index)
                        }
                    }
                }
            }
            return
        }
        bitBuf.use { processLowResolution(worldEntityInfo, sourceCoord, sourceWorldIndex, it, skipStationary = false) }"""),
])
patch("NpcInfoProtocol", [
    ("        prepareBitcodes()\n        putBitcodes()", """        prepareBitcodes()
        bench.Zones.begin()
        if (bench.Batch.gpuNpcs) {
            bench.GpuBatch.beginNpcs()
            for (i in 1..<PROTOCOL_CAPACITY) npcInfoRepository.getOrNull(i)?.prepareGpuView()
            bench.GpuBatch.npcs()
        }
        putBitcodes()"""),
])
patch("NpcInfo", [
    allocation,
    ("    override fun isDestroyed()", """    internal val activeWorlds = ArrayList<NpcInfoWorldDetails>(1)

    private var gpuCursor = 0

    internal fun prepareGpuView() {
        val root = details[ROOT_WORLD] ?: return
        searchRootWorld(root, renderDistance, zoneSearchRadius, true)
    }

    private fun track(world: NpcInfoWorldDetails) {
        val pos = activeWorlds.binarySearchBy(world.worldId) { it.worldId }
        check(pos < 0)
        activeWorlds.add(pos.inv(), world)
        details[world.worldId] = world
    }

    override fun isDestroyed()"""),
    ("        details[worldId] = detailsStorage.poll(worldId)", "        track(detailsStorage.poll(worldId))"),
    ("        detailsStorage.push(existing)", "        activeWorlds.remove(existing)\n        detailsStorage.push(existing)"),
    ("        this.details[ROOT_WORLD] = details", "        track(details)"),
    ("        details[ROOT_WORLD] = detailsStorage.poll(ROOT_WORLD)", "        track(detailsStorage.poll(ROOT_WORLD))"),
    ("            this.details[index] = null\n        }", "            this.details[index] = null\n        }\n        activeWorlds.clear()"),
    ("        buffer.toBitBuf().use { bitBuffer ->",
     "        bench.Batch.scratch.npcBits.pass(buffer, lowResolutionToHighResolutionEncoders[oldSchoolClientType]) { bitBuffer ->"),
    ("            encoder.encode(\n                buffer,", "            buffer.add(\n                encoder,"),
    # Previous, selected and retained sets are queried in three distinct phases.
    ("        search(details, renderDistance, zoneSearchRadius)", """        bench.Batch.scratch.startSet()
        if (!bench.Batch.gpuNpcs || details.worldId != ROOT_WORLD) {
            for (k in 0..<details.highResolutionNpcIndexCount) {
                bench.Batch.scratch.mark(details.highResolutionNpcIndices[k].toInt())
            }
        }
        search(details, renderDistance, zoneSearchRadius)
        bench.Batch.scratch.startSet()
        for (k in 0..<normalPriorityTopKArray.size) bench.Batch.scratch.mark(normalPriorityTopKArray.indices[k])
        for (k in 0..<lowPriorityTopKArray.size) bench.Batch.scratch.mark(lowPriorityTopKArray.indices[k])
        val prior = details.highResolutionNpcIndexCount
        val cacheable = prior > 0 && details.worldId == ROOT_WORLD && filter == null &&
            details.normalPrioritySoftCap == 0 && details.lowPriorityCount == prior &&
            prior == normalPriorityTopKArray.size + lowPriorityTopKArray.size &&
            zoneSearchRadius >= 0 && details.extendedInfoCount == 0
        val shard = bench.Batch.scratch
        if (cacheable && shard.retained.copyIfSame(details, buffer, checkNotNull(worldEntityInfo),
                localPlayerLastCoord, localPlayerCurrentCoord,
                max((zoneSearchRadius shl 3) + 7, renderDistance), shard)) {
            details.largeUpdate = zoneSearchRadius > 3
            return
        }"""),
    ("                bitBuffer.pBits(16, 0xFFFF)\n            }\n        }", """                bitBuffer.pBits(16, 0xFFFF)
            }
        }
        // Any removal reduces pendingObserverIndex, even when additions
        // restore the previous count. Neither case can seed this cache.
        if (cacheable && details.pendingObserverIndex == prior && details.highResolutionNpcIndexCount == prior) {
            shard.retained.remember(details, buffer, checkNotNull(worldEntityInfo), repository)
        }"""),
    ("            rebuildPriorities(details)", """            bench.Batch.scratch.startSet()
            rebuildPriorities(details)"""),
    ("""        details.clearPriorities()
        for (i in 0..<details.highResolutionNpcIndexCount) {
            val index = details.highResolutionNpcIndices[i].toInt()""",
     """        details.clearPriorities()
        for (i in 0..<details.highResolutionNpcIndexCount) {
            val index = details.highResolutionNpcIndices[i].toInt()
            bench.Batch.scratch.mark(index)"""),
    ("            if (isHighResolution(details, index)) {", "            if (bench.Batch.scratch.contains(index)) {"),
    ("            details.highResolutionNpcIndices[i] = index.toUShort()", """            details.highResolutionNpcIndices[i] = index.toUShort()
            bench.Batch.scratch.mark(index)"""),
    # The longest revision 243 NPC movement is 11 bits. Limit each write to 31.
    ("        for (i in 0..<processedCount) {", """        var chunk = 0
        var used = 0
        for (i in 0..<processedCount) {
            if (used > 20) {
                buffer.pBits(used, chunk)
                chunk = 0
                used = 0
            }"""),
    ("""                buffer.pBits(1, 1)
                buffer.pBits(2, 3)""", """                chunk = (chunk shl 3) or 7
                used += 3"""),
    ("            buffer.pBits(movementBuffer)", """            val width = movementBuffer.readableBits()
            val bits = movementBuffer.gBitsLong(movementBuffer.readerIndex(), width).toInt()
            chunk = (chunk shl width) or bits
            used += width"""),
    ("        return processedCount != details.highResolutionNpcIndexCount", """        if (used != 0) buffer.pBits(used, chunk)
        return processedCount != details.highResolutionNpcIndexCount"""),
    ("        zoneSearchRadius: Int,\n    ) {\n        if (zoneSearchRadius < 0) {",
     "        zoneSearchRadius: Int,\n        prepareGpu: Boolean = false,\n    ) {\n        if (zoneSearchRadius < 0) {"),
    ("        searchZones(details, center.level, startX, startZ, endX, endZ, center, true, renderDistance)", """
        if (prepareGpu) {
            gpuCursor = bench.GpuBatch.npcView(localPlayerIndex, center, worldEntityInfo.rootBuildArea,
                renderDistance, details.highResolutionNpcIndices, details.highResolutionNpcIndexCount)
            for (x in startX..<endX) for (z in startZ..<endZ) {
                val ids = zoneIndexStorage.get(center.level, x, z) ?: continue
                bench.GpuBatch.zones[localPlayerIndex].add(ids)
                if (ids.size <= bench.Batch.SLOTS) bench.GpuBatch.enqueue(localPlayerIndex, bench.Zones.snapshot(ids, repository))
            }
            return
        }
        searchZones(details, center.level, startX, startZ, endX, endZ, center, true, renderDistance)"""),
    # Both paths visit exactly the same ordered list, including oversized
    # zones which continue through the original per-avatar loop.
    ("""        for (x in startX..<endX) {
            for (z in startZ..<endZ) {
                val npcs = this.zoneIndexStorage.get(level, x, z) ?: continue""",
     """        if (checkDistance && bench.Batch.gpuNpcs) {
            val plan = bench.GpuBatch.zones[localPlayerIndex]
            for (i in plan.indices) offerZone(details, center, true, renderDistance, plan[i])
            return
        }
        for (x in startX..<endX) {
            for (z in startZ..<endZ) {
                val npcs = this.zoneIndexStorage.get(level, x, z) ?: continue
                offerZone(details, center, checkDistance, renderDistance, npcs)
            }
        }
    }

    private fun offerZone(details: NpcInfoWorldDetails, center: CoordGrid, checkDistance: Boolean,
                          renderDistance: Int, npcs: ShortArray) {
        val worldEntityInfo = checkNotNull(this.worldEntityInfo)
        val filter = this.filter"""),
    ("""                }
            }
        }
    }

    private fun rebuildPriorities""", """                }
    }

    private fun rebuildPriorities"""),
    ("                for (k in 0..<npcs.size) {", """                val batch = checkDistance && npcs.size <= bench.Batch.SLOTS
                if (batch) {
                    val cap = if (filter == null && !RSProtFlags.npcInfoPreferClosestNpcs &&
                        normalPriorityTopKArray.size == 0) details.lowPriorityCap + details.normalPrioritySoftCap else 0
                    val zone = bench.Batch.zone(center, worldEntityInfo.rootBuildArea, renderDistance,
                        npcs, repository, cap, AVATAR_NORMAL_PRIORITY_FLAG, localPlayerIndex, gpuCursor)
                    if (bench.Batch.gpuNpcs) gpuCursor += (zone.count + 31) ushr 5
                    val preselected = bench.Batch.scratch.result[8]
                    if (preselected > 0) {
                        val slots = bench.Batch.scratch.result
                        for (k in 0..<preselected) {
                            val entry = slots[bench.Batch.HEADER + k]
                            normalPriorityTopKArray.offer(entry ushr 2, ((entry and 3) - 1).toLong())
                        }
                        return
                    }
                    // No per-observer exceptions. Keep RSProt's top-K order and
                    // replacement rules without rereading every avatar object.
                    if (filter == null && !zone.specific && !RSProtFlags.npcInfoPreferClosestNpcs) {
                        val result = bench.Batch.scratch.result
                        for (k in 0..<zone.count) {
                            val hit = result[bench.Batch.HEADER + k]
                            if (hit == 0) continue
                            val top = if (zone.priority[k] and AVATAR_NORMAL_PRIORITY_FLAG != 0)
                                normalPriorityTopKArray else lowPriorityTopKArray
                            top.offer(npcs[k].toInt() and NPC_INFO_CAPACITY, (hit - 1).toLong())
                        }
                        return
                    }
                }
                for (k in 0..<npcs.size) {
                    if (batch && npcs[k].toInt() != -1 && bench.Batch.scratch.result[bench.Batch.HEADER + k] == 0) continue"""),
    ("                    if (checkDistance &&", "                    if (!batch && checkDistance &&"),
    ("} else if (isHighResolution(details, index)) {",
     "} else if (if (batch) bench.Batch.scratch.result[bench.Batch.HEADER + k] == 2 else isHighResolution(details, index)) {"),
])

if args.resident:
    patch("NpcAvatar", [])
    patch("PlayerAvatar", [])
