"""Build an overlay from the exact Maven sources, leaving the stock jar unchanged."""
import hashlib
from pathlib import Path
import shutil
import zipfile

source = Path("target/model-sources.jar")
if hashlib.sha256(source.read_bytes()).hexdigest() != "f9146e87c4c207281af2beb1f7027554a7e7f9287fc9954009dd632195333665":
    raise SystemExit("Unexpected RSProt sources")
out = Path("target/overlay")
out.mkdir(exist_ok=True)
for path in ("bridge/Batch.kt", "bridge/Bits.kt", "bridge/Zones.kt", "jvm/ViewerWorker.kt"):
    shutil.copy(path, out)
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
    if name == "NpcInfo":
        start = code.index("        val topKArray =", code.index("private fun isSelected("))
        end = code.index("    }\n", code.index("return topKArray.contains", start))
        code = code[:start] + "        return bench.Batch.scratch.contains(avatar.details.index)\n" + code[end:]
    (out / (name + ".kt")).write_text(code)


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
    patch(name, [
        ("    internal fun postUpdate() {", """    private val maskCache = bench.MaskCache()

    internal fun postUpdate() {
        maskCache.reset()"""),
        (original, f"""        val reusable = oldSchoolClientType == OldSchoolClientType.DESKTOP &&
            flag and ({allowed}).inv() == 0
        val out = buffer.buffer
        if (!reusable || !maskCache.copyTo(out, flag)) {{
            val start = out.writerIndex()
            writer.pExtendedInfo(buffer, {index}, {observer}, flag, blocks)
            if (reusable) maskCache.remember(out, start, flag)
        }}"""),
    ])


cache_masks("PlayerAvatarExtendedInfo", "SAY or SEQUENCE or APPEARANCE or MOVE_SPEED or FACE",
            "localIndex", "observer.localIndex")
cache_masks("NpcAvatarExtendedInfo", "SAY or SEQUENCE",
            "avatarIndex", "observerIndex")

patch("WorldEntityInfo", [
    ("private var rootBuildArea:", "internal var rootBuildArea:"),
])
patch("PlayerInfoProtocol", [
    ("        prepare()\n        putBitcodes()", """        prepare()
        bench.Batch.beginPlayers()
        for (i in 1 until PROTOCOL_CAPACITY) {
            bench.Batch.snapshot(i, getPlayerInfo(i), worldEntityIndices[i],
                lowResolutionPositionRepository.getBuffer(i) != null)
        }
        putBitcodes()"""),
])
patch("PlayerInfo", [
    allocation,
    # 32 visibility words, 32 priority words, 11 view/tick fields.
    ("    private val stationary = ByteArray(PROTOCOL_CAPACITY)", """    private val stationary = ByteArray(PROTOCOL_CAPACITY)
    private val visibilityState = LongArray(2 * (PROTOCOL_CAPACITY ushr 6) + 11)"""),
    ("        val bitBuf = buffer.toBitBuf()", """        val bitBuf = bench.Batch.scratch.bits
        if (bench.Batch.rootOnly) {
            bench.Batch.plan(this, worldEntityInfo.rootBuildArea, lowResolutionIndices, lowResolutionCount,
                stationary, highPriorityPlayers, visibilityState)
        }"""),
    # Login/reallocation, hidden and self checks above this point still apply.
    ("        if (other.avatar.allocateCycle == PlayerInfoProtocol.cycleCount) {\n            return false\n        }",
     """        if (other.avatar.allocateCycle == PlayerInfoProtocol.cycleCount) {
            return false
        }
        if (bench.Batch.rootOnly) return bench.Batch.visible(other.localIndex)"""),
    # Queue a movement descriptor. The writer batches long passes in NativeAOT.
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
        buffer.movement(if (extendedInfo) 3 else 2, highResBuf)"""),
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
                            val movement = checkNotNull(globalLowResolutionPositionRepository.getBuffer(index))
                            val width = movement.readableBits()
                            val bits = movement.gBitsLong(movement.readerIndex(), width).toInt()
                            output.pBits(width + 1, (1 shl width) or bits)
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
        putBitcodes()"""),
])
patch("NpcInfo", [
    allocation,
    # Previous, selected and retained sets are queried in three distinct phases.
    ("        search(details, renderDistance, zoneSearchRadius)", """        bench.Batch.scratch.startSet()
        for (k in 0..<details.highResolutionNpcIndexCount) {
            bench.Batch.scratch.mark(details.highResolutionNpcIndices[k].toInt())
        }
        search(details, renderDistance, zoneSearchRadius)
        bench.Batch.scratch.startSet()
        for (k in 0..<normalPriorityTopKArray.size) bench.Batch.scratch.mark(normalPriorityTopKArray.indices[k])
        for (k in 0..<lowPriorityTopKArray.size) bench.Batch.scratch.mark(lowPriorityTopKArray.indices[k])"""),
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
    ("                for (k in 0..<npcs.size) {", """                val batch = checkDistance && npcs.size <= bench.Batch.SLOTS
                if (batch) {
                    bench.Batch.zone(center, worldEntityInfo.rootBuildArea, renderDistance, npcs, repository)
                }
                for (k in 0..<npcs.size) {
                    if (batch && npcs[k].toInt() != -1 && bench.Batch.scratch.result[bench.Batch.HEADER + k] == 0) continue"""),
    ("                    if (checkDistance &&", "                    if (!batch && checkDistance &&"),
    ("} else if (isHighResolution(details, index)) {",
     "} else if (if (batch) bench.Batch.scratch.result[bench.Batch.HEADER + k] == 2 else isHighResolution(details, index)) {"),
])
