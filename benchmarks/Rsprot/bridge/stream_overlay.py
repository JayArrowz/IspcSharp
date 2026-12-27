"""Insert the opt-in, fixed desktop workload adapter into the pinned model."""

def add_stream(name, code):
    def insert(marker, body):
        nonlocal code
        assert code.count(marker) == 1, (name, marker)
        code = code.replace(marker, body + marker)

    if name == "Batch":
        insert("    private val forced", '    val pipeline = System.getProperty("engine") == "Pipeline"\n')
        code = code.replace('"Auto" -> 1', '"Auto", "Pipeline" -> 1')
        insert("        val masks = shards.sumOf", "        if (pipeline) { Stream.close(); return }\n")
    elif name == "PlayerAvatarExtendedInfo":
        insert("    internal fun pExtendedInfo(", """
    internal fun streamVersion(): Int =
        if (blocks.appearance.isPrecomputed(OldSchoolClientType.DESKTOP)) lastAppearanceChangeCycle + 1 else 0
    internal fun streamChanged() = flags and APPEARANCE != 0
    internal fun streamFlags(stale: Boolean) = if (stale && streamVersion() > 0) flags or APPEARANCE else flags
    internal fun streamHit() = flags and HITMARKS != 0
    internal fun streamSay() = flags and SAY != 0
    internal fun streamWrite(out: JagByteBuf, viewer: Int, mask: Int, added: Boolean) {
        check(blocks.hitmarkList.elements.none { it.sourceIndex >= 65536 })
        val writer = checkNotNull(writers[OldSchoolClientType.DESKTOP.id])
        writer.pExtendedInfo(out, localIndex, viewer, if (added) mask and SAY.inv() else mask, blocks)
    }

""")
    elif name == "NpcAvatarExtendedInfo":
        insert("    internal fun pExtendedInfo(", """
    internal fun streamWrite(out: JagByteBuf, mask: Int) {
        check(blocks.hitmarkList.elements.none { it.sourceIndex >= 65536 })
        val writer = checkNotNull(writers[OldSchoolClientType.DESKTOP.id])
        writer.pExtendedInfo(out, avatarIndex, 0, mask, blocks)
    }

""")
    elif name == "PlayerInfo":
        insert("    internal fun prepareGpuView()", """
    internal fun snapshotStream() {
        check(oldSchoolClientType == OldSchoolClientType.DESKTOP && protocol.getWorldEntityIndex(localIndex) == 0)
        avatar.resize(highResolutionCount)
        bench.Stream.player(localIndex, this, checkNotNull(worldEntityInfo).rootBuildArea, highPriorityPlayers,
            if (highResMovementBuffer == null) 0 else movementWidth, movementCode,
            globalLowResolutionPositionRepository.getBuffer(localIndex))
    }

    internal fun publishStream() {
        highResolutionCount = bench.Stream.publish(localIndex, allocBuffer(), highResolutionIndices)
        bench.Batch.scratch.players++
    }

""")
        start = code.index("        lowResolutionCount = 0", code.index("internal fun postUpdate()"))
        end = code.index("        lowResolutionCount = PROTOCOL_CAPACITY", start)
        code = code[:start] + """        if (!bench.Batch.pipeline) {
            extendedInfoCount = 0
            highResolutionCount = bench.Batch.rebuild(stationary, highResolutionPlayers,
                lowResolutionIndices, highResolutionIndices)
        }
""" + code[end:]
    elif name == "PlayerInfoProtocol":
        insert("        bench.Batch.beginPlayers()", """        if (bench.Batch.pipeline) {
            prepareExtendedInfo()
            bench.Stream.begin(false)
            for (i in 1..bench.Stream.VIEWERS) checkNotNull(getPlayerInfo(i)).snapshotStream()
            bench.Stream.submit(0)
            execute { publishStream() }
            postUpdate()
            recycler.cycle()
            cycleCount++
            return
        }
""")
    elif name == "NpcInfo":
        insert("    internal fun prepareGpuView()", """
    internal fun snapshotStream() {
        check(activeWorlds.size == 1 && filter == null && !RSProtFlags.npcInfoPreferClosestNpcs)
        check(oldSchoolClientType == OldSchoolClientType.DESKTOP && zoneSearchRadius in 0..3)
        val root = checkNotNull(details[ROOT_WORLD])
        val world = checkNotNull(worldEntityInfo)
        val center = world.getCoordGridInRootWorld(localPlayerCurrentCoord)
        val reset = root.highResolutionNpcIndexCount == 0 || !world.isVisible(localPlayerLastCoord, localPlayerCurrentCoord,
            max((zoneSearchRadius shl 3) + 7, renderDistance))
        bench.Stream.npcView(localPlayerIndex, center, world.rootBuildArea, renderDistance, reset,
            root.lowPriorityCap + root.normalPrioritySoftCap)
        val x = center.x shr 3
        val z = center.z shr 3
        for (i in max(0, x-zoneSearchRadius)..minOf(2047, x+zoneSearchRadius)) {
            for (j in max(0, z-zoneSearchRadius)..minOf(2047, z+zoneSearchRadius)) {
                val ids = zoneIndexStorage.get(center.level, i, j) ?: continue
                bench.Stream.zone(localPlayerIndex, ids)
            }
        }
    }

    internal fun publishStream() {
        val root = checkNotNull(details[ROOT_WORLD])
        root.highResolutionNpcIndexCount = bench.Stream.publish(localPlayerIndex, allocBuffer(ROOT_WORLD),
            root.highResolutionNpcIndices.asShortArray())
        bench.Batch.scratch.npcs++
    }

""")
    elif name == "NpcInfoProtocol":
        insert("        prepareBitcodes()\n", """        if (bench.Batch.pipeline) {
            bench.Stream.begin(true)
            for (i in 0 until bench.Stream.NPCS) {
                val a = checkNotNull(avatarRepository.getOrNull(i))
                if (a.extendedInfo.hasExtendedInfo()) a.extendedInfo.precompute()
                bench.Stream.npc(i, a, cycleCount)
            }
            for (i in 1..bench.Stream.VIEWERS) checkNotNull(npcInfoRepository.getOrNull(i)).snapshotStream()
            bench.Stream.submit(1)
            execute { publishStream() }
            postUpdate()
            recycler.cycle()
            cycleCount++
            return
        }
""")
    return code
