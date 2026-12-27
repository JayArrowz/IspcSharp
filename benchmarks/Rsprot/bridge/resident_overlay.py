"""Changes for the isolated resident-world JVM. Keep the fixture's actual actor setters."""
from pathlib import Path


def driver():
    text = Path("jvm/Bench.kt").read_text()
    init = """
    init {
        bench.Resident.open()
        for (viewer in viewers) viewer.playerInfo.seedResident()
        for (npc in npcs) bench.Resident.npc(npc, false, true)
    }

"""
    text = text.replace("    fun checkLists()", init + "    fun checkLists()")
    # The joined path prepares *both* sets of mutations before one submission.
    # Keep the exact NPC loop in a common function for serial and joined runs.
    start = text.index("        if (t >= 0) {", text.index("    fun npcs("))
    end = text.index("        protocols.npcInfoProtocol.update()", start)
    events = text[start:end]
    text = text[:start] + "        if (!bench.Resident.joint) changeNpcs(t)\n" + text[end:]
    text = text.replace("    fun npcs(", "    private fun changeNpcs(t: Int) {\n" + events + "    }\n\n    fun npcs(")
    return text.replace("        protocols.playerInfoProtocol.update()",
                        "        if (bench.Resident.joint) changeNpcs(t)\n        protocols.playerInfoProtocol.update()")


def add_resident(name, code):
    def replace(before, after):
        nonlocal code
        assert code.count(before) == 1, (name, before)
        code = code.replace(before, after)

    if name == "Batch":
        replace('"Auto" -> 1', '"Auto", "Resident", "ResidentSerial" -> 1')
        start = code.index("    fun drain()")
        end = code.index("    fun pack(", start)
        code = code[:start] + "    fun drain() = Resident.close()\n\n" + code[end:]
    elif name == "PlayerAvatar":
        replace("        this.currentCoord = coordGrid",
                "        if (currentCoord != coordGrid) bench.Resident.player(localPlayerIndex, coordGrid)\n"
                "        this.currentCoord = coordGrid")
        replace("    public var hidden: Boolean = false\n        set(value) {",
                "    public var hidden: Boolean = false\n        set(value) {\n"
                "            if (value != field) bench.Resident.hide(localPlayerIndex, value)")
    elif name == "NpcAvatar":
        # All moves in this fixture are one step or jump teleports. The device
        # maintains the ordered spatial index after the initial allocation.
        assert code.count("zoneIndexStorage.move(details.index, details.currentCoord, nextCoord)") == 2
        code = code.replace("        zoneIndexStorage.move(details.index, details.currentCoord, nextCoord)\n", "")
        replace("        when (++details.stepCount) {",
                "        bench.Resident.npc(this, false)\n        when (++details.stepCount) {")
        replace("        details.movementType = details.movementType or (if (jump)",
                "        check(jump)\n        bench.Resident.npc(this, true)\n"
                "        details.movementType = details.movementType or (if (jump)")
    elif name in ("PlayerAvatarExtendedInfo", "NpcAvatarExtendedInfo"):
        player = name.startswith("Player")
        key = "0, localIndex" if player else "1, avatarIndex"
        self_type = "selfType" if player else "otherType"
        for flag, event in [
            ("SAY", f"say({key}, text)"),
            ("SEQUENCE", f"sequence({key}, id, delay)"),
            ("HITMARKS", f"hit({key}, sourceIndex, {self_type}, otherType, value, delay, limit)"),
        ]:
            marker = f"        flags = flags or {flag}\n"
            replace(marker, marker + f"        bench.Resident.{event}\n")
        if player:
            replace("        blocks.appearance.colours[slot] = valueAsByte",
                    "        bench.Resident.colour(localIndex, slot, value)\n"
                    "        blocks.appearance.colours[slot] = valueAsByte")
    elif name == "PlayerInfo":
        replace("    internal fun prepareGpuView()", """
    internal fun seedResident() {
        check(oldSchoolClientType == OldSchoolClientType.DESKTOP)
        var priorityId = 0
        for (i in highPriorityPlayers.indices) {
            val bits = highPriorityPlayers[i]
            if (bits == 0L) continue
            check(priorityId == 0 && bits.countOneBits() == 1)
            priorityId = i * 64 + bits.countTrailingZeroBits()
        }
        bench.Resident.seedPlayer(localIndex, avatar.currentCoord,
            avatar.priority == AvatarPriority.NORMAL, priorityId, avatar.resizeRange)
    }

    internal fun resizeResident() {
        val old = avatar.resizeRange
        avatar.resize(highResolutionCount)
        if (old != avatar.resizeRange) bench.Resident.range(localIndex, avatar.resizeRange)
    }

    internal fun publishResident() {
        this.buffer = bench.Resident.packet(0, localIndex)
        highResolutionCount = bench.Resident.members(0, localIndex, highResolutionIndices)
        bench.Batch.scratch.players++
    }

    internal fun prepareGpuView()""")
        start = code.index("        lowResolutionCount = 0", code.index("internal fun postUpdate()"))
        end = code.index("        lowResolutionCount = PROTOCOL_CAPACITY", start)
        code = code[:start] + code[end:]
        # GPU masks do not populate the CPU mask cache. Preserve the normal
        # end-of-tick cleanup once instead of resetting the same blocks twice.
        replace("        this.avatar.postUpdate()\n        avatar.extendedInfo.postUpdate()",
                "        this.avatar.postUpdate()")
    elif name == "NpcInfo":
        replace("    internal fun prepareGpuView()", """
    internal fun publishResident() {
        val root = checkNotNull(details[ROOT_WORLD])
        check(activeWorlds.size == 1 && filter == null && !RSProtFlags.npcInfoPreferClosestNpcs &&
              renderDistance == 15 && zoneSearchRadius == 3 && root.lowPriorityCap + root.normalPrioritySoftCap == 149)
        root.buffer = bench.Resident.packet(1, localPlayerIndex)
        root.lastCycleHighResolutionNpcIndexCount = root.highResolutionNpcIndexCount
        root.highResolutionNpcIndexCount = bench.Resident.members(1, localPlayerIndex,
            root.highResolutionNpcIndices.asShortArray())
        bench.Batch.scratch.npcs++
    }

    internal fun prepareGpuView()""")
    elif name in ("PlayerInfoProtocol", "NpcInfoProtocol"):
        player = name.startswith("Player")
        phase = 0 if player else 1
        start = code.index("        prepare()" if player else "        prepareBitcodes()", code.index("public fun update()"))
        end = code.index("        cycleCount++", start)
        resize = "        for (i in 1..bench.Resident.VIEWERS) checkNotNull(getPlayerInfo(i)).resizeResident()\n" if player else ""
        code = code[:start] + resize + f"""        bench.Resident.submit({phase})
        postUpdate()
        bench.Resident.next({phase})
""" + code[end:]
        # Both operations are viewer-local once the GPU fence has signalled.
        # Do them in one worker traversal. Global cleanup remains after the join.
        finish = "postUpdate()" if player else "afterUpdate()"
        replace(f"        execute {{\n            {finish}\n        }}",
                f"        execute {{\n            publishResident()\n            {finish}\n        }}")
    return code
