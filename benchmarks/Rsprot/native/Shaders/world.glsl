// Fixed capacities for the desktop benchmark. Each zone contains an ordered
// vector of IDs followed by this tick's arrivals. Reject hash collisions.
const uint playerMasks=2048*24;
const uint npcBase=2048*12, npcMasks=npcBase+10000*12;
const uint zoneBase=npcMasks+10000*4, zoneSlots=4096, zoneStride=516;
uint key(int x,int z,int level) {
    return 1u+((uint(level)<<22)|(uint(x)<<11)|uint(z));
}
uint cell(uint k) {
    uint v=k-1;
    return zoneBase+(((v>>11)*257+(v&2047))&(zoneSlots-1))*zoneStride;
}
