package com.borderregion.litai;

import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.math.BlockPos;

import java.util.UUID;

record PendingStructure(ServerWorld world, UUID playerId, BlockPos origin, GeneratedStructure structure) {
}
