package com.borderregion.litai;

import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;

import java.util.List;
import java.util.UUID;

final class PlacementJob {
    private final ServerWorld world;
    private final UUID playerId;
    private final List<PlacementBlock> blocks;
    private final int blocksPerTick;
    private int cursor;

    PlacementJob(ServerWorld world, ServerPlayerEntity player, List<PlacementBlock> blocks, int blocksPerTick) {
        this.world = world;
        this.playerId = player.getUuid();
        this.blocks = blocks;
        this.blocksPerTick = Math.max(1, blocksPerTick);
    }

    boolean tick() {
        int end = Math.min(blocks.size(), cursor + blocksPerTick);
        for (; cursor < end; cursor++) {
            PlacementBlock block = blocks.get(cursor);
            world.setBlockState(block.pos(), block.state(), 2);
        }
        if (cursor >= blocks.size()) {
            ServerPlayerEntity player = world.getServer().getPlayerManager().getPlayer(playerId);
            if (player != null) {
                player.sendMessage(Text.literal("LitAI placed " + blocks.size() + " blocks."), false);
            }
            return true;
        }
        return false;
    }
}
