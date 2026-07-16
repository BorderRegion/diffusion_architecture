package com.borderregion.litai;

import com.mojang.brigadier.arguments.StringArgumentType;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.block.BlockState;
import net.minecraft.registry.Registries;
import net.minecraft.server.command.ServerCommandSource;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.text.Text;
import net.minecraft.util.Identifier;
import net.minecraft.util.math.BlockPos;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Queue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import static net.minecraft.server.command.CommandManager.argument;
import static net.minecraft.server.command.CommandManager.literal;

public final class LitaiGeneratorMod implements ModInitializer {
    static final Logger LOGGER = LoggerFactory.getLogger("litai-generator");

    private LitaiConfig config;
    private LitaiServiceClient serviceClient;
    private final ExecutorService executor = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "litai-generator-worker");
        thread.setDaemon(true);
        return thread;
    });
    private final Queue<PendingStructure> pendingStructures = new ConcurrentLinkedQueue<>();
    private final Queue<PlacementJob> pendingJobs = new ConcurrentLinkedQueue<>();
    private final List<PlacementJob> activeJobs = new ArrayList<>();

    @Override
    public void onInitialize() {
        config = LitaiConfig.load();
        serviceClient = new LitaiServiceClient(config);
        CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) -> dispatcher.register(
                literal("litai")
                        .requires(source -> source.hasPermissionLevel(2))
                        .executes(context -> requestGeneration(context.getSource(), config.defaultSize))
                        .then(argument("size", StringArgumentType.word())
                                .suggests((context, builder) -> {
                                    builder.suggest("small");
                                    builder.suggest("large");
                                    return builder.buildFuture();
                                })
                                .executes(context -> requestGeneration(
                                        context.getSource(),
                                        StringArgumentType.getString(context, "size")
                                )))
        ));
        ServerTickEvents.END_SERVER_TICK.register(server -> tickPlacements());
    }

    private int requestGeneration(ServerCommandSource source, String requestedSize) {
        ServerPlayerEntity player;
        try {
            player = source.getPlayerOrThrow();
        } catch (Exception exception) {
            source.sendError(Text.literal("LitAI must be run by a player."));
            return 0;
        }
        String size = normalizeSize(requestedSize);
        ServerWorld world = source.getWorld();
        BlockPos origin = player.getBlockPos().add(2, 0, 2);
        long seed = world.getRandom().nextLong();
        String playerName = player.getGameProfile().getName();
        player.sendMessage(Text.literal("LitAI generation started: " + size), false);

        CompletableFuture
                .supplyAsync(() -> generateForPlayer(size, seed, playerName), executor)
                .thenAccept(structure -> pendingStructures.add(new PendingStructure(world, player.getUuid(), origin, structure)))
                .exceptionally(throwable -> {
                    player.sendMessage(Text.literal("LitAI generation failed: " + throwable.getMessage()), false);
                    LOGGER.warn("LitAI generation failed", throwable);
                    return null;
                });
        return 1;
    }

    private GeneratedStructure generateForPlayer(String size, long seed, String playerName) {
        try {
            return serviceClient.generate(size, seed, playerName);
        } catch (Exception exception) {
            throw new RuntimeException(exception);
        }
    }

    private PlacementJob toPlacementJob(
            GeneratedStructure structure,
            ServerWorld world,
            ServerPlayerEntity player,
            BlockPos origin
    ) {
        if (structure.blocks.size() > config.maxBlocks) {
            throw new IllegalArgumentException("service returned too many blocks: " + structure.blocks.size());
        }
        List<PlacementBlock> blocks = new ArrayList<>(structure.blocks.size());
        for (GeneratedBlock generatedBlock : structure.blocks) {
            BlockState state = parseBlockState(generatedBlock.block);
            if (state == null) {
                state = Registries.BLOCK.get(Identifier.tryParse("minecraft:stone_bricks")).getDefaultState();
            }
            BlockPos pos = origin.add(generatedBlock.x - 32, generatedBlock.y, generatedBlock.z - 32);
            if (!world.isInBuildLimit(pos)) {
                continue;
            }
            blocks.add(new PlacementBlock(pos, state));
        }
        blocks.sort(Comparator.comparingLong(block -> {
            BlockPos pos = block.pos().subtract(origin).add(32, 0, 32);
            return Hilbert3D.index(clamp64(pos.getX()), clamp64(pos.getY()), clamp64(pos.getZ()));
        }));
        if (blocks.isEmpty()) {
            throw new IllegalArgumentException("service returned no placeable blocks");
        }
        player.sendMessage(Text.literal("LitAI generated " + blocks.size() + " blocks. Placing now."), false);
        return new PlacementJob(world, player, blocks, config.blocksPerTick);
    }

    private BlockState parseBlockState(String value) {
        if (value == null || value.isBlank()) {
            return null;
        }
        String raw = value.trim();
        int propertyStart = raw.indexOf('[');
        if (propertyStart >= 0) {
            raw = raw.substring(0, propertyStart);
        }
        Identifier id = Identifier.tryParse(raw.contains(":") ? raw : "minecraft:" + raw);
        if (id != null && Registries.BLOCK.containsId(id)) {
            return Registries.BLOCK.get(id).getDefaultState();
        }
        LOGGER.debug("Invalid block id from LitAI service: {}", value);
        return null;
    }

    private void tickPlacements() {
        PendingStructure pendingStructure;
        while ((pendingStructure = pendingStructures.poll()) != null) {
            ServerPlayerEntity player = pendingStructure.world().getServer().getPlayerManager().getPlayer(pendingStructure.playerId());
            if (player == null) {
                continue;
            }
            try {
                pendingJobs.add(toPlacementJob(
                        pendingStructure.structure(),
                        pendingStructure.world(),
                        player,
                        pendingStructure.origin()
                ));
            } catch (Exception exception) {
                player.sendMessage(Text.literal("LitAI placement failed: " + exception.getMessage()), false);
                LOGGER.warn("LitAI placement failed", exception);
            }
        }
        PlacementJob pending;
        while ((pending = pendingJobs.poll()) != null) {
            activeJobs.add(pending);
        }
        activeJobs.removeIf(PlacementJob::tick);
    }

    private static String normalizeSize(String requestedSize) {
        String value = requestedSize == null ? "" : requestedSize.toLowerCase(Locale.ROOT);
        return switch (value) {
            case "large", "big", "5_10", "5-10" -> "large";
            default -> "small";
        };
    }

    private static int clamp64(int value) {
        return Math.max(0, Math.min(63, value));
    }
}
