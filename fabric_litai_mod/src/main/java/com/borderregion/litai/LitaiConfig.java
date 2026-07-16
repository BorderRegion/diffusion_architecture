package com.borderregion.litai;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import net.fabricmc.loader.api.FabricLoader;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.file.Files;
import java.nio.file.Path;

final class LitaiConfig {
    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    String serviceUrl = "http://127.0.0.1:8765/generate";
    int requestTimeoutSeconds = 600;
    int blocksPerTick = 20;
    int maxBlocks = 30000;
    String defaultSize = "small";

    static LitaiConfig load() {
        Path path = FabricLoader.getInstance().getConfigDir().resolve("litai-generator.json");
        if (!Files.exists(path)) {
            LitaiConfig config = new LitaiConfig();
            config.save(path);
            return config;
        }
        try (Reader reader = Files.newBufferedReader(path)) {
            LitaiConfig config = GSON.fromJson(reader, LitaiConfig.class);
            return config == null ? new LitaiConfig() : config.normalized();
        } catch (Exception exception) {
            LitaiGeneratorMod.LOGGER.warn("Failed to load {}, using defaults", path, exception);
            return new LitaiConfig();
        }
    }

    private LitaiConfig normalized() {
        if (serviceUrl == null || serviceUrl.isBlank()) {
            serviceUrl = "http://127.0.0.1:8765/generate";
        }
        if (requestTimeoutSeconds < 5) {
            requestTimeoutSeconds = 5;
        }
        if (blocksPerTick < 1) {
            blocksPerTick = 1;
        }
        if (maxBlocks < 1) {
            maxBlocks = 1;
        }
        if (defaultSize == null || defaultSize.isBlank()) {
            defaultSize = "small";
        }
        return this;
    }

    private void save(Path path) {
        try {
            Files.createDirectories(path.getParent());
            try (Writer writer = Files.newBufferedWriter(path)) {
                GSON.toJson(this, writer);
            }
        } catch (IOException exception) {
            LitaiGeneratorMod.LOGGER.warn("Failed to write default {}", path, exception);
        }
    }
}
