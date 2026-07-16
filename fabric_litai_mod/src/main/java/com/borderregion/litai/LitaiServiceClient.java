package com.borderregion.litai;

import com.google.gson.Gson;
import com.google.gson.JsonObject;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

final class LitaiServiceClient {
    private static final Gson GSON = new Gson();

    private final LitaiConfig config;
    private final HttpClient client;

    LitaiServiceClient(LitaiConfig config) {
        this.config = config;
        this.client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(config.requestTimeoutSeconds))
                .build();
    }

    GeneratedStructure generate(String size, long seed, String playerName) throws IOException, InterruptedException {
        JsonObject payload = new JsonObject();
        payload.addProperty("size", size);
        payload.addProperty("seed", seed);
        payload.addProperty("player", playerName);
        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(config.serviceUrl))
                .timeout(Duration.ofSeconds(config.requestTimeoutSeconds))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(GSON.toJson(payload)))
                .build();
        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
        if (response.statusCode() < 200 || response.statusCode() >= 300) {
            throw new IOException("service returned HTTP " + response.statusCode() + ": " + response.body());
        }
        GeneratedStructure structure = GSON.fromJson(response.body(), GeneratedStructure.class);
        if (structure == null || !structure.isValid()) {
            throw new IOException("service returned an invalid structure");
        }
        return structure;
    }
}
