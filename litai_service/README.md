# LitAI CPU Service

This service exposes the LitAI 64^3 structure generator through a small HTTP API
for the Fabric mod. In deployment it loads the structure-continuous prior and
f2-to-f1 refiner on CPU with a low thread count, then falls back to saved
multiseed mixed-pool outputs if PyTorch generation fails.

The public research archive contains the service code and model configuration,
but intentionally excludes checkpoints, templates, and fallback pools. Restore
those artifacts from a deployment package before enabling this service; it is
not a runnable model release by itself.

```bash
python3 litai_service.py --host 127.0.0.1 --port 8765 --enable-torch
```

Endpoints:

- `GET /health`
- `POST /generate` with `{"size":"small"}` or `{"size":"large"}`

The model outputs binary occupancy; this service maps occupied voxels to stable
vanilla block IDs before sending them to Minecraft.
