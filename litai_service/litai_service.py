from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import threading
import time
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

try:
    from cpu_torch_generator import CpuTorchGenerator
except ModuleNotFoundError:
    CpuTorchGenerator = None

if np is not None:
    DenseArray = np.ndarray
else:
    DenseArray = Any


DEFAULT_SMALL = (
    Path(__file__).resolve().parents[1]
    / "remote_artifacts"
    / "v100"
    / "structure_continuous_multiseed_mixed_selected_20260529"
    / "2_5_multiseed_fast"
    / "selected"
    / "samples.npz"
)
DEFAULT_LARGE = (
    Path(__file__).resolve().parents[1]
    / "remote_artifacts"
    / "v100"
    / "structure_continuous_multiseed_mixed_selected_20260529"
    / "5_10_multiseed_fast"
    / "selected"
    / "samples.npz"
)
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "model"


PALETTE = (
    "minecraft:stone_bricks",
    "minecraft:cracked_stone_bricks",
    "minecraft:mossy_stone_bricks",
    "minecraft:smooth_stone",
    "minecraft:cobblestone",
    "minecraft:andesite",
    "minecraft:oak_planks",
    "minecraft:spruce_planks",
    "minecraft:dark_oak_planks",
    "minecraft:deepslate_bricks",
)


@dataclass(frozen=True)
class SamplePool:
    label: str
    path: Path
    dense: DenseArray

    @classmethod
    def load(cls, label: str, path: Path) -> "SamplePool":
        if np is None:
            raise RuntimeError("numpy is required when loading .npz sample pools; use --small-pool-json/--large-pool-json")
        if not path.exists():
            raise FileNotFoundError(path)
        arrays = np.load(path)
        if "dense" not in arrays:
            raise ValueError(f"{path} does not contain a 'dense' array")
        dense = arrays["dense"]
        if dense.ndim != 4 or dense.shape[1:] != (64, 64, 64):
            raise ValueError(f"{path} has unsupported dense shape {dense.shape}")
        return cls(label=label, path=path, dense=dense)

    def choose(self, seed: int) -> DenseArray:
        rng = random.Random(int(seed))
        return self.dense[rng.randrange(int(self.dense.shape[0]))]


class LitaiGeneratorService:
    def __init__(self, small_pool: SamplePool, large_pool: SamplePool):
        self.small_pool = small_pool
        self.large_pool = large_pool

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        size = str(payload.get("size") or "small").lower()
        seed = int(payload.get("seed") or time.time_ns())
        pool = self.large_pool if size in {"large", "big", "5_10", "5-10"} else self.small_pool
        dense = pool.choose(seed)
        blocks = self.materialize(dense, seed)
        return {
            "id": f"{pool.label}-{seed & 0xffffffff:x}",
            "model": "structure_continuous_multiseed_mixed_selected_20260529",
            "source": str(pool.path),
            "size": [64, 64, 64],
            "blocks": blocks,
        }

    @staticmethod
    def materialize(dense: DenseArray, seed: int) -> list[dict[str, Any]]:
        occupied = np.argwhere(dense != 0)
        rng = random.Random(int(seed) ^ 0x5EED)
        blocks: list[dict[str, Any]] = []
        for x, y, z in occupied:
            block = choose_block(int(x), int(y), int(z), rng)
            blocks.append({"x": int(x), "y": int(y), "z": int(z), "block": block})
        return blocks


class JsonSamplePool:
    def __init__(self, label: str, path: Path, samples: list[list[list[int]]]):
        self.label = label
        self.path = path
        self.samples = samples

    @classmethod
    def load(cls, label: str, path: Path) -> "JsonSamplePool":
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        samples = payload.get("samples")
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"{path} does not contain samples")
        return cls(label=label, path=path, samples=samples)

    def choose(self, seed: int) -> list[list[int]]:
        rng = random.Random(int(seed))
        return self.samples[rng.randrange(len(self.samples))]


class LitaiJsonGeneratorService:
    def __init__(
        self,
        small_pool: JsonSamplePool,
        large_pool: JsonSamplePool,
        torch_generator: Any | None = None,
        fallback_on_error: bool = True,
    ):
        self.small_pool = small_pool
        self.large_pool = large_pool
        self.torch_generator = torch_generator
        self.fallback_on_error = bool(fallback_on_error)
        self.torch_lock = threading.Lock()

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        size = str(payload.get("size") or "small").lower()
        seed = int(payload.get("seed") or time.time_ns())
        if self.torch_generator is not None:
            try:
                with self.torch_lock:
                    dense = self.torch_generator.generate_dense(size, seed)
                return {
                    "id": f"torch-{size}-{seed & 0xffffffff:x}",
                    "model": "cpu_pytorch_structure_continuous_prior",
                    "source": "cpu-pytorch",
                    "size": [64, 64, 64],
                    "blocks": materialize_dense(dense, seed),
                }
            except Exception as exception:
                print(f"CPU PyTorch generation failed: {exception}", flush=True)
                traceback.print_exc()
                if not self.fallback_on_error:
                    raise
        pool = self.large_pool if size in {"large", "big", "5_10", "5-10"} else self.small_pool
        coords = pool.choose(seed)
        rng = random.Random(int(seed) ^ 0x5EED)
        blocks = [
            {
                "x": int(x),
                "y": int(y),
                "z": int(z),
                "block": choose_block(int(x), int(y), int(z), rng),
            }
            for x, y, z in coords
        ]
        return {
            "id": f"{pool.label}-{seed & 0xffffffff:x}",
            "model": "structure_continuous_multiseed_mixed_selected_20260529",
            "source": str(pool.path),
            "size": [64, 64, 64],
            "blocks": blocks,
        }

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "torch_enabled": self.torch_generator is not None,
            "fallback_enabled": self.fallback_on_error,
        }


def materialize_dense(dense: Any, seed: int) -> list[dict[str, Any]]:
    if np is None:
        raise RuntimeError("numpy is required to materialize PyTorch dense output")
    occupied = np.argwhere(dense != 0)
    rng = random.Random(int(seed) ^ 0x5EED)
    return [
        {"x": int(x), "y": int(y), "z": int(z), "block": choose_block(int(x), int(y), int(z), rng)}
        for x, y, z in occupied
    ]


def choose_block(x: int, y: int, z: int, rng: random.Random) -> str:
    if y <= 1:
        return "minecraft:stone_bricks"
    noise = (x * 734287 + y * 912931 + z * 438289 + rng.randrange(9973)) % 100
    if noise < 7:
        return "minecraft:cracked_stone_bricks"
    if noise < 12:
        return "minecraft:mossy_stone_bricks"
    if y > 42 and noise < 45:
        return "minecraft:deepslate_bricks"
    if (x + z) % 17 == 0 and 5 < y < 42:
        return "minecraft:oak_planks"
    return PALETTE[noise % 6]


def make_handler(service: LitaiGeneratorService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "LitaiGenerator/0.1"

        def do_GET(self) -> None:
            if self.path == "/health":
                health = service.health() if hasattr(service, "health") else {"ok": True}
                self.write_json(200, health)
            else:
                self.write_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/generate":
                self.write_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                result = service.generate(payload)
                self.write_json(200, result)
            except Exception as exception:
                self.write_json(500, {"error": str(exception)})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.address_string()} - {fmt % args}", flush=True)

        def write_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU LitAI structure generation HTTP service.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--small-samples", type=Path, default=DEFAULT_SMALL)
    parser.add_argument("--large-samples", type=Path, default=DEFAULT_LARGE)
    parser.add_argument("--small-pool-json", type=Path)
    parser.add_argument("--large-pool-json", type=Path)
    parser.add_argument("--enable-torch", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--torch-threads", type=int, default=int(os.environ.get("LITAI_TORCH_THREADS", "2")))
    parser.add_argument("--sample-steps", type=int, default=int(os.environ.get("LITAI_SAMPLE_STEPS", "24")))
    parser.add_argument("--candidate-count", type=int, default=int(os.environ.get("LITAI_CANDIDATE_COUNT", "1")))
    parser.add_argument("--no-fallback", action="store_true")
    args = parser.parse_args()

    if args.small_pool_json and args.large_pool_json:
        torch_generator = None
        if args.enable_torch:
            if CpuTorchGenerator is None:
                raise RuntimeError("CpuTorchGenerator could not be imported; torch dependencies are unavailable")
            torch_generator = CpuTorchGenerator(
                prior_checkpoint=args.model_dir / "checkpoint_best_nll.pt",
                refiner_checkpoint=args.model_dir / "checkpoint_best_iou.pt",
                templates_path=args.model_dir / "templates.npz",
                threads=args.torch_threads,
                sample_steps=args.sample_steps,
                candidate_count=args.candidate_count,
            )
        service = LitaiJsonGeneratorService(
            small_pool=JsonSamplePool.load("small", args.small_pool_json),
            large_pool=JsonSamplePool.load("large", args.large_pool_json),
            torch_generator=torch_generator,
            fallback_on_error=not args.no_fallback,
        )
    else:
        service = LitaiGeneratorService(
            small_pool=SamplePool.load("small", args.small_samples),
            large_pool=SamplePool.load("large", args.large_samples),
        )
    server = ThreadingHTTPServer((args.host, int(args.port)), make_handler(service))
    print(f"LitAI service listening on http://{args.host}:{args.port}", flush=True)
    if args.small_pool_json and args.large_pool_json:
        print(f"small_json={args.small_pool_json}", flush=True)
        print(f"large_json={args.large_pool_json}", flush=True)
        print(f"torch_enabled={torch_generator is not None}", flush=True)
        if torch_generator is not None:
            print(f"model_dir={args.model_dir}", flush=True)
            print(
                f"torch_threads={args.torch_threads} sample_steps={args.sample_steps} candidate_count={args.candidate_count}",
                flush=True,
            )
    else:
        print(f"small={args.small_samples}", flush=True)
        print(f"large={args.large_samples}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
