"""Executed in a fresh isolated interpreter for each copy. Never start the worker."""

import hashlib
import json
from pathlib import Path
import sys


def offline(event, args):
    if event.startswith("socket.") or event in {"subprocess.Popen", "os.system"}:
        raise RuntimeError("External operations disabled in build checks")


def main():
    sys.addaudithook(offline)
    root = Path(sys.argv[1])
    sys.path.insert(0, str(root / "src"))
    from workrunner.bundle_verify import verify_bundle
    from workrunner.config import load_config, save_config
    from workrunner.duty_cycle import JobSequence
    from workrunner.noise_bounds import noise_draw
    from workrunner.paths import default_config_path
    from workrunner.training_records import encode_varint

    verify_bundle(root / "src/work_helpers")
    if default_config_path() != root / "config.json":
        raise ValueError("Unexpected default config location")
    path = Path(sys.argv[2])
    config = load_config(path)
    encrypted = path.with_name("encrypted.json")
    if not encrypted.exists():
        save_config(encrypted, json.loads(path.read_text()), key="fixture")
    if load_config(encrypted, key="fixture") != config:
        raise ValueError("Config round trip failed")
    schedule = JobSequence(config["training"]["job_sequence"], started=0)
    results = [
        config,
        [schedule.position(t) for t in (0, 59.5, 60, 180, 360)],
        [encode_varint(n).hex() for n in (0, 252, 253, 65536, 2**32)],
        noise_draw(hashlib.blake2s, 7, bytes(range(32)), b"fixture", 2).hex(),
    ]
    print(hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    main()
