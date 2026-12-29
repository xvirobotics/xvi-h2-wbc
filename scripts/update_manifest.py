#!/usr/bin/env python3
"""Regenerate or verify configs/manifest.json for the XVI H2 WBC deployment release."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[1]
SKIP_PREFIXES = (
    ".git/",
    "build/",
    "runs/",
    "logs/",
    "third_party/",
    ".deps/",
    "cpp/target/",
    "cpp/thirdparty/unitree_sdk2/",
    "runtime/sidecar/receipts/",
)
SKIP_EXACT = {
    ".git",
    "configs/manifest.json",
    "FINAL_PREFLIGHT.json",
    "host.env",
    "runtime/sidecar/session.lock",
    "runtime/sidecar/xrt_service.log",
}
SUBMODULES = ("cpp/thirdparty/unitree_sdk2",)
DOWNLOADED_ASSETS = {
    "models/h2_wbc/decoder.onnx": (
        "e1625e97b1ffd187caa6d5aa2012561d92b702a99b62f32300bd8c4ecb75aad3"
    ),
    "models/h2_wbc/encoder_motion.onnx": (
        "fd89889a6df03ed5dd1d2202cbe8992e0cfd51c34844b994fbfe46be4a11205d"
    ),
    "models/h2_wbc/encoder_pose.onnx": (
        "04cad4aa97f3590fa8ba65d44a63e023cfe47cefcc8d353c0c9e68840fa723e5"
    ),
    "models/planner/h2_locomotion_planner.onnx": (
        "a72e2c795990e3cbc8dcc9e2302a77de6d95f05df4175cc1eadbe7fd3264120f"
    ),
    "runtime/sidecar/xr/lib/libPXREARobotSDK.so": (
        "e50fd4d5194e545414442da59f699266433c74ee56f00f2d4f91b1871718c1d4"
    ),
}
SKIP_EXACT.update(DOWNLOADED_ASSETS.keys())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def submodule_commit(rel: str) -> str:
    sub = R / rel
    if not (sub / "CMakeLists.txt").is_file():
        raise SystemExit(
            f"missing git submodule {rel}; run: git submodule update --init --recursive"
        )
    return subprocess.check_output(["git", "-C", str(sub), "rev-parse", "HEAD"], text=True).strip()


def compute_manifest() -> dict:
    inputs = json.loads((R / "tests/fixtures/inputs.json").read_text(encoding="utf-8"))
    files = {}
    for p in sorted(R.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(R).as_posix()
        if rel in SKIP_EXACT or any(rel.startswith(pref) for pref in SKIP_PREFIXES):
            continue
        if (
            "__pycache__" in p.parts
            or ".pytest_cache" in p.parts
            or ".ruff_cache" in p.parts
            or rel.endswith(".pyc")
            or rel.endswith(".trt")
            or rel.endswith(".lock")
        ):
            continue
        files[rel] = sha256_file(p)

    submodules = {rel: submodule_commit(rel) for rel in SUBMODULES}
    onnx_map = {item["path"]: item["sha256"] for item in inputs["models"].values()}
    return {
        "schema": "xvi-h2-wbc-manifest/v1",
        "policy": {
            "name": "xvi-h2-wbc",
            "release": "h2-wbc-v1",
            "arch": inputs["policy_arch"],
            "checkpoint": inputs["checkpoint"],
            "checkpoint_sha256": inputs["checkpoint_sha256"],
            "onnx": onnx_map,
        },
        "files": files,
        "submodules": submodules,
        "downloaded": dict(DOWNLOADED_ASSETS),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate or check configs/manifest.json against the working tree."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify configs/manifest.json matches the working tree without writing.",
    )
    args = parser.parse_args(argv)

    manifest_path = R / "configs/manifest.json"
    computed = compute_manifest()
    rendered = json.dumps(computed, indent=2) + "\n"

    if args.check:
        if not manifest_path.is_file():
            print("FAIL: configs/manifest.json does not exist", file=sys.stderr)
            raise SystemExit(1)
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        if current == computed:
            print(
                f"OK: configs/manifest.json matches working tree "
                f"({len(computed['files'])} files, {len(computed['submodules'])} submodule(s))"
            )
            return
        cur_files = current.get("files", {})
        new_files = computed["files"]
        added = sorted(set(new_files) - set(cur_files))
        removed = sorted(set(cur_files) - set(new_files))
        changed = sorted(k for k in set(new_files) & set(cur_files) if new_files[k] != cur_files[k])
        print("FAIL: configs/manifest.json is out of date:", file=sys.stderr)
        if added:
            print(f"  added ({len(added)}): {', '.join(added[:10])}", file=sys.stderr)
        if removed:
            print(f"  removed ({len(removed)}): {', '.join(removed[:10])}", file=sys.stderr)
        if changed:
            print(f"  changed ({len(changed)}): {', '.join(changed[:10])}", file=sys.stderr)
        if current.get("submodules") != computed["submodules"]:
            print("  submodules differ", file=sys.stderr)
        print("Run: python3 scripts/update_manifest.py", file=sys.stderr)
        raise SystemExit(1)

    manifest_path.write_text(rendered, encoding="utf-8")
    print(
        f"configs/manifest.json updated: {len(computed['files'])} files, "
        f"{len(computed['submodules'])} submodule(s), "
        f"checkpoint_sha256={computed['policy']['checkpoint_sha256']}"
    )


if __name__ == "__main__":
    main()
