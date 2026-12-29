"""Regression tests for ./h2wbc CLI contracts (#38, #40, #41) and Wuji warning handling (#39)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from xvi_teleop.core.config import HandSideConfig, XrBusConfig
from xvi_teleop.hands.service import Wuji2HandAdapter
from xvi_teleop.tests._fake_wuji import (
    FakeControlMode,
    FakeJointCommand,
    FakeManager,
    FakeWujiHand2,
)

ROOT = Path(__file__).resolve().parents[3]


def test_h2wbc_xr_endpoint_matches_all_configs():
    """#38: h2wbc XR bus endpoint defaults must match every configs/xvi-teleop JSON and XrBusConfig."""
    h2wbc_text = (ROOT / "h2wbc").read_text(encoding="utf-8")
    endpoints = re.findall(r"ipc:///tmp/xvi-teleop-xr\.[a-zA-Z0-9_]+", h2wbc_text)
    assert len(endpoints) == 3, f"expected 3 XR endpoints in h2wbc, got {endpoints}"
    expected = XrBusConfig().endpoint
    assert expected == "ipc:///tmp/xvi-teleop-xr.ipc"
    assert all(ep == expected for ep in endpoints), endpoints

    cfg_files = sorted((ROOT / "configs/xvi-teleop").glob("teleop.h2-*.json"))
    assert len(cfg_files) >= 5
    for cfg in cfg_files:
        data = json.loads(cfg.read_text(encoding="utf-8"))
        assert data["xr_bus"]["endpoint"] == expected, f"{cfg.name} endpoint mismatch"


def _make_stub_repo(tmp_path: Path) -> Path:
    """Create a minimal sandbox copying real ./h2wbc with stub one_command.py entrypoints."""
    shutil.copy2(ROOT / "h2wbc", tmp_path / "h2wbc")
    (tmp_path / "h2wbc").chmod(0o755)
    stub = (
        "import json, os, sys\n"
        "print(json.dumps({\n"
        "  'script': os.path.relpath(__file__, os.getcwd()),\n"
        "  'argv': sys.argv[1:],\n"
        "  'xr_endpoint': os.environ.get('XVI_TELEOP_XR_BUS_ENDPOINT', ''),\n"
        "  'head_mode': os.environ.get('H2WBC_HEAD_CONTROL_MODE', ''),\n"
        "}))\n"
    )
    for rel in (
        "runtime/sidecar/one_command.py",
        "runtime/integration/one_command.py",
        "runtime/cli/launch.py",
        "runtime/cli/replay_planner.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(stub, encoding="utf-8")
    return tmp_path / "h2wbc"


def _run_stub(h2wbc: Path, *args: str) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
    }
    return subprocess.run(
        [str(h2wbc), *args],
        cwd=h2wbc.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_h2wbc_teleop_modes_and_arg_forwarding(tmp_path: Path):
    """#38/#40/#41: verify teleop modes, shadow mapping, extra arg forwarding, and error exits."""
    h2wbc = _make_stub_repo(tmp_path)

    r = _run_stub(h2wbc, "teleop", "body", "check")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["script"] == "runtime/sidecar/one_command.py"
    assert d["argv"] == ["--check"]

    r = _run_stub(h2wbc, "teleop", "body", "live")
    assert r.returncode == 0
    assert json.loads(r.stdout)["argv"] == []

    r = _run_stub(h2wbc, "teleop", "hands", "live")
    assert r.returncode == 0
    d = json.loads(r.stdout)
    assert d["xr_endpoint"] == "ipc:///tmp/xvi-teleop-xr.ipc"
    assert d["head_mode"] == ""

    r = _run_stub(h2wbc, "teleop", "holo", "check")
    assert r.returncode == 0
    d = json.loads(r.stdout)
    assert d["argv"] == ["--check"]
    assert d["xr_endpoint"] == "ipc:///tmp/xvi-teleop-xr.ipc"
    assert d["head_mode"] == "external_ipc"

    # #40: wuji live --hands left --hand-speed 4.0 --hand-torque 0.7 must forward all args
    r = _run_stub(
        h2wbc,
        "teleop",
        "wuji",
        "live",
        "--hands",
        "left",
        "--hand-speed",
        "4.0",
        "--hand-torque",
        "0.7",
    )
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["script"] == "runtime/integration/one_command.py"
    assert d["argv"] == ["--live", "--hands", "left", "--hand-speed", "4.0", "--hand-torque", "0.7"]

    # #41: wuji shadow and wuji-holo shadow must map to --input-check and forward extra args
    r = _run_stub(h2wbc, "teleop", "wuji", "shadow")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["argv"] == ["--input-check"]

    r = _run_stub(h2wbc, "teleop", "wuji-holo", "shadow", "--hands", "right")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["argv"] == ["--input-check", "--hands", "right"]
    assert d["xr_endpoint"] == "ipc:///tmp/xvi-teleop-xr.ipc"
    assert d["head_mode"] == "external_ipc"

    # #41: body / hands / holo must reject shadow with clear error
    for mode in ("body", "hands", "holo"):
        r = _run_stub(h2wbc, "teleop", mode, "shadow")
        assert r.returncode != 0
        assert "shadow" in r.stderr.lower()

    # #40: unknown action must fail loudly
    r = _run_stub(h2wbc, "teleop", "wuji", "bogus_action")
    assert r.returncode != 0


def test_wuji_warning_continues_and_error_stops(tmp_path: Path, monkeypatch):
    """#39: WujiHand2.describe_error Warning must not fault-stop; Error must raise."""
    monkeypatch.setenv("XVI_WUJI_SESSION_LOCK", str(tmp_path / "wuji.lock"))

    class _FakeHandWithCatalog(FakeWujiHand2):
        @staticmethod
        def describe_error(code: int) -> dict[str, str]:
            if code == 0x0007:
                return {"name": "StallWarn", "severity": "Warning"}
            return {"name": "Enc1BitRate", "severity": "Error"}

    hand = _FakeHandWithCatalog("WH2L-WARN-TEST", "left")
    mgr = FakeManager({"WH2L-WARN-TEST": hand})

    sdk = type(
        "FakeWujiSdkCatalog",
        (),
        {
            "WujiHand2": _FakeHandWithCatalog,
            "ControlMode": FakeControlMode,
            "JointCommand": FakeJointCommand,
        },
    )()

    cfg = HandSideConfig(enabled=True, serial="WH2L-WARN-TEST")
    adapter = Wuji2HandAdapter("left", cfg, max_speed_rad_s=0.5, sdk=sdk, manager=mgr)
    assert adapter.connect(), adapter.last_error
    try:
        # Inject Warning error code -> must NOT raise and hand must remain enabled
        hand.fault_code = 0x0007
        adapter._backend.check_joint_errors(hand._diag(1).joints)
        assert hand.enabled

        # Inject fatal Error code -> MUST raise RuntimeError
        hand.fault_code = 0x0003
        try:
            adapter._backend.check_joint_errors(hand._diag(2).joints)
        except RuntimeError as exc:
            assert "Enc1BitRate" in str(exc)
        else:
            raise AssertionError("Fatal Error severity must raise RuntimeError")
    finally:
        hand.fault_code = 0
        adapter.close()


def test_docs_and_skills_h2wbc_commands_parseable():
    """Every ./h2wbc command referenced in README, AGENTS, docs, and skills must match CLI grammar."""
    valid_top = {
        "replay",
        "teleop",
        "holo",
        "download",
        "prepare",
        "check",
        "eval",
        "probe-hands",
        "read-eeprom",
        "lint",
        "--help",
        "-h",
    }
    valid_teleop_modes = {"body", "hands", "holo", "wuji", "wuji-holo"}
    valid_actions = {"check", "shadow", "live", "--check", "--shadow", "--live"}
    pattern = re.compile(r"\./h2wbc(?:[ \t]+[^\s`\"'|;&)#<>]+){1,5}")

    files = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        *sorted((ROOT / "docs").glob("*.md")),
        *sorted((ROOT / "skills").glob("*/SKILL.md")),
    ]
    found = 0
    for f in files:
        txt = f.read_text(encoding="utf-8")
        for m in pattern.finditer(txt):
            tokens = m.group(0).split()
            found += 1
            cmd = tokens[1]
            if cmd.startswith("[") or cmd.startswith("<") or cmd in ("...", "…"):
                continue
            assert cmd in valid_top, f"invalid ./h2wbc command {m.group(0)!r} in {f}"
            if cmd == "teleop" and len(tokens) >= 3:
                mode = tokens[2]
                if mode.startswith("<") or mode.startswith("[") or mode in ("...", "…", "*"):
                    continue
                assert mode in valid_teleop_modes, f"invalid teleop mode {mode!r} in {f}"
                if len(tokens) >= 4:
                    act = tokens[3]
                    if (
                        act.startswith("[")
                        or act.startswith("<")
                        or act.startswith("-")
                        or act in ("...", "…")
                    ):
                        continue
                    assert act in valid_actions, f"invalid teleop action {act!r} in {f}"
                    if act in ("shadow", "--shadow"):
                        assert mode in (
                            "wuji",
                            "wuji-holo",
                        ), f"unsupported shadow for {mode!r} in {f}"
    assert (
        found >= 20
    ), f"expected >=20 ./h2wbc command references across docs/skills, found {found}"


def test_all_markdown_relative_links_exist():
    """#72: every relative markdown link across README, AGENTS, docs, reference, and skills must exist."""
    md_files = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        ROOT / "SECURITY.md",
        ROOT / "reference/README.md",
        ROOT / "runtime/xvi_teleop/README.md",
        *sorted((ROOT / "docs").glob("*.md")),
        *sorted((ROOT / "skills").glob("*/SKILL.md")),
    ]

    def _heading_slugs(md_path: Path) -> set[str]:
        slugs: set[str] = set()
        body = re.sub(r"```.*?```", "", md_path.read_text(encoding="utf-8"), flags=re.S)
        for line in body.splitlines():
            hm = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
            if not hm:
                continue
            raw = re.sub(r"[`*_~]", "", hm.group(1)).lower()
            slug = re.sub(r"[^a-z0-9\s-]", "", raw)
            slug = re.sub(r"\s+", "-", slug.strip())
            if slug:
                slugs.add(slug)
        return slugs

    link_re = re.compile(r"\]\(([^)]+)\)")
    html_re = re.compile(r'(?:href|src)="([^"]+)"')
    broken: list[str] = []
    slug_cache: dict[Path, set[str]] = {}
    for f in md_files:
        if not f.is_file():
            continue
        text = f.read_text(encoding="utf-8")
        # Strip fenced code blocks so regex doesn't inspect code snippets
        stripped = re.sub(r"```.*?```", "", text, flags=re.S)
        targets = [m.group(1).strip() for m in link_re.finditer(stripped)]
        targets.extend(m.group(1).strip() for m in html_re.finditer(stripped))
        for target in targets:
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            rel, _, frag = target.partition("#")
            resolved = f.resolve() if not rel else (f.parent / rel).resolve()
            if not resolved.exists():
                broken.append(f"{f.relative_to(ROOT)} -> {target}")
                continue
            if frag and resolved.is_file() and resolved.suffix == ".md":
                slugs = slug_cache.setdefault(resolved, _heading_slugs(resolved))
                if frag not in slugs:
                    broken.append(f"{f.relative_to(ROOT)} -> {target} (missing anchor #{frag})")
    assert not broken, f"Broken markdown links: {broken}"


def test_no_stale_legacy_command_paths_in_docs():
    """#63/#72: docs and skills must not reference removed legacy command paths."""
    md_files = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        ROOT / "reference/README.md",
        ROOT / "runtime/xvi_teleop/README.md",
        *sorted((ROOT / "docs").glob("*.md")),
        *sorted((ROOT / "skills").glob("*/SKILL.md")),
    ]
    forbidden = (
        "./replay-motion",
        "tools/convert_motion_npy.py",
        "python3 launch.py",
        "root_pos.csv",
        "root_rot.csv",
    )
    hits: list[str] = []
    for f in md_files:
        text = f.read_text(encoding="utf-8")
        for tok in forbidden:
            if tok in text:
                hits.append(f"{f.relative_to(ROOT)} contains {tok!r}")
    assert not hits, f"Stale doc references found: {hits}"


def test_replay_keybindings_consistent_across_controls_and_skill():
    """#61/#72: docs/CONTROLS.md and skills/run-robot/SKILL.md must agree on replay bindings."""
    controls = (ROOT / "docs/CONTROLS.md").read_text(encoding="utf-8")
    skill = (ROOT / "skills/run-robot/SKILL.md").read_text(encoding="utf-8")

    for required in ("L1 / R1", "`T`", "`R`", "`P` / `N`", "`I`", "`O`", "Start", "Select"):
        assert required in controls, f"docs/CONTROLS.md missing {required!r}"
        assert required in skill, f"skills/run-robot/SKILL.md missing {required!r}"

    # Guard against the #61 regressions (D-pad Left/Right listed as clip switch or `s` as play)
    assert "| **Left / Right** | Previous / next" not in controls
    assert "| `s` | Start / pause" not in controls
    assert "D-pad Left / Right" in controls
    assert "`Q` / `E`" in controls
    assert "`H`" in controls


def test_h2wbc_replay_routing(tmp_path: Path):
    """Verify ./h2wbc replay routes default to replay_planner and --no-planner/--keyboard to launch.py."""
    h2wbc = _make_stub_repo(tmp_path)

    r = _run_stub(h2wbc, "replay", "lunge")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["script"] == "runtime/cli/replay_planner.py"
    assert d["argv"] == ["--motion", "lunge"]

    r = _run_stub(h2wbc, "replay", "--dry-run", "squat")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["script"] == "runtime/cli/replay_planner.py"
    assert d["argv"] == ["--motion", "squat", "--dry-run"]

    r = _run_stub(h2wbc, "replay", "--no-planner", "dance")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["script"] == "runtime/cli/launch.py"
    assert d["argv"] == ["--mode", "replay", "--motion", "dance"]

    r = _run_stub(h2wbc, "replay", "--keyboard", "--dry-run", "lunge")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["script"] == "runtime/cli/launch.py"
    assert d["argv"] == ["--mode", "replay", "--motion", "lunge", "--keyboard", "--dry-run"]


def test_conflicting_daemons_default_and_env_override(monkeypatch):
    """host.find_conflicting_daemons catches head-bench by default and honors H2WBC_EXTRA_CONFLICTING_PROCESSES."""
    from runtime.cli import host as X

    ps_out = (
        "101 /usr/bin/python3 runtime/cli/h2ctl.py head-bench --config x.json\n"
        "202 /usr/bin/python3 custom_motor_daemon.py\n"
        "303 /usr/bin/python3 benign_worker.py\n"
    )
    monkeypatch.delenv("H2WBC_EXTRA_CONFLICTING_PROCESSES", raising=False)
    default_hits = X.find_conflicting_daemons(ps_out)
    assert len(default_hits) == 1 and "head-bench" in default_hits[0]

    monkeypatch.setenv("H2WBC_EXTRA_CONFLICTING_PROCESSES", "custom_motor_daemon.py, other_tool")
    extra_hits = X.find_conflicting_daemons(ps_out)
    assert len(extra_hits) == 2
    assert any("custom_motor_daemon.py" in line for line in extra_hits)


def test_hand_backend_probe_uses_bounds_path_fallback(tmp_path: Path, monkeypatch):
    """HandBackend.__init__ sets bounds_path so probe() works when profile JSON omits 'source'."""
    import types

    monkeypatch.syspath_prepend(str(ROOT / "runtime/hands"))
    import hand_backend

    profile = tmp_path / "left_bounds.json"
    profile.write_text(
        json.dumps({"side": "left", "low": [-1.0] * 20, "high": [1.0] * 20}),
        encoding="utf-8",
    )

    class _Sub:
        def __init__(self, frame):
            self._frame = frame

        def recv(self):
            f, self._frame = self._frame, None
            return f

        def close(self):
            pass

    class _FakeHand:
        info = types.SimpleNamespace(serial_number="SN1", firmware_version="3.1.0")

        def __init__(self):
            joints = [
                types.SimpleNamespace(
                    nid=i,
                    position=0.0,
                    velocity=0.0,
                    effort=0.0,
                    error_code_current=0,
                    status_word=types.SimpleNamespace(ext_state=1),
                )
                for i in range(20)
            ]
            hdr = types.SimpleNamespace(seq=1, timestamp_us=1000)
            self._s = _Sub(types.SimpleNamespace(header=hdr, joints=joints))
            self._d = _Sub(types.SimpleNamespace(header=hdr, joints=joints))

        def handedness(self):
            return types.SimpleNamespace(get=lambda: "left")

        def hw_version(self):
            return types.SimpleNamespace(get=lambda: "2.0")

        def joint_states(self):
            return types.SimpleNamespace(subscribe=lambda: self._s)

        def joint_diagnostics(self):
            return types.SimpleNamespace(subscribe=lambda: self._d)

        def disconnect(self):
            pass

    fake_sdk = types.SimpleNamespace(
        WujiHand2=type(
            "WujiHand2",
            (_FakeHand,),
            {"nid_to_joint_index": staticmethod(lambda nid: nid)},
        )
    )
    hand_inst = fake_sdk.WujiHand2()
    mgr = types.SimpleNamespace(connect=lambda sn, device_name: hand_inst)
    backend = hand_backend.HandBackend(mgr, "SN1", "left", str(profile), fake_sdk)
    try:
        res = backend.probe()
        assert res["limit_source"] == str(profile)
        assert res["motor_commands_sent"] is False
    finally:
        backend.close()


def test_download_models_http_and_from_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import functools
    import hashlib
    import http.server
    import json
    import threading

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import download_models

    payload_a = b"dummy-onnx-weights-a" * 64
    payload_b = b"dummy-so-runtime-b" * 32
    sha_a = hashlib.sha256(payload_a).hexdigest()
    sha_b = hashlib.sha256(payload_b).hexdigest()

    src_dir = tmp_path / "release_assets"
    src_dir.mkdir()
    (src_dir / "decoder.onnx").write_bytes(payload_a)
    (src_dir / "libPXREARobotSDK.so").write_bytes(payload_b)

    fake_root = tmp_path / "repo"
    (fake_root / "configs").mkdir(parents=True)
    manifest = {
        "downloaded": {
            "models/h2_wbc/decoder.onnx": sha_a,
            "runtime/sidecar/xr/lib/libPXREARobotSDK.so": sha_b,
        }
    }
    (fake_root / "configs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Offline --from-dir install + idempotent verify-only
    got = download_models.download_assets(root=fake_root, from_dir=src_dir, quiet=True)
    assert len(got) == 2
    assert (fake_root / "models/h2_wbc/decoder.onnx").read_bytes() == payload_a
    assert (fake_root / "runtime/sidecar/xr/lib/libPXREARobotSDK.so").read_bytes() == payload_b
    assert download_models.download_assets(root=fake_root, verify_only=True, quiet=True) == got

    # 2. HTTP download via local server + tamper detection
    (fake_root / "models/h2_wbc/decoder.onnx").unlink()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(src_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        monkeypatch.delenv("GH_TOKEN", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        got2 = download_models.download_assets(root=fake_root, base_url=base_url, quiet=True)
        assert len(got2) == 2
        assert (fake_root / "models/h2_wbc/decoder.onnx").read_bytes() == payload_a

        # Corrupted remote file must be rejected without clobbering dst
        (src_dir / "decoder.onnx").write_bytes(b"corrupted")
        (fake_root / "models/h2_wbc/decoder.onnx").unlink()
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            download_models.download_assets(root=fake_root, base_url=base_url, quiet=True)
        assert not (fake_root / "models/h2_wbc/decoder.onnx").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_download_models_strips_auth_on_cross_host_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import download_models

    handler = download_models._StripAuthOnCrossHostRedirect()
    orig = urllib.request.Request(
        "https://api.github.com/repos/xvirobotics/xvi-h2-wbc/releases/assets/1",
        headers={
            "Authorization": "Bearer secret-token",
            "Accept": "application/octet-stream",
            "User-Agent": "xvi-h2-wbc-downloader/1.0",
        },
    )
    cross = handler.redirect_request(
        orig,
        None,
        302,
        "Found",
        {},
        "https://objects.githubusercontent.com/github-production-release-asset/1?sig=abc",
    )
    assert cross is not None
    assert not cross.has_header("Authorization")
    assert not cross.has_header("Accept")
    assert cross.get_header("User-agent") == "xvi-h2-wbc-downloader/1.0"

    same = handler.redirect_request(
        orig,
        None,
        302,
        "Found",
        {},
        "https://api.github.com/repos/xvirobotics/xvi-h2-wbc/releases/assets/2",
    )
    assert same is not None
    assert same.get_header("Authorization") == "Bearer secret-token"


def test_planner_launchers_match_prepare_tf32_override() -> None:
    prepare_src = (ROOT / "scripts/prepare.py").read_text(encoding="utf-8")
    assert '"NVIDIA_TF32_OVERRIDE": "0"' in prepare_src
    for rel in (
        "runtime/sidecar/one_command.py",
        "runtime/cli/replay_planner.py",
        "runtime/planner/onnx_planner.py",
    ):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "NVIDIA_TF32_OVERRIDE" in src, f"{rel} missing NVIDIA_TF32_OVERRIDE parity"
