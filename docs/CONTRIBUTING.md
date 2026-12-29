# Contributing

## Code Style

- **Python**: Follows NVIDIA [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)
  and Google Python Style guidelines: `black` (line length 100) + `ruff` (`E`, `F`, `I`, line length
  115), configured in [`pyproject.toml`](../pyproject.toml).
- **C++**: C++20 following Google C++ Style conventions (2-space indent, `CamelCase` functions/types,
  `snake_case_` member variables).

```bash
pip install -r scripts/requirements/dev.txt   # optional if uvx is available
./h2wbc lint                                  # check only
./h2wbc lint --fix                            # auto-fix imports and format
```

Pre-commit hooks are configured in [`.pre-commit-config.yaml`](../.pre-commit-config.yaml):

```bash
pip install pre-commit && pre-commit install
```

Upstream and prebuilt trees are excluded from automatic formatting to preserve upstream diff
cleanliness: `cpp/`, `runtime/h2wbc_teleop/`, `runtime/hands/build/`, `runtime/sidecar/xr/`.
Document any intentional edits to those directories in [`PROVENANCE.md`](PROVENANCE.md).

Modules imported by bare name after appending their directory to `sys.path` must be listed under
`known-local-folder` in [`pyproject.toml`](../pyproject.toml).

## Commit Conventions

Follow Conventional Commits and Google commit message guidelines:

- Format: `<type>(<scope>): <imperative summary>` (subject line `<= 72` characters).
  Common types: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`.
- Keep changes to policy weights, observation configuration, control parameters, and reference data
  in separate atomic commits.
- State clearly in the commit body *why* the change was made and how it was verified.

## Release Manifest

`./h2wbc replay`, `./h2wbc teleop body`, and `./h2wbc teleop wuji` verify SHA-256 hashes and pinned
submodule commits against `configs/manifest.json` before starting. After modifying any tracked
runtime file, regenerate and commit the manifest:

```bash
python3 scripts/update_manifest.py
```

On Jetson AGX Thor, re-run `./h2wbc prepare` whenever the repository or host environment changes.

## Pre-Submission Checklist

1. `./h2wbc lint` passes with zero errors.
2. `python3 tests/test_source_gate.py`, `python3 tests/test_body_pose_guard.py`, and
   `python3 tests/test_planner_unit.py` pass.
3. `configs/manifest.json` has been regenerated via `python3 scripts/update_manifest.py`.
4. For changes affecting control, inference, teleoperation, or hands, verify on Jetson AGX Thor:
   `./h2wbc prepare`, `./h2wbc teleop body check`, `./h2wbc teleop wuji check`,
   `python3 tests/check.py`, and `python3 tests/entry_replay.py`.
