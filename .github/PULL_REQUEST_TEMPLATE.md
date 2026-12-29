## Summary

- What does this PR change and why?

## Verification

- [ ] `./h2wbc lint` passes (`ruff` + `black`)
- [ ] `pytest runtime/xvi_teleop/tests -q` passes
- [ ] C++ build, unit tests, and 24-case parity (`./h2wbc prepare --backend ort --skip-dry-run`) pass (if C++ touched)
- [ ] `python3 scripts/update_manifest.py --check` passes (if tracked files changed)
- [ ] Hardware safety checklist verified (for any change affecting motor commands, e-stops, or hand control)
