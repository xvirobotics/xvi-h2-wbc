#!/usr/bin/env python3
"""Download and SHA-256 verify large XVI H2 WBC release assets.

Assets are listed with their pinned SHA-256 checksums in ``configs/manifest.json``
under the ``"downloaded"`` section, keeping the Git repository lightweight and
free of Git LFS dependencies.

Examples:
  ./h2wbc download
  ./h2wbc download --from-dir /path/to/v1.0-assets
  ./h2wbc download --base-url https://mirror.example/xvi-h2-wbc/v1.0
  ./h2wbc download --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs/manifest.json"
DEFAULT_GH_REPO = "xvirobotics/xvi-h2-wbc"
DEFAULT_RELEASE_TAG = "v1.0"
DEFAULT_BASE_URL = f"https://github.com/{DEFAULT_GH_REPO}/releases/download/{DEFAULT_RELEASE_TAG}"
CHUNK_BYTES = 1 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def load_assets(manifest_path: Path = MANIFEST_PATH) -> dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    downloaded = manifest.get("downloaded", {})
    if not isinstance(downloaded, dict) or not downloaded:
        raise SystemExit(f"no 'downloaded' assets listed in {manifest_path}")
    return {str(k): str(v) for k, v in downloaded.items()}


def _github_api_asset_urls(repo: str, tag: str, token: str) -> dict[str, str]:
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "xvi-h2-wbc-downloader/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return {a["name"]: a["url"] for a in payload.get("assets", []) if "name" in a and "url" in a}


class _StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """Drop Authorization/Accept on cross-host redirects (GitHub API -> blob SAS)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc.lower()
        new_host = urllib.parse.urlsplit(newurl).netloc.lower()
        if old_host != new_host:
            for hdr in ("Authorization", "Accept"):
                new_req.remove_header(hdr)
        return new_req


def _stream_download(
    url: str,
    part_path: Path,
    *,
    headers: dict[str, str] | None = None,
    quiet: bool = False,
) -> None:
    req_headers = {"User-Agent": "xvi-h2-wbc-downloader/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    opener = urllib.request.build_opener(_StripAuthOnCrossHostRedirect)
    with opener.open(req, timeout=120) as resp, part_path.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(CHUNK_BYTES)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if not quiet and total > 0 and sys.stdout.isatty():
                pct = 100.0 * done / total
                print(
                    f"\r  {done / 1e6:6.1f} / {total / 1e6:6.1f} MB ({pct:5.1f}%)",
                    end="",
                    flush=True,
                )
        if not quiet and total > 0 and sys.stdout.isatty():
            print("", flush=True)


def _copy_from_dir(src_dir: Path, rel: str, part_path: Path) -> bool:
    for cand in (src_dir / rel, src_dir / Path(rel).name):
        if cand.is_file():
            shutil.copy2(cand, part_path)
            return True
    return False


def download_assets(
    *,
    root: Path = ROOT,
    manifest_path: Path | None = None,
    base_url: str | None = None,
    from_dir: Path | None = None,
    gh_repo: str = DEFAULT_GH_REPO,
    gh_tag: str = DEFAULT_RELEASE_TAG,
    only: list[str] | None = None,
    verify_only: bool = False,
    quiet: bool = False,
) -> list[str]:
    mpath = manifest_path or (root / "configs/manifest.json")
    assets = load_assets(mpath)
    if only:
        assets = {
            rel: digest
            for rel, digest in assets.items()
            if any(pat in rel or pat == Path(rel).name for pat in only)
        }
        if not assets:
            raise SystemExit(f"no assets matched --only={only}")

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    use_default_gh = (base_url is None or base_url.rstrip("/") == DEFAULT_BASE_URL) and (
        from_dir is None
    )
    api_assets: dict[str, str] | None = None
    eff_base = (base_url or DEFAULT_BASE_URL).rstrip("/")

    verified: list[str] = []
    missing_or_bad: list[str] = []

    for rel, expected in assets.items():
        dst = root / rel
        if dst.is_file():
            got = sha256_file(dst)
            if got == expected:
                if not quiet:
                    print(f"[download] OK (cached): {rel}")
                verified.append(rel)
                continue
            if verify_only:
                print(
                    f"[download] FAIL (SHA-256 mismatch): {rel} (got {got}, expected {expected})",
                    file=sys.stderr,
                )
                missing_or_bad.append(rel)
                continue
            if not quiet:
                print(f"[download] re-fetching mismatched {rel} (got {got[:12]}...)")
        elif verify_only:
            print(f"[download] FAIL (missing): {rel}", file=sys.stderr)
            missing_or_bad.append(rel)
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        if part.exists():
            part.unlink()

        try:
            if from_dir is not None:
                if not _copy_from_dir(from_dir, rel, part):
                    raise RuntimeError(
                        f"asset '{Path(rel).name}' not found under {from_dir} "
                        f"(checked '{rel}' and '{Path(rel).name}')"
                    )
                if not quiet:
                    print(f"[download] copied from {from_dir}: {rel}")
            else:
                name = Path(rel).name
                if token and use_default_gh:
                    if api_assets is None:
                        api_assets = _github_api_asset_urls(gh_repo, gh_tag, token)
                    if name not in api_assets:
                        raise RuntimeError(
                            f"asset '{name}' not found in GitHub release {gh_repo}@{gh_tag}"
                        )
                    if not quiet:
                        print(
                            f"[download] fetching {name} via GitHub release API "
                            f"({gh_repo}@{gh_tag})"
                        )
                    _stream_download(
                        api_assets[name],
                        part,
                        headers={
                            "Accept": "application/octet-stream",
                            "Authorization": f"Bearer {token}",
                        },
                        quiet=quiet,
                    )
                else:
                    url = f"{eff_base}/{name}"
                    if not quiet:
                        print(f"[download] fetching {url}")
                    _stream_download(url, part, quiet=quiet)

            got = sha256_file(part)
            if got != expected:
                raise RuntimeError(f"SHA-256 mismatch for {rel}: got {got}, expected {expected}")
            os.replace(part, dst)
            if rel.endswith(".so"):
                dst.chmod(0o755)
            if not quiet:
                print(f"[download] OK (verified): {rel}")
            verified.append(rel)
        except Exception as exc:
            if part.exists():
                part.unlink()
            if isinstance(exc, urllib.error.HTTPError):
                raise RuntimeError(
                    f"HTTP {exc.code} downloading {rel} from {eff_base}/{Path(rel).name}. "
                    "Pass --from-dir <dir> for offline assets or set GH_TOKEN for private releases."
                ) from exc
            raise

    if verify_only and missing_or_bad:
        raise SystemExit(
            f"{len(missing_or_bad)} release asset(s) missing or invalid; run: ./h2wbc download"
        )
    return verified


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify large XVI H2 WBC release assets."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("H2WBC_RELEASE_URL") or None,
        help=f"Base URL hosting release assets (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--from-dir",
        type=Path,
        default=(
            Path(os.environ["H2WBC_ASSETS_DIR"]) if os.environ.get("H2WBC_ASSETS_DIR") else None
        ),
        help="Install assets from a local directory instead of downloading over HTTP",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("H2WBC_GH_REPO", DEFAULT_GH_REPO),
        help=f"GitHub repo slug used when GH_TOKEN/GITHUB_TOKEN is set (default: {DEFAULT_GH_REPO})",
    )
    parser.add_argument(
        "--tag",
        default=os.environ.get("H2WBC_RELEASE_TAG", DEFAULT_RELEASE_TAG),
        help=f"GitHub release tag used with GH_TOKEN/GITHUB_TOKEN (default: {DEFAULT_RELEASE_TAG})",
    )
    parser.add_argument(
        "--only",
        action="append",
        help="Download/verify only assets matching this path substring or filename (repeatable)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local assets against configs/manifest.json without downloading",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)

    try:
        verified = download_assets(
            base_url=args.base_url,
            from_dir=args.from_dir,
            gh_repo=args.repo,
            gh_tag=args.tag,
            only=args.only,
            verify_only=args.verify_only,
            quiet=args.quiet,
        )
    except RuntimeError as exc:
        print(f"[download] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if not args.quiet:
        print(f"[download] READY ({len(verified)} asset(s) verified)")


if __name__ == "__main__":
    main()
