"""Baixa dados e um LLM publico; mantem origem, revisao e SHA256."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fetch_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "RNA-academic-project"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        print(f"Baixando {path.name}...", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": "RNA-academic-project"})
        with urllib.request.urlopen(request, timeout=180) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        temporary.replace(path)
    record = {"url": url, "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
              "sha256": sha256(path), "checked_at_utc": datetime.now(timezone.utc).isoformat()}
    print(f"OK {path.name}: {record['bytes']:,} bytes", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    manifest_path = ROOT / "assets_manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}
    data_revision = manifest.get("data_revision") or fetch_json(
        "https://api.github.com/repos/americanas-tech/b2w-reviews01/commits/main")["sha"]
    manifest["data_revision"] = data_revision
    base = f"https://raw.githubusercontent.com/americanas-tech/b2w-reviews01/{data_revision}/"
    manifest["dataset"] = download(base + "B2W-Reviews01.csv", ROOT / "data/raw/B2W-Reviews01.csv")
    manifest["dataset_readme"] = download(base + "README.md", ROOT / "data/raw/README_fonte.md")
    manifest_path.write_text(json.dumps(manifest, indent=2), "utf-8")
    if args.data_only:
        return
    if platform.system() != "Windows":
        raise SystemExit("Em Linux/macOS, instale llama.cpp e configure o caminho em config.json.")
    if manifest.get("llama_cpp_version"):
        releases = [fetch_json("https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/" + manifest["llama_cpp_version"])]
    else:
        releases = fetch_json("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
    release = next(r for r in releases if any(a["name"].endswith("bin-win-cpu-x64.zip") for a in r["assets"]))
    candidates = [a for a in release["assets"] if a["name"].endswith("bin-win-cpu-x64.zip")]
    if len(candidates) != 1:
        raise RuntimeError(f"Asset CPU nao encontrado: {[a['name'] for a in release['assets']]}")
    asset = candidates[0]
    manifest["llama_cpp_version"] = release["tag_name"]
    manifest["llama_cpp"] = download(asset["browser_download_url"], ROOT / "tools/llama-cpu.zip")
    remote_digest = asset.get("digest")
    if remote_digest and remote_digest.startswith("sha256:"):
        assert remote_digest.split(":", 1)[1] == manifest["llama_cpp"]["sha256"], "SHA do binario diverge"
    with zipfile.ZipFile(ROOT / "tools/llama-cpu.zip") as archive:
        destination = (ROOT / "tools/llama").resolve()
        for member in archive.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination):
                raise RuntimeError("Caminho inseguro no ZIP")
        archive.extractall(destination)
    model_repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    revision_suffix = "/revision/" + manifest["model_revision"] if manifest.get("model_revision") else ""
    info = fetch_json(f"https://huggingface.co/api/models/{model_repo}{revision_suffix}?blobs=true")
    manifest["model_revision"] = info["sha"]
    filename = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    model_asset = next(x for x in info["siblings"] if x["rfilename"] == filename)
    url = f"https://huggingface.co/{model_repo}/resolve/{info['sha']}/{filename}"
    manifest["llm"] = download(url, ROOT / "models/llm" / filename)
    expected = model_asset.get("lfs", {}).get("sha256")
    if expected:
        assert expected == manifest["llm"]["sha256"], "SHA do modelo diverge"
    manifest_path.write_text(json.dumps(manifest, indent=2), "utf-8")
    print("Assets prontos. Origem e integridade em assets_manifest.json", flush=True)


if __name__ == "__main__":
    main()
