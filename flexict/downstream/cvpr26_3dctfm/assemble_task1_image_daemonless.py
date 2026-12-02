"""Assemble the Task 1 Docker archive without a local Docker daemon.

This is a recovery path for hosts where Docker Desktop is installed but cannot
start until Windows is rebooted. It appends one filesystem layer to a
Docker-legacy archive of the pinned PyTorch base image.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import io
import json
import os
import shutil
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


SITE_PACKAGES = PurePosixPath("opt/conda/lib/python3.11/site-packages")
CONDA_PREFIX = PurePosixPath("opt/conda")
RUNTIME_ENV = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": "/workspace/FlexiCT",
    "INPUT_DIR": "/workspace/inputs",
    "OUTPUT_DIR": "/workspace/outputs",
    "MODEL": "flexict-vlm",
    "CHECKPOINT": "/workspace/checkpoints/3D_VLM_final_model.pth",
    "TARGET_SPACING": "2,2,2",
    "MAX_SHAPE": "96,192,192",
    "DEVICE": "auto",
    "AMP": "auto",
    "OUTPUT_DIM": "2048",
    "OUTPUT_LAYOUT": "flat",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-archive", type=Path, required=True)
    parser.add_argument("--wheels-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=root / "3D_VLM_final_model.pth")
    parser.add_argument("--repo-root", type=Path, default=root)
    parser.add_argument("--tag", default="flexict_alldata_lp:latest")
    parser.add_argument("--output", type=Path, default=root / "outputs/docker_submission/flexict_alldata_lp.tar.gz")
    parser.add_argument("--keep-tar", action="store_true")
    return parser.parse_args()


def normalized_tar_info(name: str, size: int, mode: int = 0o644) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mode = mode
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.mtime = 0
    return info


def add_bytes(archive: tarfile.TarFile, name: str, data: bytes, mode: int = 0o644) -> None:
    archive.addfile(normalized_tar_info(name, len(data), mode), io.BytesIO(data))


def add_host_file(archive: tarfile.TarFile, source: Path, destination: PurePosixPath, mode: int) -> None:
    info = normalized_tar_info(destination.as_posix(), source.stat().st_size, mode)
    with source.open("rb") as handle:
        archive.addfile(info, handle)


def safe_zip_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe wheel member path: {name!r}")
    return path


def wheel_destination(member_name: str) -> PurePosixPath | None:
    path = safe_zip_path(member_name)
    if not path.parts:
        return None
    if path.parts[0].endswith(".data") and len(path.parts) >= 3:
        category = path.parts[1]
        remainder = PurePosixPath(*path.parts[2:])
        if category in {"purelib", "platlib"}:
            return SITE_PACKAGES / remainder
        if category == "scripts":
            return CONDA_PREFIX / "bin" / remainder
        if category == "headers":
            return CONDA_PREFIX / "include" / remainder
        if category == "data":
            return CONDA_PREFIX / remainder
        return None
    return SITE_PACKAGES / path


def add_wheels(archive: tarfile.TarFile, wheels_dir: Path) -> list[str]:
    wheels = sorted(wheels_dir.glob("*.whl"))
    required = ("numpy-", "simpleitk-", "h5py-", "tqdm-")
    names_lower = [path.name.lower() for path in wheels]
    missing = [prefix for prefix in required if not any(name.startswith(prefix) for name in names_lower)]
    if missing:
        raise FileNotFoundError(f"Missing required wheel prefixes under {wheels_dir}: {missing}")

    added: list[str] = []
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as zipped:
            for member in zipped.infolist():
                if member.is_dir():
                    continue
                destination = wheel_destination(member.filename)
                if destination is None:
                    continue
                mode = (member.external_attr >> 16) & 0o777
                if mode == 0:
                    mode = 0o755 if ".data/scripts/" in member.filename else 0o644
                data = zipped.read(member)
                add_bytes(archive, destination.as_posix(), data, mode)
        added.append(wheel.name)
    return added


def add_source_tree(archive: tarfile.TarFile, source: Path, destination: PurePosixPath) -> None:
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        relative = PurePosixPath(path.relative_to(source).as_posix())
        mode = 0o755 if path.suffix == ".sh" else 0o644
        add_host_file(archive, path, destination / relative, mode)


def create_runtime_layer(layer_path: Path, repo_root: Path, wheels_dir: Path, checkpoint: Path) -> None:
    if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000_000:
        raise FileNotFoundError(f"Missing or unexpectedly small VLM checkpoint: {checkpoint}")

    with tarfile.open(layer_path, "w", format=tarfile.PAX_FORMAT) as layer:
        wheels = add_wheels(layer, wheels_dir)
        add_source_tree(layer, repo_root / "flexi_ct", PurePosixPath("workspace/FlexiCT/flexi_ct"))
        add_source_tree(
            layer,
            repo_root / "downstream/cvpr26_3dctfm",
            PurePosixPath("workspace/FlexiCT/downstream/cvpr26_3dctfm"),
        )
        add_host_file(
            layer,
            repo_root / "downstream/__init__.py",
            PurePosixPath("workspace/FlexiCT/downstream/__init__.py"),
            0o644,
        )
        for name in ("LICENSE", "readme.md"):
            add_host_file(layer, repo_root / name, PurePosixPath(f"workspace/FlexiCT/{name}"), 0o644)
        add_host_file(
            layer,
            checkpoint,
            PurePosixPath("workspace/checkpoints/3D_VLM_final_model.pth"),
            0o444,
        )
    print(f"Runtime layer: {layer_path} ({layer_path.stat().st_size} bytes)")
    print(f"Wheels: {', '.join(wheels)}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge_env(base_env: list[str] | None) -> list[str]:
    merged: dict[str, str] = {}
    order: list[str] = []
    for item in base_env or []:
        key, _, value = item.partition("=")
        if key not in merged:
            order.append(key)
        merged[key] = value
    for key, value in RUNTIME_ENV.items():
        if key not in merged:
            order.append(key)
        merged[key] = value
    return [f"{key}={merged[key]}" for key in order]


def json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def split_tag(tag: str) -> tuple[str, str]:
    if ":" not in tag.rsplit("/", 1)[-1]:
        return tag, "latest"
    return tuple(tag.rsplit(":", 1))  # type: ignore[return-value]


def assemble_archive(base_archive: Path, output_tar: Path, layer_path: Path, tag: str) -> None:
    created = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    diff_id = sha256_file(layer_path)

    with tarfile.open(base_archive, "r") as source:
        manifest = json.load(source.extractfile("manifest.json"))
        if len(manifest) != 1:
            raise ValueError(f"Expected one base image, found {len(manifest)}")
        base_manifest = manifest[0]
        base_config = json.load(source.extractfile(base_manifest["Config"]))
        parent_layer_id = base_manifest["Layers"][-1].split("/", 1)[0]
        layer_id = hashlib.sha256(f"{parent_layer_id}\n{diff_id}".encode()).hexdigest()

        config = copy.deepcopy(base_config)
        config["created"] = created
        runtime_config = config.setdefault("config", {})
        runtime_config["Env"] = merge_env(runtime_config.get("Env"))
        runtime_config["WorkingDir"] = "/workspace/FlexiCT/downstream/cvpr26_3dctfm"
        runtime_config["User"] = ""
        runtime_config["Entrypoint"] = []
        runtime_config["Cmd"] = ["sh", "extract_feat_LP.sh"]
        config.setdefault("rootfs", {}).setdefault("diff_ids", []).append(f"sha256:{diff_id}")
        config.setdefault("history", []).append(
            {
                "created": created,
                "created_by": "FlexiCT Task 1 daemonless runtime layer",
                "comment": "downstream/cvpr26_3dctfm/assemble_task1_image_daemonless.py",
            }
        )
        config_data = json_bytes(config)
        config_name = f"{hashlib.sha256(config_data).hexdigest()}.json"

        layers = [*base_manifest["Layers"], f"{layer_id}/layer.tar"]
        final_manifest = [{"Config": config_name, "RepoTags": [tag], "Layers": layers}]
        repository, tag_name = split_tag(tag)
        repositories = {repository: {tag_name: layer_id}}
        legacy_layer = {
            "architecture": "amd64",
            "created": created,
            "os": "linux",
            "config": runtime_config,
            "container_config": {"Cmd": ["sh", "extract_feat_LP.sh"]},
            "id": layer_id,
            "parent": parent_layer_id,
        }

        with tarfile.open(output_tar, "w", format=tarfile.PAX_FORMAT) as destination:
            skip = {"manifest.json", "repositories"}
            for member in source:
                if member.name in skip:
                    continue
                fileobj = source.extractfile(member) if member.isfile() else None
                destination.addfile(member, fileobj)

            destination.add(layer_path, arcname=f"{layer_id}/layer.tar", recursive=False)
            add_bytes(destination, f"{layer_id}/VERSION", b"1.0")
            add_bytes(destination, f"{layer_id}/json", json_bytes(legacy_layer))
            add_bytes(destination, config_name, config_data)
            add_bytes(destination, "manifest.json", json_bytes(final_manifest))
            add_bytes(destination, "repositories", json_bytes(repositories))

    print(f"Docker archive: {output_tar} ({output_tar.stat().st_size} bytes)")
    print(f"Tag: {tag}")
    print(f"Runtime layer diff ID: sha256:{diff_id}")


def compress_archive(source: Path, destination: Path) -> None:
    with source.open("rb") as input_stream, destination.open("wb") as output_stream:
        with gzip.GzipFile(fileobj=output_stream, mode="wb", compresslevel=1, mtime=0) as compressed:
            shutil.copyfileobj(input_stream, compressed, length=16 * 1024 * 1024)
    print(f"Compressed archive: {destination} ({destination.stat().st_size} bytes)")


def main() -> None:
    args = parse_args()
    base_archive = args.base_archive.resolve()
    wheels_dir = args.wheels_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    repo_root = args.repo_root.resolve()
    output = args.output.resolve()
    if not output.name.endswith(".tar.gz"):
        raise ValueError("--output must end in .tar.gz")
    output.parent.mkdir(parents=True, exist_ok=True)
    output_tar = output.with_suffix("")
    layer_path = output.parent / f".{output.stem}.runtime-layer.tar"

    try:
        create_runtime_layer(layer_path, repo_root, wheels_dir, checkpoint)
        assemble_archive(base_archive, output_tar, layer_path, args.tag)
        compress_archive(output_tar, output)
    finally:
        layer_path.unlink(missing_ok=True)
        if not args.keep_tar:
            output_tar.unlink(missing_ok=True)

    if output.stat().st_size >= 15 * 1024**3:
        raise RuntimeError(f"Final archive exceeds the challenge's 15 GiB limit: {output}")


if __name__ == "__main__":
    main()
