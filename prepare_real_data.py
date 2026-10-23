"""从官方发布点下载真实数据与许可快照；不修改现有数据、模型或数据库。"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

import requests

PROJECT = Path(__file__).resolve().parent


def download(url, path, expected_size=None, md5=None, cap=200_000_000):
    path.parent.mkdir(parents=True, exist_ok=True)
    def valid():
        return (path.is_file() and path.stat().st_size > 0 and (expected_size is None or path.stat().st_size == expected_size)
                and (md5 is None or hashlib.md5(path.read_bytes()).hexdigest() == md5))
    if valid():
        return
    if path.exists():
        raise ValueError(f"保留不一致的已有文件，不自动覆盖：{path}")
    temporary = path.with_suffix(path.suffix + ".part")
    if temporary.exists():
        raise ValueError(f"发现未完成下载，请先核对后重试：{temporary}")
    size = 0
    next_report = 20 * 1024 * 1024
    with requests.get(url, stream=True, timeout=(15, 45), headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        with temporary.open("xb") as output:
            for chunk in response.iter_content(1024 * 1024):
                size += len(chunk)
                if size > cap:
                    raise ValueError("下载超过本次许可的文件大小上限。")
                output.write(chunk)
                if size >= next_report:
                    print(path.name, f"{size / 1024 / 1024:.0f} MiB", flush=True)
                    next_report += 20 * 1024 * 1024
    if expected_size is not None and size != expected_size:
        raise ValueError("下载大小不符合官方清单，保留 .part 供核对。")
    if md5 and hashlib.md5(temporary.read_bytes()).hexdigest() != md5:
        raise ValueError("下载 MD5 不符合官方清单，保留 .part 供核对。")
    temporary.rename(path)


def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        infos = zipped.infolist()
        if len(infos) > 25_000 or sum(info.file_size for info in infos) > 1_000_000_000:
            raise ValueError("压缩包展开规模超限。")
        seen = set()
        for info in infos:
            name = PurePosixPath(info.filename.replace("\\", "/"))
            target = destination.joinpath(*name.parts).resolve()
            if name.is_absolute() or ".." in name.parts or any(":" in p for p in name.parts) or not target.is_relative_to(destination.resolve()) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("压缩包路径不安全。")
            if str(target).casefold() in seen:
                raise ValueError("压缩包存在重复路径。")
            seen.add(str(target).casefold())
            if info.is_dir():
                continue
            if target.exists():
                if target.stat().st_size != info.file_size or hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(zipped.read(info)).digest():
                    raise ValueError("已有解压文件不同，不自动覆盖。")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(info) as source, target.open("xb") as output:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(chunk)


def snapshot(url, path):
    download(url, path, cap=8_000_000)
    return path.read_bytes()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-masks", action="store_true")
    args = parser.parse_args()
    secom = PROJECT / "data/secom"
    metadata = json.loads(snapshot("https://archive.ics.uci.edu/api/dataset?id=179", secom / "source_metadata.json"))
    page = snapshot("https://archive.ics.uci.edu/dataset/179/secom", secom / "source_page.html")
    if b"CC BY 4.0" not in page or metadata["data"]["uci_id"] != 179:
        raise ValueError("SECOM 身份/许可未确认。")
    download("https://archive.ics.uci.edu/static/public/179/secom.zip", secom / "secom.zip", cap=8_000_000)
    extract(secom / "secom.zip", secom / "raw")
    manifest = {"url": metadata["data"]["repository_url"], "doi": metadata["data"]["dataset_doi"],
        "license": "CC-BY-4.0", "authors": metadata["data"]["creators"],
        "archive_sha256_local": hashlib.sha256((secom / "secom.zip").read_bytes()).hexdigest(),
        "checksum_note": "本机下载完整性标识，不冒充发布者提供的校验值。",
        "identity": "真实制造测量与产线 pass/fail 标签；不提供七项电气指标或四类故障标签。"}
    (secom / "source.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SECOM ready:", [p.relative_to(secom).as_posix() for p in (secom / "raw").rglob("*") if p.is_file()], flush=True)
    provenance = PROJECT / "data/st_awfd/source_evidence"
    try:
        snapshot("https://raw.githubusercontent.com/STMicroelectronics/ST-AWFD/main/README.md", provenance / "README.md")
        snapshot("https://raw.githubusercontent.com/STMicroelectronics/ST-AWFD/main/LICENSE", provenance / "LICENSE")
    except requests.RequestException as error:
        print("ST source snapshot pending:", type(error).__name__, flush=True)
    if args.with_masks:
        folder = PROJECT / "data/carinthia_s"
        data = json.loads(snapshot("https://zenodo.org/api/records/16895427", folder / "source_metadata.json"))
        if data["metadata"]["license"]["id"] != "cc-by-4.0" or data["metadata"]["title"] != "Carinthia-S dataset":
            raise ValueError("Carinthia-S 身份/许可未确认。")
        for item in data["files"]:
            if item["key"] not in ("data.zip", "carinthia-s_dataset.html"):
                continue
            download(item["links"]["self"], folder / item["key"], item["size"], item["checksum"].removeprefix("md5:"))
        extract(folder / "data.zip", folder / "extracted")
        print("Carinthia-S checksum/extraction OK; annotations extend existing images, not independent new images", flush=True)


if __name__ == "__main__":
    main()
