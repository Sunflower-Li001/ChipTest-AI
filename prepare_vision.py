"""下载官方 Carinthia 发布文件，校验后提取；不执行数据包中的代码。"""
import hashlib
import json
from pathlib import Path
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent / "data" / "carinthia"
FILES = {
    "carinthia_dataset.html": (2603942, "7ac95f3ef725c5fb03823f6e53f020b6"),
    "data.zip": (133840870, "457011cf9063e5a49751f33ea468309d"),
}


def download_segments(url, partial, size):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError("已有下载片段超过官方大小")
    segments = [(start, min(start + 8 * 1024 * 1024, size) - 1)
                for start in range(offset, size, 8 * 1024 * 1024)]
    def fetch(bounds):
        start, end = bounds
        target = partial.with_name(f"{partial.name}.{start}-{end}.segment")
        expected = end - start + 1
        if target.exists() and target.stat().st_size == expected:
            return target
        client = requests.Session()
        client.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=2,
            status_forcelist=[500, 502, 503, 504], respect_retry_after_header=True)))
        with client.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(30, 60)) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                raise ValueError("官方端点未返回正确的文件分段")
            temporary = target.with_suffix(".download")
            received = 0
            with temporary.open("wb") as output:
                for chunk in response.iter_content(64 * 1024):
                    received += len(chunk)
                    if received > expected:
                        raise ValueError("分段大小不匹配")
                    output.write(chunk)
            if received != expected:
                raise ValueError("文件分段不完整")
            temporary.replace(target)
        return target
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {pool.submit(fetch, bounds): bounds for bounds in segments}
        for task in as_completed(tasks):
            task.result()
            print("Verified download segment", tasks[task], flush=True)
    with partial.open("ab") as output:
        for start, end in segments:
            segment = partial.with_name(f"{partial.name}.{start}-{end}.segment")
            with segment.open("rb") as source:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=2,
        status_forcelist=[500, 502, 503, 504], respect_retry_after_header=True)))
    for name, (size, checksum) in FILES.items():
        target = ROOT / name
        if not target.exists():
            url = f"https://zenodo.org/api/records/10715190/files/{name}/content"
            partial = target.with_suffix(target.suffix + ".partial")
            print("Downloading", name, flush=True)
            if name == "data.zip":
                download_segments(url, partial, size)
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                raise ValueError("已有下载片段超过官方大小")
            while offset < size:
                end = min(offset + 4 * 1024 * 1024, size) - 1
                with session.get(url, headers={"Range": f"bytes={offset}-{end}"}, stream=True, timeout=(30, 60)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                            raise ValueError("服务器返回的断点范围不匹配")
                        mode = "ab"
                        expected = end - offset + 1
                    elif response.status_code == 200:
                        # 官方端点若不支持 Range，重新下载当前任务的片段。
                        offset, mode, expected = 0, "wb", size
                    else:
                        raise ValueError("下载响应不符合要求")
                    received = 0
                    with partial.open(mode) as output:
                        for chunk in response.iter_content(64 * 1024):
                            received += len(chunk)
                            if received > expected:
                                raise ValueError("下载文件超过官方声明大小")
                            output.write(chunk)
                    if received != expected:
                        raise ValueError("下载响应长度不足，可重新运行继续下载")
                    offset += received
                    print(f"{name}: {offset / size:.0%}", flush=True)
            if partial.stat().st_size != size or hashlib.md5(partial.read_bytes()).hexdigest() != checksum:
                raise ValueError("官方文件大小或校验值不一致")
            partial.replace(target)
        if target.stat().st_size != size or hashlib.md5(target.read_bytes()).hexdigest() != checksum:
            raise ValueError("已存在文件与官方校验不一致")
        print("Verified", name, flush=True)
    destination = ROOT / "extracted"
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT / "data.zip") as archive:
        members = archive.infolist()
        if sum(item.file_size for item in members) > 1024 * 1024 * 1024:
            raise ValueError("解压后大小超过上限")
        for item in members:
            if not (destination / item.filename).resolve().is_relative_to(destination.resolve()):
                raise ValueError("压缩包中包含项目外路径")
        archive.extractall(destination)
        print("Archive entries:", len(members), flush=True)
        print("First entries:", [item.filename for item in members[:20]], flush=True)
    (ROOT / "source.json").write_text(json.dumps({
        "title": "Carinthia dataset v2", "url": "https://zenodo.org/records/10715190",
        "doi": "10.5281/zenodo.10715190", "license": "CC-BY-4.0",
        "authors": "Kofler et al.", "files": FILES,
        "scope": "SEM images from one production layer of unstructured semiconductor wafers"
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
