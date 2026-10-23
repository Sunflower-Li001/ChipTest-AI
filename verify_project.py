"""标准库离线核对交付数据、代码和模型；不执行模型、不修改文件。"""
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def main():
    manifest = json.loads((PROJECT / "release_manifest.json").read_text(encoding="utf-8"))
    failures = []
    for name, expected in manifest["files"].items():
        path = (PROJECT / name).resolve()
        if not path.is_relative_to(PROJECT.resolve()):
            raise ValueError("交付清单含项目外路径。")
        if not path.is_file() or path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            failures.append(name)
    if failures:
        print("校验失败：", failures)
        return 1
    print("交付文件校验通过：", len(manifest["files"]), "份；未加载模型、未写入数据库。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
