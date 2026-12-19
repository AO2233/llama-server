"""下载 models.py 里的 GGUF（固定版本，断点续传，校验大小和 SHA-256）。
装了 aria2c 就用它（8 连接），否则用内置的单连接下载。

  python download.py                 # 全部
  python download.py muse            # 一个模型的全部文件
  python download.py muse:IQ4_XS muse:mmproj muse:drafter
  python download.py --verify        # 只校验已有文件
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from models import FAMILIES, File

ROOT = Path(__file__).resolve().parent


def all_files() -> dict[str, tuple[Path, File]]:
    out = {}
    for key, f in FAMILIES.items():
        extra = [(k, v) for k, v in (("lora", f.lora), ("drafter", f.drafter)) if v]
        for name, file in [*f.quants.items(), ("mmproj", f.mmproj), *extra]:
            out[f"{key}:{name}"] = (ROOT / "models" / f.dir / file.name, file)
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(16 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def aria2c_download(url: str, size: int, partial: Path) -> Path:
    """aria2c 多连接下载到 .part；.part.aria2 控制文件记录进度，中断后重跑即续传。"""
    for attempt in range(5):
        # --disable-ipv6：本机 IPv6 不通时 aria2c 会卡在 "unreachable network" 无限重试
        subprocess.run(["aria2c", "--disable-ipv6=true", "--continue=true", "--max-connection-per-server=8",
                        "--split=8", "--min-split-size=64M", "--max-tries=0", "--retry-wait=5",
                        "--file-allocation=none", "--auto-file-renaming=false", "--allow-overwrite=false",
                        "--console-log-level=warn", "--summary-interval=30", "--user-agent=local-model-download/1.0",
                        f"--dir={partial.parent}", f"--out={partial.name}", url], check=False)
        control = partial.with_name(partial.name + ".aria2")
        if partial.exists() and partial.stat().st_size == size and not control.exists():
            return partial
        print(f"  aria2c 第 {attempt + 1} 次未完成，续传", flush=True)
        time.sleep(3)
    raise SystemExit(f"{partial.name} 下载未完成，重新运行本脚本即可续传。")


def download(file: File, target: Path) -> Path:
    url = f"https://huggingface.co/{file.repo}/resolve/{file.rev}/{file.name}?download=true"
    partial = target.with_suffix(target.suffix + ".part")
    if shutil.which("aria2c"):
        return aria2c_download(url, file.size, partial)
    for attempt in range(12):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == file.size:
            return partial
        headers = {"User-Agent": "local-model-download/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                if offset and (r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise RuntimeError("服务器不支持续传，保留 .part 文件")
                print(f"下载 {file.name}：从 {offset / 1e9:.2f} / {file.size / 1e9:.2f} GB 继续", flush=True)
                started = last = time.monotonic()
                received = 0
                with partial.open("ab" if offset else "wb") as dest:
                    while block := r.read(8 * 1024 * 1024):
                        dest.write(block)
                        received += len(block)
                        now = time.monotonic()
                        if now - last >= 15:
                            done = offset + received
                            print(f"  {done / file.size:.1%}  {done / 1e9:.2f} GB  "
                                  f"{received / (now - started) / 1e6:.1f} MB/s", flush=True)
                            last = now
            if partial.stat().st_size == file.size:
                return partial
            raise RuntimeError("连接提前结束")
        except (OSError, RuntimeError) as exc:
            # 不打印重定向 URL 或响应头：签名 CDN 链接里带凭据。
            print(f"  第 {attempt + 1} 次失败：{type(exc).__name__}，稍后续传", flush=True)
            time.sleep(3)
    raise SystemExit(f"{file.name} 下载未完成，重新运行本脚本即可续传。")


def fetch(kind: str, target: Path, file: File, verify_only: bool) -> bool:
    if not target.exists():
        if verify_only:
            print(f"{kind}: 缺失 {target}")
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        source = download(file, target)
    else:
        source = target
    if source.stat().st_size != file.size:
        print(f"{kind}: 大小不对（{source.stat().st_size} != {file.size}）")
        return False
    print(f"{kind}: 校验 SHA-256 ...", flush=True)
    if sha256(source) != file.sha256:
        print(f"{kind}: SHA-256 不匹配，文件保留待检查：{source}")
        return False
    if source != target:
        source.rename(target)
    print(f"{kind}: OK  {target}")
    return True


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    files = all_files()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kinds", nargs="*", metavar="KIND", help="、".join([*FAMILIES, *files]) + "；省略则全部")
    ap.add_argument("--verify", action="store_true", help="只校验，不下载")
    args = ap.parse_args()
    picked = []
    for kind in args.kinds or list(files):
        match = [k for k in files if k == kind or k.startswith(kind + ":")]
        if not match:
            ap.error(f"未知文件：{kind}（可选 {', '.join([*FAMILIES, *files])}）")
        picked += [k for k in match if k not in picked]
    results = [fetch(k, *files[k], args.verify) for k in picked]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
