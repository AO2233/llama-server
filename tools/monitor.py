#!/usr/bin/env python3
"""llama-server 实时状态面板（终端，英文界面）。

数据来源：/slots（每个槽位的上下文、预填充、生成进度）、/metrics（处理中 / 排队、累计 token、
MTP 接受率，需要 --metrics）、/props（模型、上下文、默认参数）、本机 TCP 连接（在线客户端）、
nvidia-smi（显卡）、Windows 显存计数器（是否溢出到内存）。

  python monitor.py                     # 默认 http://127.0.0.1:9080
  python monitor.py --port 9081
  python monitor.py --svg out.svg       # 只渲染一帧到 SVG（检查布局用）
按 q 或 Ctrl+C 退出。
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:
    import psutil
    import rich  # noqa: F401
except ImportError as _exc:
    raise SystemExit(f"missing {_exc.name}: {sys.executable} -m pip install rich psutil") from None
from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

WINDOWS = os.name == "nt"

# ---------------------------------------------------------------- 配色（Tokyo Night 系）
FG = "#c0caf5"
MUTED = "#737aa2"
DIM = "#545c7e"
TRACK = "#292e42"
BORDER = "#3b4261"
CHIP = "#1f2335"
CYAN = "#7dcfff"
BLUE = "#7aa2f7"
TEAL = "#73daca"
GREEN = "#9ece6a"
AMBER = "#e0af68"
ORANGE = "#ff9e64"
RED = "#f7768e"
MAGENTA = "#bb9af7"
SPARK = " ▁▂▃▄▅▆▇█"


# ---------------------------------------------------------------- 格式化
def human(n: float | int | None) -> str:
    if n is None:
        return "—"
    n = float(n)
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            v = n / div
            return f"{v:.1f}{suf}" if v < 100 else f"{v:.0f}{suf}"
    return f"{n:.0f}"


def ctx_size(n: int | None) -> str:
    if not n:
        return "—"
    return f"{n // 1024}K" if n % 1024 == 0 else human(n)


def duration(sec: float | None) -> str:
    if sec is None:
        return "—"
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m{sec % 60:02d}s"
    if sec < 86400:
        return f"{sec // 3600}h{sec % 3600 // 60:02d}m"
    return f"{sec // 86400}d{sec % 86400 // 3600:02d}h"


def _rgb(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def mix(a: str, b: str, t: float) -> str:
    ra, rb = _rgb(a), _rgb(b)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ra, rb))


def heat(frac: float) -> str:
    """0 → 绿，0.75 → 黄，1 → 红。"""
    frac = min(max(frac, 0.0), 1.0)
    return mix(GREEN, AMBER, frac / 0.75) if frac < 0.75 else mix(AMBER, RED, (frac - 0.75) / 0.25)


def gbar(frac: float | None, width: int, c1: str, c2: str | None = None) -> Text:
    """渐变进度条：━ 逐格从 c1 渐变到 c2，末格半格精度，暗色轨道。"""
    t = Text(no_wrap=True)
    if width <= 0:
        return t
    if frac is None:
        return t.append("━" * width, style=TRACK)
    c2 = c2 or c1
    frac = min(max(frac, 0.0), 1.0)
    halves = round(frac * width * 2)
    full, half = divmod(halves, 2)
    for i in range(full):
        t.append("━", style=mix(c1, c2, i / max(width - 1, 1)))
    if half:
        t.append("╸", style=mix(c1, c2, full / max(width - 1, 1)))
    t.append("━" * (width - full - half), style=TRACK)
    return t


def sparkline(values, width: int, c1: str, c2: str) -> Text:
    vals = list(values)[-width:]
    vals = [0.0] * (width - len(vals)) + vals
    top = max(vals) or 1.0
    t = Text(no_wrap=True)
    for v in vals:
        k = max(1, min(8, int(v / top * 8 + 0.5))) if v > 0 else 0
        t.append(SPARK[k] if k else "▁", style=mix(c1, c2, k / 8) if k else TRACK)
    return t


def area_chart(values, width: int, height: int, c_low: str, c_high: str) -> tuple[list[Text], float]:
    """多行面积图，1/8 格精度；颜色随高度从 c_low 渐变到 c_high。"""
    vals = list(values)[-width:]
    vals = [0.0] * (width - len(vals)) + vals
    top = max(vals) or 1.0
    levels = [v / top * height * 8 if v > 0 else 0 for v in vals]
    rows = []
    for r in range(height, 0, -1):
        color = mix(c_low, c_high, (r - 1) / max(height - 1, 1))
        row = Text(no_wrap=True)
        base = (r - 1) * 8
        for lv in levels:
            k = lv - base
            if k >= 8:
                row.append("█", style=color)
            elif k > 0:
                row.append(SPARK[max(1, int(k + 0.5))], style=color)
            elif r == 1:
                row.append("▁", style=TRACK)
            else:
                row.append(" ")
        rows.append(row)
    return rows, top


def T(*parts: tuple[str, str] | Text | str) -> Text:
    """拼一行不换行的富文本：(文字, 样式) / Text / 纯文字。"""
    t = Text(no_wrap=True, overflow="ellipsis")
    for p in parts:
        if isinstance(p, Text):
            t.append_text(p)
        elif isinstance(p, str):
            t.append(p)
        else:
            t.append(p[0], style=p[1])
    return t


def chip(text: str, fg: str = FG, bg: str = CHIP) -> Text:
    # 样式加在片段上而不是整个 Text，表格列变宽时背景色不会涂到填充区
    return Text(no_wrap=True).append(f" {text} ", style=f"{fg} on {bg}")


# ---------------------------------------------------------------- HTTP
class Api:
    """一个长连接（keep-alive），这样“在线客户端”里能准确排除面板自己。"""

    def __init__(self, host: str, port: int, api_key: str | None) -> None:
        self.host, self.port = host, port
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.conn: http.client.HTTPConnection | None = None
        self.local_port: int | None = None

    def get(self, path: str, timeout: float = 3) -> tuple[int, bytes]:
        for attempt in (0, 1):
            try:
                # 服务断开后 http.client 会把 sock 置空但保留连接对象，这时也要重连
                if self.conn is None or self.conn.sock is None:
                    self.close()
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
                    self.conn.connect()
                    self.local_port = self.conn.sock.getsockname()[1]
                self.conn.sock.settimeout(timeout)
                self.conn.request("GET", path, headers=self.headers)
                r = self.conn.getresponse()
                return r.status, r.read()
            except (OSError, http.client.HTTPException):
                self.close()
                if attempt:
                    raise
        raise OSError("unreachable")

    def json(self, path: str, timeout: float = 3):
        status, body = self.get(path, timeout)
        if status != 200:
            raise RuntimeError(f"{path} → HTTP {status}")
        return json.loads(body)

    def close(self) -> None:
        if self.conn:
            self.conn.close()
        self.conn, self.local_port = None, None


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        name, _, value = ln.rpartition(" ")
        name = name.split("{")[0].removeprefix("llamacpp:")
        try:
            out[name] = out.get(name, 0.0) + float(value) if "{" in ln else float(value)
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------- 后台采集：显卡 / 进程 / 连接
class Hardware(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.gpus: list[dict] = []
        self.spill: dict | None = None
        self.pid: int | None = None
        self.stop = threading.Event()

    def run(self) -> None:
        last_spill = 0.0
        while not self.stop.is_set():
            self.gpus = query_gpus()
            if WINDOWS and self.pid and time.monotonic() - last_spill > 5:
                last_spill = time.monotonic()
                self.spill = process_spill(self.pid)
            self.stop.wait(2)


def query_gpus() -> list[dict]:
    fields = "index,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5,
                             creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []

    def num(x: str) -> float | None:
        try:
            return float(x)
        except ValueError:
            return None

    gpus = []
    for ln in out.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) != 8:
            continue
        idx, name, util, used, total, pwr, plim, temp = parts
        gpus.append({"index": idx, "name": name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""),
                     "util": num(util), "used": num(used), "total": num(total), "power": num(pwr),
                     "plimit": num(plim), "temp": num(temp)})
    return gpus


def process_spill(pid: int) -> dict | None:
    """Windows WDDM 每进程显存计数器（和 run.py 的溢出判断一致）。"""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from run import windows_process_memory
        return windows_process_memory(pid)
    except Exception:
        return None


def find_server(port: int) -> psutil.Process | None:
    for c in psutil.net_connections(kind="tcp"):
        if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid:
            try:
                return psutil.Process(c.pid)
            except psutil.Error:
                return None
    return None


def is_loopback(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip.split("%")[0]).is_loopback
    except ValueError:
        return False


_proc_names: dict[int, str] = {}


def proc_name(pid: int | None) -> str:
    if not pid:
        return "?"
    if pid not in _proc_names:
        try:
            _proc_names[pid] = psutil.Process(pid).name().removesuffix(".exe")
        except psutil.Error:
            _proc_names[pid] = f"pid {pid}"
    return _proc_names[pid]


def clients(port: int, server_pid: int | None, own_port: int | None) -> dict[tuple[str, str], int]:
    """连到服务端口的 ESTABLISHED 连接，按（来源 IP，本机进程名）分组。"""
    conns = psutil.net_connections(kind="tcp")
    by_local = {(c.laddr.ip, c.laddr.port): c.pid for c in conns if c.laddr}
    groups: dict[tuple[str, str], int] = {}
    for c in conns:
        if (c.status != psutil.CONN_ESTABLISHED or not c.laddr or not c.raddr or c.laddr.port != port
                or (server_pid and c.pid != server_pid)):
            continue
        ip, rport = c.raddr.ip, c.raddr.port
        if own_port and rport == own_port and is_loopback(ip):
            continue
        local = is_loopback(ip)
        key = ("local" if local else ip.removeprefix("::ffff:"), proc_name(by_local.get((ip, rport))) if local else "")
        groups[key] = groups.get(key, 0) + 1
    return groups


def launch_flags(proc: psutil.Process | None) -> dict[str, str]:
    """从 llama-server 命令行取 props 里没有的配置（KV 类型、MTP、ubatch、分卡）。"""
    if proc is None:
        return {}
    try:
        args = proc.cmdline()
    except psutil.Error:
        return {}
    flags: dict[str, str] = {}
    for i, a in enumerate(args):
        if a.startswith("-"):
            flags[a] = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("-") else ""
    return flags


# ---------------------------------------------------------------- 状态
@dataclass
class SlotTrack:
    task: int | None = None
    started: float = 0.0
    last_decoded: int = 0
    first_processed: int = 0
    last_t: float = 0.0
    rate: float = 0.0
    prefill_rate: float = 0.0
    prompt: int = 0
    cached: int = 0


@dataclass
class Done:
    at: float
    slot: int
    task: int | None
    prompt: int
    cached: int
    gen: int
    secs: float


@dataclass
class State:
    online: bool = False
    loading: bool = False
    error: str = ""
    props: dict = field(default_factory=dict)
    slots: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    metrics_ok: bool = True
    groups: dict = field(default_factory=dict)
    first_seen: dict = field(default_factory=dict)
    tracks: dict = field(default_factory=dict)
    done: deque = field(default_factory=lambda: deque(maxlen=60))
    gen_hist: deque = field(default_factory=lambda: deque(maxlen=400))
    pf_hist: deque = field(default_factory=lambda: deque(maxlen=400))
    live_gen: float = 0.0
    live_prefill: float = 0.0
    peak_gen: float = 0.0
    poll_ms: float = 0.0
    proc: psutil.Process | None = None
    flags: dict = field(default_factory=dict)
    peak_clients: int = 0


class Collector:
    def __init__(self, api: Api, port: int) -> None:
        self.api, self.port = api, port
        self.s = State()
        self.hw = Hardware()
        self.props_at = 0.0

    def poll(self) -> None:
        s, now = self.s, time.monotonic()
        t0 = time.perf_counter()
        try:
            if now - self.props_at > 15 or not s.props:
                s.props = self.api.json("/props")
                self.props_at = now
            slots = self.api.json("/slots")
            s.online, s.error = True, ""
        except Exception as exc:   # 服务没起来 / 正在加载
            s.online = False
            s.loading = False
            try:   # 加载模型期间 /health 返回 503
                s.loading = self.api.get("/health", 2)[0] == 503
            except Exception:
                pass
            s.error = ("loading model…" if s.loading else
                       "connection refused" if isinstance(exc, ConnectionRefusedError) else str(exc))
            s.slots, s.live_gen, s.live_prefill = [], 0.0, 0.0
            s.gen_hist.append(0.0)
            s.pf_hist.append(0.0)
            return
        try:
            status, body = self.api.get("/metrics")
            s.metrics_ok = status == 200
            if s.metrics_ok:
                s.metrics = parse_metrics(body.decode("utf-8", "replace"))
        except Exception:
            s.metrics_ok = False
        s.poll_ms = (time.perf_counter() - t0) * 1000
        self.track(slots, now)
        s.slots = slots
        if s.proc is None or not s.proc.is_running():
            s.proc = find_server(self.port)
            s.flags = launch_flags(s.proc)
            self.hw.pid = s.proc.pid if s.proc else None
            if s.proc:
                try:
                    s.proc.cpu_percent(None)
                except psutil.Error:
                    pass
        s.groups = clients(self.port, s.proc.pid if s.proc else None, self.api.local_port)
        for key in list(s.first_seen):
            if key not in s.groups:
                del s.first_seen[key]
        for key in s.groups:
            s.first_seen.setdefault(key, time.time())
        s.peak_clients = max(s.peak_clients, len(s.groups))

    def track(self, slots: list, now: float) -> None:
        s, total, prefill = self.s, 0.0, 0.0
        for slot in slots:
            sid = slot.get("id", 0)
            tr: SlotTrack = s.tracks.setdefault(sid, SlotTrack())
            busy = slot.get("is_processing", False)
            task = slot.get("id_task")
            decoded = (slot.get("next_token") or [{}])[0].get("n_decoded", 0) if busy else 0
            ctx_used = slot.get("n_prompt_tokens", 0)
            if tr.task is not None and (not busy or task != tr.task):   # 上一个请求结束
                gen = max(tr.last_decoded, ctx_used - tr.prompt) if task == tr.task else tr.last_decoded
                s.done.appendleft(Done(time.time(), sid, tr.task, tr.prompt, tr.cached, gen, now - tr.started))
                tr.task = None
            processed = slot.get("n_prompt_tokens_processed", 0)
            if busy:
                if tr.task is None:
                    # 从当前进度开始算，面板中途启动时不会把已生成的 token 当成一秒内生成的
                    tr.task, tr.started, tr.last_decoded, tr.last_t = task, now, decoded, now
                    tr.rate = tr.prefill_rate = 0.0
                    tr.first_processed = processed
                cached = slot.get("n_prompt_tokens_cache", 0)
                # n_prompt_tokens = 槽位里现有的 token（预填充时是整个 prompt，生成时是 prompt + 已生成）
                tr.prompt = processed + cached if decoded else max(ctx_used, processed + cached)
                tr.cached = cached
                dt = now - tr.last_t
                if dt > 0.2:
                    inst = max(decoded - tr.last_decoded, 0) / dt
                    tr.rate = inst if tr.rate == 0 else 0.5 * tr.rate + 0.5 * inst
                    # 预填充按块推进，逐秒增量会在 0 和峰值之间跳；用本次请求的平均速度
                    span = now - tr.started
                    tr.prefill_rate = (max(processed - tr.first_processed, 0) / span
                                       if decoded == 0 and span > 0.5 else 0.0)
                    tr.last_decoded, tr.last_t = decoded, now
                total += tr.rate if decoded else 0.0
                prefill += tr.prefill_rate
            else:
                tr.rate = tr.prefill_rate = 0.0
        s.live_gen, s.live_prefill = total, prefill
        s.peak_gen = max(s.peak_gen, total)
        s.gen_hist.append(total)
        s.pf_hist.append(prefill)


# ---------------------------------------------------------------- 渲染
def card(label: str, *rows: Text, accent: str = BORDER) -> Panel:
    body = [T((label, f"bold {DIM}"))] + [r for r in rows]
    for r in body:
        r.no_wrap, r.overflow = True, "ellipsis"
    return Panel(Group(*body), box=box.ROUNDED, border_style=accent, padding=(0, 1))


def frame(body, title: str, right: Text | None = None) -> Panel:
    return Panel(body, title=T((f" {title} ", f"bold {MUTED}")), title_align="left",
                 subtitle=right, subtitle_align="right", box=box.ROUNDED, border_style=BORDER, padding=(0, 1))


def header(s: State, addr: str) -> Table:
    p = s.props
    left = T((" ▍", BLUE), ("llama", f"bold {FG}"), ("·server  ", MUTED))
    left.append_text(chip("● LIVE", "#1a1b26", GREEN) if s.online else
                     chip("◐ LOADING", "#1a1b26", AMBER) if s.loading else chip("● DOWN", "#1a1b26", RED))
    model = p.get("model_alias") or Path(p.get("model_path", "")).stem or "—"
    left.append(f"  {model}", style=f"bold {FG}")
    if p.get("model_ftype"):
        left.append(f"  {p['model_ftype']}", style=MAGENTA)
    if p.get("build_info"):
        left.append(f"  {p['build_info']}", style=DIM)
    right = T((addr, MUTED))
    if s.proc:
        try:
            right.append(f"   ↑ {duration(time.time() - s.proc.create_time())}", style=MUTED)
        except psutil.Error:
            pass
    right.append(f"   {datetime.now():%H:%M:%S} ", style=FG)
    g = Table.grid(expand=True)
    g.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    g.add_column(justify="right", no_wrap=True)
    g.add_row(left, right)
    return g


def chips(s: State) -> Text:
    p, f = s.props, s.flags
    gen = p.get("default_generation_settings", {})
    params = gen.get("params", {})
    n_ctx, n_slots = gen.get("n_ctx"), p.get("total_slots")
    out = T(" ")
    if not gen:   # 还没连上过服务
        return out.append("·", style=DIM)
    items = [chip(f"{ctx_size(n_ctx)} ctx", CYAN)]
    if n_slots:
        items.append(chip(f"{n_slots}× slot", CYAN))
    if "--kv-unified" in f or "-kvu" in f:
        items.append(chip("unified kv", MUTED))
    if f.get("-ctk") or f.get("--cache-type-k"):
        items.append(chip(f.get("-ctk") or f["--cache-type-k"], MUTED))
    if f.get("--spec-type"):
        kind = "DFlash" if "dflash" in f["--spec-type"] else "MTP" if "mtp" in f["--spec-type"] else f["--spec-type"]
        items.append(chip(f"{kind} ×{f.get('--spec-draft-n-max', '?')}", MAGENTA))
    mods = p.get("modalities", {})
    for k in ("vision", "video", "audio"):
        if mods.get(k):
            items.append(chip(k, TEAL))
    npred = params.get("n_predict", -1)
    items.append(chip("max ∞" if npred in (-1, None) else f"max {human(npred)}", MUTED))
    items.append(chip(f"T {params.get('temperature', 0):g}  p {params.get('top_p', 0):.2f}  k {params.get('top_k', 0)}",
                      MUTED))
    if f.get("--tensor-split"):
        items.append(chip(f"split {f['--tensor-split']}", MUTED))
    for i, c in enumerate(items):
        if i:
            out.append(" ")
        out.append_text(c)
    return out


def kpi_row(s: State, width: int) -> Table:
    m, p = s.metrics, s.props
    n_slots = p.get("total_slots") or len(s.slots)
    busy = sum(1 for x in s.slots if x.get("is_processing"))
    n_ctx = p.get("default_generation_settings", {}).get("n_ctx") or 0
    unified = "--kv-unified" in s.flags or "-kvu" in s.flags
    in_ctx = sum(x.get("n_prompt_tokens", 0) for x in s.slots)
    pool = n_ctx if unified else n_ctx * max(n_slots, 1)
    conns = sum(s.groups.values())
    has_m = s.metrics_ok and bool(m)
    inner = max(width // 6 - 5, 8)

    # CLIENTS：每个连接一个点
    dots = T(("●" * min(conns, inner), CYAN), ("○" * max(0, min(s.peak_clients, inner) - conns), DIM)) if conns \
        else T(("○", DIM))
    c1 = card("CLIENTS", T((f"{len(s.groups)}", f"bold {CYAN}"), (f"  {conns} conn", MUTED)), dots)

    # REQUESTS：■ 处理中  □ 排队
    run = int(m.get("requests_processing", busy)) if has_m else busy
    wait = int(m.get("requests_deferred", 0)) if has_m else 0
    blocks = T(("■ " * run, GREEN), ("□ " * min(wait, inner // 2), AMBER)) if run or wait else T(("·", DIM))
    c2 = card("REQUESTS", T((f"{run}", f"bold {GREEN if run else FG}"), ("  ▸ ", DIM),
                            (f"{wait}", f"bold {AMBER if wait else DIM}")), blocks)

    # KV CACHE：热度渐变条
    frac = in_ctx / pool if pool else 0
    c3 = card("KV CACHE", T((f"{frac:.0%}", f"bold {heat(frac)}"), (f"  {human(in_ctx)} / {ctx_size(pool)}", MUTED)),
              gbar(frac, inner, GREEN, heat(max(frac, 0.01))))

    c4 = card("DECODE  tok/s", T((f"{s.live_gen:.1f}", f"bold {GREEN if s.live_gen else FG}"),
                                 (f"  ▲ {s.peak_gen:.0f}", DIM)), sparkline(s.gen_hist, inner, TEAL, GREEN))

    if has_m:
        ptot, psec = m.get("prompt_tokens_total", 0), m.get("prompt_seconds_total", 0)
        avg_pp = ptot / psec if psec else 0
        pf = s.live_prefill or avg_pp
        c5 = card("PREFILL  tok/s", T((f"{pf:.0f}", f"bold {AMBER if s.live_prefill else FG}"),
                                      ("  avg" if not s.live_prefill else "", DIM)),
                  sparkline(s.pf_hist, inner, ORANGE, AMBER))
        drafts, acc = m.get("spec_decode_num_draft_tokens_total", 0), m.get("spec_decode_num_accepted_tokens_total", 0)
        steps = m.get("spec_decode_num_drafts_total", 0)
        rate = acc / drafts if drafts else 0
        c6 = card("MTP ACCEPT", T((f"{rate:.0%}" if drafts else "—", f"bold {MAGENTA}"),
                                  (f"  {1 + acc / steps:.2f} tok/step" if steps else "", MUTED)),
                  gbar(rate if drafts else None, inner, BLUE, MAGENTA))
    else:
        c5 = card("PREFILL  tok/s", T((f"{s.live_prefill:.0f}", f"bold {FG}")), sparkline(s.pf_hist, inner, ORANGE, AMBER))
        c6 = card("MTP ACCEPT", T(("—", f"bold {DIM}")),
                  T(("needs --metrics", AMBER)) if s.online else T(("·", DIM)))
    row = Table.grid(expand=True, padding=(0, 1))
    for _ in range(6):
        row.add_column(ratio=1)
    row.add_row(c1, c2, c3, c4, c5, c6)
    return row


def slots_panel(s: State, width: int) -> Panel:
    # 不撑满：除两根进度条外各列宽度固定（约 73 格），进度条吃掉剩余宽度
    g = Table.grid(padding=(0, 2))
    bw = max(8, (width - 4 - 76) // 2)
    g.add_column(no_wrap=True)                 # #id
    g.add_column(no_wrap=True)                 # 状态
    g.add_column(no_wrap=True)                 # ctx 条
    g.add_column(no_wrap=True)                 # in/out 条
    g.add_column(no_wrap=True, justify="right")  # 缓存命中
    g.add_column(no_wrap=True, justify="right")  # 速度
    g.add_column(no_wrap=True, justify="right")  # 耗时
    now = time.monotonic()
    for slot in s.slots:
        sid = slot.get("id", 0)
        tr: SlotTrack = s.tracks.get(sid, SlotTrack())
        busy = slot.get("is_processing", False)
        n_ctx = slot.get("n_ctx") or 1
        used = slot.get("n_prompt_tokens", 0)
        decoded = (slot.get("next_token") or [{}])[0].get("n_decoded", 0) if busy else 0
        params = slot.get("params") or {}
        cf = used / n_ctx
        if busy and decoded == 0:
            state = chip("PREFILL", "#1a1b26", AMBER)
        elif busy:
            state = chip(" DECODE", "#1a1b26", GREEN)
        else:
            state = chip("   IDLE", DIM, CHIP)
        ctx = T(gbar(cf, bw, CYAN if busy else DIM, BLUE if busy else DIM),
                (f" {human(used):>6}", FG if busy else DIM), (f"/{ctx_size(n_ctx)}", DIM))
        if busy:
            cache = slot.get("n_prompt_tokens_cache", 0)
            if decoded == 0:
                proc = slot.get("n_prompt_tokens_processed", 0)
                todo = max(used - cache, proc, 1)   # 预填充时 n_prompt_tokens 是整个 prompt 的长度
                io = T(("↓ ", AMBER), gbar(proc / todo, bw, ORANGE, AMBER),
                       (f" {human(proc):>6}", FG), (f"/{human(todo)}", DIM))
                speed = T((f"{tr.prefill_rate:.0f}", f"bold {AMBER}"), (" t/s", DIM))
            else:
                npred = params.get("n_predict", -1)
                lim = npred if npred and npred > 0 else None
                io = T(("↑ ", GREEN), gbar(decoded / lim if lim else None, bw, TEAL, GREEN),
                       (f" {human(decoded):>6}", FG), (f"/{human(lim) if lim else '∞'}", DIM))
                speed = T((f"{tr.rate:.1f}", f"bold {GREEN}" if tr.rate else MUTED), (" t/s", DIM))
            hit = cache / tr.prompt if tr.prompt else 0
            hit_t = T(("↻ ", DIM), (f"{hit:.0%}", TEAL if hit >= 0.5 else MUTED))
            el = T((duration(now - tr.started) if tr.started else "", MUTED))
        else:
            io = T(("  ", ""), gbar(None, bw, DIM), ("      ", ""), (" " * 5, ""))
            speed, el = T(("·", DIM)), T("")
            hit_t = T(("↻ ", DIM), (human(used) if used else "·", DIM))
        g.add_row(T((f"#{sid}", DIM)), state, ctx, io, hit_t, speed, el)
    if not s.slots:
        g.add_row(T(("·", DIM)), chip("LOADING", "#1a1b26", AMBER) if s.loading else chip("OFFLINE", "#1a1b26", RED),
                  T((s.error or "waiting…", AMBER if s.loading else RED)), "", "", "", "")
    busy = sum(1 for x in s.slots if x.get("is_processing"))
    return frame(g, "SLOTS", T((f" {busy}/{len(s.slots)} busy ", DIM)))


def chart_panel(s: State, width: int, height: int) -> Panel:
    w = max(width - 4 - 6, 10)
    rows, top = area_chart(s.gen_hist, w, max(height, 1), "#2d5a3d", GREEN)
    body = []
    for i, r in enumerate(rows):
        label = f"{top:>4.0f} " if i == 0 else "   0 " if i == len(rows) - 1 else "     "
        body.append(T((label, DIM), ("┤" if i in (0, len(rows) - 1) else "│", TRACK), r))
    vals = [v for v in s.gen_hist if v > 0]
    avg = sum(vals) / len(vals) if vals else 0
    sub = T((" now ", DIM), (f"{s.live_gen:.1f}", f"bold {GREEN}"), ("  avg ", DIM), (f"{avg:.1f}", FG),
            ("  peak ", DIM), (f"{s.peak_gen:.1f}", FG), (f"  {w}s ", DIM))
    return frame(Group(*body), "DECODE  tok/s", sub)


def recent_panel(s: State, rows: int) -> Panel:
    g = Table.grid(padding=(0, 2))
    for j in ("left", "right", "right", "right", "right", "right", "right"):
        g.add_column(justify=j, no_wrap=True)
    for d in list(s.done)[:max(rows, 1)]:
        hit = d.cached / d.prompt if d.prompt else 0
        rate = d.gen / d.secs if d.secs > 0.5 else 0
        g.add_row(T((datetime.fromtimestamp(d.at).strftime("%H:%M:%S"), DIM)), T((f"#{d.slot}", DIM)),
                  T(("↓ ", AMBER), (human(d.prompt), FG)), T(("↻ ", DIM), (f"{hit:.0%}", TEAL if hit >= .5 else MUTED)),
                  T(("↑ ", GREEN), (human(d.gen), FG)), T((f"{d.secs:.1f}s", MUTED)),
                  T((f"{rate:.1f}", GREEN if rate else DIM), (" t/s", DIM)))
    if not s.done:
        g.add_row(T(("·", DIM)), "", "", "", "", "", "")
    m = s.metrics
    sub = T((" Σ ", DIM), ("↓ ", AMBER), (human(m.get("prompt_tokens_total", 0)), FG),
            ("  ↻ ", DIM), (human(m.get("prompt_tokens_cached_total", 0)), FG),
            ("  ↑ ", GREEN), (human(m.get("tokens_predicted_total", 0)), FG),
            ("  max ", DIM), (human(m.get("n_tokens_max", 0)), FG), (" ", "")) if m else None
    return frame(g, "RECENT", sub)


def clients_panel(s: State, rows: int) -> Panel:
    g = Table.grid(expand=True, padding=(0, 2))
    g.add_column(no_wrap=True)
    g.add_column(no_wrap=True, ratio=1, overflow="ellipsis")
    g.add_column(no_wrap=True, justify="right")
    g.add_column(no_wrap=True, justify="right")
    items = sorted(s.groups.items(), key=lambda kv: -kv[1])
    shown = items if len(items) <= rows else items[:max(rows - 1, 1)]
    for (src, who), n in shown:
        since = s.first_seen.get((src, who))
        g.add_row(T(("● ", CYAN if src == "local" else MAGENTA), (src, FG)), T((who, MUTED)),
                  T(("×", DIM), (str(n), FG)), T((duration(time.time() - since) if since else "", DIM)))
    if len(shown) < len(items):
        g.add_row(T((f"+{len(items) - len(shown)}", DIM)), "", "", "")
    if not items:
        g.add_row(T(("○ ", DIM), ("none", DIM)), "", "", "")
    return frame(g, "CLIENTS", T((f" peak {s.peak_clients} ", DIM)))


def gpu_panel(s: State, hw: Hardware, width: int) -> Panel:
    bw = max(6, (width - 4 - 34) // 2)
    g = Table.grid(expand=True, padding=(0, 1))
    g.add_column(no_wrap=True)
    g.add_column(no_wrap=True)
    g.add_column(no_wrap=True)
    g.add_column(no_wrap=True, justify="right")
    for gpu in hw.gpus:
        util = (gpu["util"] or 0) / 100
        mem = (gpu["used"] or 0) / (gpu["total"] or 1)
        temp = gpu["temp"] or 0
        pw = gpu["power"] or 0
        g.add_row(T((gpu["name"], f"bold {FG}")),
                  T(gbar(util, bw, TEAL, GREEN), (f" {util:>4.0%}", MUTED)),
                  T(gbar(mem, bw, BLUE, heat(mem) if mem > .85 else MAGENTA),
                    (f" {(gpu['used'] or 0) / 1024:>4.1f}", FG), (f"/{(gpu['total'] or 0) / 1024:.0f}G", DIM)),
                  T((f"{temp:.0f}°", RED if temp >= 83 else AMBER if temp >= 75 else MUTED),
                    (f" {pw:>3.0f}W", MUTED)))
    if not hw.gpus:
        g.add_row(T(("·", DIM)), "", "", "")
    body = [g]
    if s.proc:
        info = T(("pid ", DIM), (str(s.proc.pid), MUTED))
        try:
            info.append(f"   ram {s.proc.memory_info().rss / 2**30:.1f}G", style=MUTED)
            info.append(f"   cpu {s.proc.cpu_percent(None):.0f}%", style=MUTED)
        except psutil.Error:
            pass
        if hw.spill:
            sh = hw.spill.get("shared_mib", 0)
            info.append("   ")
            info.append_text(chip("⚠ VRAM SPILL", "#1a1b26", RED) if sh > 1024 else T(("✓ ", GREEN), ("vram ok", MUTED)))
        body.append(info)
    return frame(Group(*body), "GPU", T((" core · vram · temp ", DIM)))


def footer(s: State, interval: float) -> Text:
    t = T(" ", chip("q", FG, BORDER), (" quit", DIM), (f"   {interval:g}s", DIM))
    if s.online:
        t.append(f"   api {s.poll_ms:.0f}ms", style=DIM)
    if s.online and not s.metrics_ok:
        t.append("   ⚠ start llama-server with --metrics", style=AMBER)
    if not s.online and s.error:
        t.append(f"   ⚠ {s.error}", style=RED)
    return t


def render(c: Collector, addr: str, interval: float, width: int, height: int) -> Layout:
    s = c.s
    slots_h = max(len(s.slots), 1) + 2
    kpi_h = 5
    root = Layout()
    root.split_column(Layout(name="head", size=1), Layout(name="chips", size=1), Layout(name="kpi", size=kpi_h),
                      Layout(name="slots", size=slots_h), Layout(name="bottom"), Layout(name="foot", size=1))
    root["head"].update(header(s, addr))
    root["chips"].update(chips(s))
    root["kpi"].update(kpi_row(s, width))
    root["slots"].update(slots_panel(s, width))
    root["foot"].update(footer(s, interval))

    bottom_h = max(height - 3 - kpi_h - slots_h, 8)
    left_w = width * 3 // 5
    right_w = width - left_w
    bottom = root["bottom"]
    bottom.split_row(Layout(name="left", ratio=3), Layout(name="right", ratio=2))

    # 左：吞吐曲线占满；右：GPU（固定）→ CLIENTS（按人数）→ RECENT（剩余）
    bottom["left"].update(chart_panel(s, left_w, bottom_h - 2))
    gpu_h = max(len(c.hw.gpus), 1) + 2 + (1 if s.proc else 0)
    clients_h = min(max(len(s.groups), 1) + 2, max((bottom_h - gpu_h) // 3, 3))
    right = bottom["right"]
    right.split_column(Layout(name="gpu", size=gpu_h), Layout(name="clients", size=clients_h), Layout(name="recent"))
    right["gpu"].update(gpu_panel(s, c.hw, right_w))
    right["clients"].update(clients_panel(s, clients_h - 2))
    right["recent"].update(recent_panel(s, max(bottom_h - gpu_h - clients_h - 2, 1)))
    return root


# ---------------------------------------------------------------- main
def key_pressed() -> str:
    if WINDOWS:
        import msvcrt
        if msvcrt.kbhit():
            return msvcrt.getwch().lower()
    return ""


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9080)
    ap.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"))
    ap.add_argument("-n", "--interval", type=float, default=1.0, help="刷新间隔（秒）")
    ap.add_argument("--svg", metavar="FILE", help="渲染一帧到 SVG 后退出")
    ap.add_argument("--size", default="170x46", help="--svg 的终端尺寸，列x行")
    args = ap.parse_args()

    api = Api(args.host, args.port, args.api_key)
    c = Collector(api, args.port)
    c.hw.start()
    addr = f"{args.host}:{args.port}"

    if args.svg:
        w, h = (int(x) for x in args.size.lower().split("x"))
        for _ in range(3):
            c.poll()
            time.sleep(args.interval)
        deadline = time.monotonic() + 8
        while not c.hw.gpus and time.monotonic() < deadline:
            time.sleep(0.2)
        if WINDOWS and c.s.proc:
            c.hw.spill = process_spill(c.s.proc.pid)
        c.poll()
        con = Console(record=True, width=w, height=h, force_terminal=True, color_system="truecolor",
                      file=open(os.devnull, "w", encoding="utf-8"))
        con.print(render(c, addr, args.interval, w, h), height=h)
        con.save_svg(args.svg, title=f"llama-monitor  {addr}")
        print(args.svg)
        return 0

    console = Console()
    if WINDOWS:
        os.system("")
    console.set_window_title(f"llama-monitor {addr}")
    try:
        with Live(console=console, screen=True, auto_refresh=False, redirect_stderr=False) as live:
            while True:
                t0 = time.monotonic()
                try:   # 采集或渲染出错时把错误显示在面板上，不退出
                    c.poll()
                    w, h = console.size
                    view = render(c, addr, args.interval, w, h)
                except Exception as exc:
                    import traceback
                    view = Panel(Text(traceback.format_exc(), style=RED), title=f"monitor error: {exc!r}",
                                 border_style=RED)
                live.update(view, refresh=True)
                while time.monotonic() - t0 < args.interval:
                    if key_pressed() in ("q", "\x1b"):
                        return 0
                    time.sleep(0.05)
    except KeyboardInterrupt:
        return 0
    finally:
        c.hw.stop.set()
        api.close()


if __name__ == "__main__":
    raise SystemExit(main())
