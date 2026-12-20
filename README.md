
```
llama-server/
├─ run.py           启动 / 实测 / 菜单（核心）
├─ models.py        模型表：权重文件、下载源、显存估算参数、预设 —— 加模型、改预设只改这里
├─ download.py      按 models.py 下载并校验
├─ start.sh         Linux 入口（= python3 run.py run）
├─ START.cmd        Windows 入口
├─ tools/           build_llamacpp.sh、install_power_limit.sh、monitor.py、MONITOR.cmd
├─ models/          Muse-Glimmer-1.5-30B/
├─ runs/            bench 结果、日志、上次的选择
└─ llamacpp/        llama.cpp 各版本，每个版本一个子目录
```

```bash
./start.sh                          # 菜单（Windows 双击 START.cmd）
./start.sh muse-dual                # 直接启动预设（默认监听 0.0.0.0:9080）
./start.sh muse-5080 -q IQ3_S       # 换权重（-q 只能选同一模型的权重）
python3 run.py list                 # 显卡、各预设现在能不能启动、预计显存
python3 run.py bench muse-5080      # 实测速度、长上下文取回、图像 / 思考 / 工具调用 / 拒答，判 PASS / FAIL
python3 download.py muse            # 下载全部文件；muse:IQ4_XS muse:drafter 只下指定的；--verify 只校验
```

**菜单两步**（↑↓ 选择，Esc 返回，q 退出）：

1. **选模型**：显示已下载的权重和现在能启动的预设数。
2. **选预设**：每行显示权重、功能和预计显存（双卡依次是 3090 + 5080）。**回车直接启动**，按 **e** 调参：
   权重、上下文、KV 类型、视觉、草稿数、并发路数、ubatch、双卡分层、监听地址、端口。
   估算装不下的预设也能选，会先确认。

上次的选择记在 `runs/last-choice.json`，下次光标停在那里。想要新的常用配置，直接在 `models.py` 里加一个 `Preset`。

**状态面板**：服务启动后另开一个终端运行 `python3 tools/monitor.py`（Windows：`tools\MONITOR.cmd`），
需要 `pip install rich psutil`。

## 原则：全部放显存，溢出到内存时警告

1. 固定 `-ngl all --fit off`：不会把层放到 CPU 上。
2. 启动前按卡估算显存（权重 + KV + 视觉 + 草稿模型 + 计算缓冲），空闲显存不够就拒绝启动（`-f` 或菜单里确认后可强制）。
3. 溢出只从解码速度判断，运行中只警告，不结束进程：解码低于预设的 `min_tg_full` 就警告（最多每分钟一次）。
   不看 `GPU Process Memory\Shared Usage`：CUDA 的锁页主机缓冲也算在里面，随上下文增长（800K 时约 1.9 GiB），会误报。
4. `bench` 的速度门槛：短上下文低于 `min_tg`、填到 90% 低于 `min_tg_full` 就判 FAIL。

Linux 驱动没有 sysmem fallback，显存不够时分配直接失败、llama-server 退出。脚本会清掉
`GGML_CUDA_ENABLE_UNIFIED_MEMORY`（唯一能让 CUDA 用到内存的开关）。

**显存估算**（`run.py` 的 `estimate_mib`）：系数是按 Qwen3.8 在 b12407 上的加载日志拟合的，Muse 还没校准，明显偏高
（`muse-dual` 800K 估 3090 24.4 GiB，实测 22.0）。要准确数字用 llama.cpp 自带的 `llama-fit-params -fitp on`
空跑（不算视觉投影和草稿模型），或直接启动看。
各层权重平均分到各层，KV 按 `models.py` 里每层的全注意力份数（`kv_layers`）算到它所在的卡上，
每张卡一份计算缓冲 + 约 700 MiB 固定开销，最后一张卡另放输出层，草稿模型放在 `draft_gpu` 指定的卡上。

## Muse Glimmer 1.5 30B（AtomicChat 破甲版）

| 预设 | 显卡 | 权重 | 上下文 | DFlash 草稿 | 视觉 |
|---|---|---|---|---|---|
| `muse-5080` | 5080 | IQ4_XS | 32K | — | — |
| `muse-5080-q3` | 5080 | IQ3_S | 32K | ✓ | — |
| `muse-dual` | 3090 + 5080 | IQ4_XS | 800K，6 路 | ✓ | ✓ |

需要 llama.cpp b13494 以上。`muse-5080` 要求桌面不占 5080（显示器接核显）。默认 6 路并发，共用一个 KV 池（`--kv-unified`），
单个请求仍可用满整个上下文；每多一路只多一份 2048 窗口的滑窗 KV（约 40 MiB）。

**实测**（`muse-dual`，`bench`，b13504，3090 限 262 W）：

| 提示 | 预填 | 解码 | 首字 | 草稿接受率 | 显存 3090 + 5080（含桌面） |
|---|---|---|---|---|---|
| 512 | 529 tok/s | 143 tok/s | 1.0 s | 33% | 22.0 + 12.5 GiB |
| 400K | 716 tok/s | 34.8 tok/s | 9.5 分钟 | 12% | 22.0 + 13.9 GiB |
| 720K | 490 tok/s | 33.3 tok/s | 25 分钟 | 19% | 22.0 + 14.5 GiB |

图像 / 视频 / 思考 / 工具 ✓，拒答 0/10。5080 上的显存随上下文增长，720K 时只剩约 1.5 GiB，桌面程序多了可能溢出。
长上下文取回：上面这轮用 `/completion` 测，方法有误（没有对话模板，模型把指令当成续写，短上下文也取不回），
已改为走对话模板；新方法在 8K / 64K 取回 ✓，400K / 720K 没有重测。`muse-5080` / `muse-5080-q3` 未测。

**并发**（`muse-dual` 6 路服务，每个请求 512 token 提示 + 512 token 生成，各跑两轮）：

| 同时请求 | 每路解码 | 解码合计 | 总吞吐（含预填） | 草稿接受率 |
|---|---|---|---|---|
| 1 | 198～200 tok/s | 199 tok/s | — | 43% |
| 3 | 83～121 tok/s | 312～337 tok/s | 208～262 tok/s | 23～44% |

解码速度跟草稿接受率走，内容不同差别很大（上表的技术文章 43%，bench 的短测试 33% 时 142 tok/s）。

**双卡分层 `40,12`**：3090 放 40 层 + 视觉，5080 放 12 层 + 输出层 + 草稿模型，给桌面留空间。
1M 时 3090 上视觉的计算缓冲（1.4 GiB）分配失败，所以上下文定在 800K。

**模型**：稠密 52 层，13 层全注意力 + 39 层 2048 窗口滑窗，KV q8_0 每 token 约 7 KB，原生 1M。
图像、视频输入。思考深度 `reasoning_effort`：`low` / `medium` / `high` / `xhigh`（默认）。

**选择**：
- 破甲用 AtomicChat：只有它有 3～8 bit 全套 GGUF，点赞最多。它的自测说明不了效果，用 `bench` 的拒答测试验证。
  备选：OpenUncensored（评测最好，只有 BF16）、satellitedown（改动最轻，没有 3 bit）。
- IQ4_XS：KL 0.032，和 Q4_K_M 一样，但小 1.6 GB，进显卡 13.5 GiB，5080 放得下。
- IQ3_S：3 bit 里最好（KL 0.063，Q3_K_M 是 0.077）。
- 草稿模型用 unsloth 的 Q4_K_M：各精度接受率都约 24%，unsloth 实测过的版本里最小。
- 破甲权重是 AtomicChat 用自己的 imatrix 量化的，不是基于 unsloth；视觉投影和 unsloth 的是同一个文件。
- `--spec-type draft-dflash`：按草稿模型自动选 DFlash / DFlash-2。

### 双卡（3090 在 USB4 扩展坞 + 5080）

- USB4 不是瓶颈：推理时 3090 的 PCIe 流量只有 10～90 MB/s，链路只影响加载时间。
- 3090 功率上限 262 W（默认的 75%）。Linux 上不满足就拒绝启动，`sudo tools/install_power_limit.sh` 开机自动设置。
- `-ub 256`：计算缓冲随 上下文 × ubatch 增长，256 比 512 省显存，预填速度不变。
- 预填随长度变慢是正常的（注意力随长度线性增长），不是溢出。
- 不用 tensor 分卡：上游标为实验性，和投机解码一起用会整机卡死（issue #28252）。

## 换 llama.cpp 版本

Linux：`tools/build_llamacpp.sh`（最新 release tag）或 `tools/build_llamacpp.sh b13504`。源码在 `~/Software/llama.cpp`，
只编 sm_86（3090）和 sm_120a（5080），输出目录自带 cudart / cublas。需要 `cuda-toolkit-13-4 cmake ninja-build`。

Windows：把 CUDA 版 zip 解压到 `llamacpp\` 下带 `b<build 号>` 的新子目录（cudart 单独的 zip 解压到同一目录）。

默认用本平台 build 号最大的版本，`--llama <目录名>` 指定旧版。换版本后先跑一遍 `bench`，结果 json 里会记下版本。

## 显存不够时

桌面程序（浏览器、微信等）也占显存，5080 上 1.5～4 GB。关掉这些程序，或者把显示器接到主板核显上。
