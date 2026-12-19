# 本机 llama-server 启动 / 实测（Qwen3.8 破甲、Inkling 2 Mini）

不依赖第三方包。Windows 和 Linux 共用同一个目录：模型、预设、`runs/` 通用，`run.py` 按平台自动挑 llama.cpp。

```
llama-server/
├─ run.py           启动 / 实测 / 菜单（核心）
├─ models.py        模型表：权重文件、下载源、显存估算参数、预设 —— 加模型、改预设只改这里
├─ download.py      按 models.py 下载并校验
├─ start.sh         Linux 入口（= python3 run.py run）
├─ START.cmd        Windows 入口
├─ tools/           build_llamacpp.sh、install_power_limit.sh、monitor.py、MONITOR.cmd
├─ models/          Qwen3.8-27B/、Inkling-2-Mini/
├─ runs/            bench 结果、日志、上次的选择
└─ llamacpp/        llama.cpp 各版本，每个版本一个子目录
```

```bash
./start.sh                          # 菜单（Windows 双击 START.cmd）
./start.sh ink-3090                 # 直接启动预设（默认监听 0.0.0.0:9080）
./start.sh dual-full -q IQ3_XXS     # 换权重（-q 只能选同一模型的权重）
python3 run.py list                 # 显卡、各预设现在能不能启动、预计显存
python3 run.py bench ink-3090       # 实测速度、长上下文取回、图像 / 思考 / 工具调用，判 PASS / FAIL
python3 download.py ink             # 下载一个模型的全部文件（qwen / ink），--verify 只校验
```

**菜单两步**（↑↓ 选择，Esc 返回，q 退出）：

1. **选模型**：显示已下载的权重和现在能启动的预设数。
2. **选预设**：每行显示权重、功能和预计显存（双卡依次是 3090 + 5080）。**回车直接启动**，按 **e** 调参：
   权重、上下文、KV 类型、视觉、MTP（仅 Qwen）、并发路数、ubatch、双卡分层、监听地址、端口。
   估算装不下的预设也能选，会先确认。

上次的选择记在 `runs/last-choice.json`，下次光标停在那里。想要新的常用配置，直接在 `models.py` 里加一个 `Preset`。

**状态面板**：服务启动后另开一个终端运行 `python3 tools/monitor.py`（Windows：`tools\MONITOR.cmd`），
需要 `pip install rich psutil`。

## 原则：全部放显存，溢出到内存时警告

1. 固定 `-ngl all --fit off`：不会把层放到 CPU 上。
2. 启动前按卡估算显存（权重 + KV + 视觉 + 计算缓冲），空闲显存不够就拒绝启动（`-f` 或菜单里确认后可强制）。
3. 运行中只警告，不结束进程：Windows 下每 5 秒读 `GPU Process Memory\Shared Usage`，超过 1024 MiB 或比加载时
   涨 256 MiB 就警告；解码速度低于预设的 `min_tg_full` 也警告（最多每分钟一次）。
4. `bench` 另有速度门槛，低于预设下限或检测到溢出就判 FAIL。

Linux 驱动没有 sysmem fallback，显存不够时分配直接失败、llama-server 退出。脚本会清掉
`GGML_CUDA_ENABLE_UNIFIED_MEMORY`（唯一能让 CUDA 用到内存的开关）。

**显存估算**（`run.py` 的 `estimate_mib`）：按 Qwen3.8 在 b12407 上的加载日志拟合。各层权重平均分到各层，
KV 按 `models.py` 里每层的全注意力份数（`kv_layers`）算到它所在的卡上，每张卡一份计算缓冲 + 约 700 MiB 固定开销，
最后一张卡另放输出层和 MTP。Inkling 的计算缓冲系数暂时沿用 Qwen 的，实测后再校准。

## Inkling 2 Mini

| 预设 | 显卡 | 权重 | 上下文 / KV | 解码（加 LoRA） | 整卡显存 |
|---|---|---|---|---|---|
| `ink-5080` | 5080 | UD-IQ3_XXS | 64K / q4_0 | 70.0 tok/s | 14.0 GB（含桌面） |
| `ink-3090` | 3090 | NVFP4 | 192K / q8_0 | 41.9 tok/s | 21.4 GB |
| `ink-dual-512k` | 5080 + 3090 | NVFP4 | 512K / q4_0 | 43.5 tok/s | 8.7 + 19.3 GB |
| `ink-dual-1m-iq3` | 5080 + 3090 | UD-IQ3_XXS | 1M / q4_0 | 44.8 tok/s | 10.6 + 21.3 GB |

2026-12-02 用 `python3 run.py check` 实测（加载 + 一条短请求，b12926，Linux）。每张卡至少留 2 GB 余量，没压到极限。
不叠 LoRA 时 5080 解码约 104 tok/s（LoRA 是推理时叠加的，慢约三分之一）。NVFP4 跑 1M 装不下（3090 差约 2.5 GB）。
三个预设都默认叠加 **AtomicChat 破甲 LoRA**（`--lora-scaled ...:1.0`），菜单里按 e 可以调强度或关掉。
需要 llama.cpp **b12611 以上**（架构 `inkling2_loop`），版本不够时 `run.py` 会直接提示。
**Windows 下现有的 b10797、b12475 都不支持**，要下载 b12611 以上的 Windows CUDA 版 zip 放进 `llamacpp\`。

**双卡布局按网络结构定**：llama.cpp 把循环展开成 48 个槽位（`src/models/inkling2-loop.cpp`），0～23 是物理层，
24～47 是第 6～17 层的第 2、3 遍（共用权重，各有 KV）。执行顺序是 0-5 → 6-17 → 24-35 → 36-47 → 18-23 → 输出。
`-ts` 按槽位编号连续切分，所以：
- **5080 在前，只放槽位 0～5**（物理层 0～5、1 份 KV、视觉），3090 放整个循环、18～23 层和输出层（`--device CUDA0,CUDA1 -ts 6,43`）。
  每个 token 只跨卡一次，不用跨卡搬权重。
- 反过来 3090 在前时，切点落在循环第 3 遍上，5080 每算一个 token 都要通过 USB4 从 3090 搬权重。实测 1M 3 bit 从 44.7 降到 31 tok/s。
- 加 `-ot token_embd.weight=CPU`（本来就在 CPU，等于不改放置），让 llama.cpp 关掉流水线并行。
  否则计算缓冲要复制 4 份，1M 时单卡就要 17 GB。

**模型**：24 层循环 MoE（128 专家 × 8 激活），第 6～17 层每个 token 跑 3 遍，每遍有自己的 KV。
全注意力在第 5、11、17、23 层（折算 8 份），其余是 1024 窗口的滑窗层。每 token KV 只有 Qwen3.8 的一半：
q8_0 时 1M 约 17 GiB，q4_0 约 9 GiB。没有 MTP，不能用 YaRN（不用 RoPE），原生 1M。
思考深度用 `reasoning_effort`（`none` / `minimal` / `low` / `medium` / `high` 默认 / `xhigh` / `max`），
放在请求的 `chat_template_kwargs` 里。只支持图像，不支持视频和音频。中文输出质量官方说偏弱。

**权重为什么这么选**（2026-12-02）：

| 来源 | 文件 | 大小 | KLD（对 BF16） | 用于 |
|---|---|---|---|---|
| ggml-org（llama.cpp 团队）| `Inkling-2-Mini-NVFP4.gguf` | 17.6 GB | 0.0029，首 token 97.6% 一致 | 3090、双卡 |
| unsloth | `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.7 GB | 0.0269（对 UD-Q8_K_XL） | 5080 单卡 |
| ggml-org | `mmproj-Inkling-2-Mini-BF16.gguf` | 0.64 GB | | 视觉 |

原版 checkpoint 第 0～19 层的专家本来就是 NVFP4，官方 NVFP4 版原样保留，其余权重 Q8_0，所以和 Q8_0（27.8 GB，
KLD 0.0030）一样好、小 10 GB。同样 17.6 GB 的 IQ4_NL（0.0095）和 unsloth UD-Q4_K_XL（0.0107）都更差。
3090 没有 FP4 硬件，走 Ampere 的 NVFP4 MMQ 路径，能跑但没有 5080 快。
Thinking Machines 自己不发 GGUF，模型卡里推荐的就是这两家：ggml-org（llama.cpp 团队，固定版本 `0bdc5806`）和 unsloth（固定版本 `8078d149`）。

**破甲：AtomicChat LoRA**（`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`，固定版本 `08c8d66f`，40 MB）。
找出每层的"拒答方向"（有害、无害提示平均激活之差，英文和俄文，开、关思考都采），用 rank-1 LoRA 把它从 49 处写入
残差流的权重里投影掉（24 层注意力输出、24 层路由专家输出、token embedding）。它是叠加在权重上的，所以底模仍用 NVFP4。
AtomicChat 自己的测试（BF16 加 LoRA）：拒答率从 89～100% 降到 0（开思考也是 0），XSTest 误拒从 4% 降到 0，
工具调用和长上下文找信息不变，MMLU 从 80.65% 降到 79.15%。
nokeep 的横评里，它的"有用回答"约 52～56%（其余是绕弯或打折扣的回答），离原版最近（KLD 0.0078）。
只测了英文和俄文；叠在 NVFP4 或 UD-IQ3_XXS 上的效果没人测过。

**为什么选它**（2026-12-02 调查）：AtomicChat 评测最完整，主动公开了没达标的项，HF 下载量和点赞数都是第一（190 万、1000+）。
huihui 晚发布 11 天，而且没有评测。nokeep Unbound v3.1 更"敢答"（有用回答约 86%），也治了死循环，
但它是微调，离原版更远（KLD 0.054，MMLU −2.2），而且没有 NVFP4 版本。

## Qwen3.8-27B（只留 huihui 破甲版）

| 预设 | 默认权重 | 上下文 | 功能 | 说明 |
|---|---|---|---|---|
| `dual-full` | Q4_K_XL | 256K | 图文/视频 · MTP · 2 路 | 双卡全能，已实测（原版） |
| `dual-512k` | Q4_K_XL | 512K（YaRN ×2） | 图文/视频 · 无 MTP | 4 bit 时装不下 MTP |
| `dual-512k-mtp` | IQ3_XXS | 512K（YaRN ×2） | 图文/视频 · MTP | 未实测 |
| `dual-x4` | Q4_K_XL | 128K（4 路共用） | 图文/视频 · MTP · 4 路 | 未实测 |
| `3090-daily` | Q4_K_XL | 32K | 图文/视频 · MTP | |
| `3090-long` | Q4_K_XL | 128K | 纯文字 · MTP | |
| `3090-256k` | IQ3_XXS | 256K | 图文/视频 · MTP | 未实测 |
| `agent` | IQ3_XXS | 256K · 2 路 | 图文/视频 · MTP | 3090 跑 LLM，5080 留给 ComfyUI（Windows） |
| `5080-daily` | IQ3_XXS | 64K | 图文/视频 · MTP | 32K 时 PASS，64K 只测过加载 |
| `5080-long` | IQ3_XXS | 100K | 纯文字 · MTP | 已实测（原版） |
| `5080-128k` | IQ3_XXS | 128K | 纯文字 · 无 MTP | |

权重来自 huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF（固定版本 `c4b90228`）：`UD-Q4_K_XL`（17.4 GB）、`UD-IQ3_XXS`（11.0 GB）。
它们由 unsloth 同名量化改出（只改第 17～52 层），MTP 层和视觉逐张量相同，所以 MTP 照常能用，视觉用 unsloth 原版的
`mmproj-BF16.gguf`。下面的实测数据大多是用原版权重测的，破甲版还没跑过 bench。

### 实测记录

| 配置 | 模型 | 上下文 / KV | 视觉 | MTP | 短上下文 pp / tg | 填到 90% 时 pp / tg | 状态 |
|---|---|---|---|---|---|---|---|
| `dual-full` | UD-Q4_K_XL | 256K / q4_0 | 图像 + 视频 | n=2 | 700 / 75.0 | 599 / 29.6 | PASS 2026-11-15 b12407，3090 限 262 W（当时是 q8_0，改 q4_0 后未复测） |
| `dual-512k` | UD-Q4_K_XL | 512K（YaRN ×2）/ q4_0 | 图像 + 视频 | 无 | — | 313 / 10.0 | 47 万 token 取回 4/4，2026-11-15；未跑完整 bench |
| `5080-daily` | UD-IQ3_XXS | 32K / q4_0 | 是 | n=2 | 1025 / 94.8 | 1619 / 77.6 | PASS 2026-10-17（当时是 q8_0，改 q4_0 后未复测） |
| `5080-long` | UD-IQ3_XXS | 100K / q4_0 | 否 | n=2 | 1109 / 98.9 | 1322 / 60.0 | PASS 2026-10-17 |
| `5080-daily` Linux | UD-IQ3_XXS | 32K / q4_0 | 是 | n=2 | 1216 / 109.4 | 1964 / 95.9 | PASS 2026-10-29 b11982（当时是 q8_0，改 q4_0 后未复测） |
| `5080-long` Linux | UD-IQ3_XXS | 100K / q4_0 | 否 | n=2 | 1236 / 99.6 | 1449 / 65.7 | PASS 2026-10-29 b11982 |
| `3090-daily` | UD-Q4_K_XL | 32K / q4_0 | 是 | n=2 | — | — | 未复测 |
| `3090-long` | UD-Q4_K_XL | 128K / q4_0 | 否 | n=2 | — | — | 未复测 |

单位为 tok/s。MTP 接受率 0.68～0.81。90% 填充时首 token 等待：32K 约 18 秒，100K 约 70 秒，
256K 约 6.5 分钟，512K 约 25 分钟。

### 双卡（3090 在 USB4 扩展坞 + 5080）

`dual-full` 是两张卡都在时的默认预设，覆盖模型的全部原生能力：262,144 上下文（官方原生上限）、
图像、视频（需要系统里有 ffmpeg）、思考、工具调用、MTP。实测（Linux、b12407、3090 限 262 W）：

| 测试 | 提示 | 预填 | 解码 | 首 token |
|---|---|---|---|---|
| 短上下文 | 538 token | 700 tok/s | 75.0 tok/s | 0.8 秒 |
| 填到 50% | 131K token | 824 tok/s | 36.9 tok/s | 159 秒 |
| 填到 90% | 236K token | 599 tok/s | 29.6 tok/s | 394 秒 |

- 分层：3090 放 52 层 + 视觉投影，5080 放 13 层 + 输出层 + MTP 头和草稿上下文（`-ts 52,13`，layer 模式）。
- 显存：进程合计 32.5 GiB（3090 22.8 GiB，5080 约 9.7 GiB），预估 32.6 GiB。5080 上桌面占 4.7 GiB 时两张卡各剩约 1.8 GiB。
- 2 个并发槽位共用一个 KV 池（`-np 2 --kv-unified`）：单个请求仍可用满 256K；两个短请求同时跑时
  合计约 88 tok/s（单路 59，旧参数下测的）。4 个槽位 + MTP 会把 3090 撑爆，所以定为 2。
- `-ub 256`：计算缓冲随 上下文 × ubatch 增长，256 比默认 512 每张卡省 0.6 GiB，预填速度不变；128 会慢 14%。
- MTP 草稿上下文另有一份和主上下文一样大的计算缓冲，用 `--spec-draft-n-ubatch 64` 和 q4_0 草稿 KV 压小，
  接受率和速度不变。这个参数 b10797 没有，双卡预设需要较新的 llama.cpp。
- 3090 限到 262 W 后，短上下文解码比 350 W 时慢约 10～25%。

`dual-512k` 用官方推荐的 YaRN（factor 2）把上下文扩到 524,288。实测 470,192 token 的提示里藏的 4 条信息
全部取回，但平均预填只有 313 tok/s（首 token 25 分钟），解码 10 tok/s。MTP 装不下所以关掉，KV 降为 q4_0。
YaRN 是静态缩放，官方说明会略微影响短文本，所以只在确实需要超过 256K 时用它。

**预填越来越慢是正常的**：每个新 token 要和前面所有 token 做注意力，耗时随长度线性增长
（512K 实测：6 万处 951 tok/s，24 万处 351，46 万处 183）。这不是溢出到内存，显存占用全程不变。

**1M 装不下**：官方原生是 262,144，1M 靠 YaRN（factor 4）扩展。即使用最省的组合（IQ3_XXS、KV q4_0、
`-ub 128`、不带视觉和 MTP），也要约 37.7 GiB：KV 17.6 + 权重 9.7 + 两张卡各约 4.9 的计算缓冲。
两张卡合计 39.9 GiB，桌面占掉 4～5 GiB 后只剩约 35.6 GiB。

**USB4 链路不是瓶颈**：扩展坞（ADT-Link UT4G）协商 40 Gb/s，实测主机到 3090 为 3.8 GB/s（已到 USB4 上限），
5080 是 33 GB/s。推理时 3090 的 PCIe 流量只有 10～90 MB/s，链路只影响加载时间（约 6 秒）。

**没有采用的方案**：
- tensor 分卡模式（两卡并行计算）：不带 MTP 时只比 layer 快 18%（46 对 39 tok/s），上游标为实验性，
  且和 MTP 一起用有未修复的整机卡死问题（llama.cpp issue #28252）。row 模式 CUDA 不支持。
- 两张卡各跑一个实例：5080 上桌面占约 5 GiB 时，IQ3_XXS 连 16K 都加载不了。

**3090 功率上限**：`run.py` 在 Linux 上要求 3090 的上限不超过默认值的 75%，否则拒绝启动。
`sudo tools/install_power_limit.sh` 安装一个系统服务，开机和扩展坞重新插上后自动设为 262 W（`remove` 参数卸载）。

3090 的两个预设是根据旧实测（UD-Q4_K_XL 4bit 结果）挑出来的：
同样是 128K q4_0 + MTP，全部在显存时，124K 输入下 prefill 约 650、decode 30～37；
一旦接近 24G 上限，decode 就掉到 10 以下。旧测试都同时加载了视觉模型，
所以 `3090-long` 改成纯文字，省出约 0.9 GiB 当余量。
第一次在 3090 上请先跑 `python run.py bench 3090-daily` 和 `3090-long`。

已删除的方案：256K（各种组合 decode 2～3 tok/s，已溢出）、128K × 2 路、
128K q8_0 + MTP、任何 `-ngl auto` / `--fit on` / CPU 视觉方案。

### 5080 单卡：64K 日常、128K 无 MTP（2026-11-29，b12407，IQ3_XXS）

加载日志里的显存组成（单位 MiB）：权重 9685（token_embd 398 留在内存映射里），DeltaNet 状态 150（开 MTP 时 449），
CUDA 上下文约 300，KV q4_0 每 K 上下文 18，`-ub 256` 计算缓冲约 50 + 4.5 × 上下文K。跑请求时进程还会再涨约 300。

- `5080-daily` 64K：带视觉和 MTP，加 `-ub 256`、草稿 KV q4_0、`--spec-draft-n-ubatch 64` 后加载完进程 13794，
  整卡 15267/16303（桌面占 1.5 GiB），和旧的 32K 默认参数运行峰值（13826）差不多。
- `5080-128k`：关掉 MTP 和视觉。加载完进程 13072，跑请求时 13356，整卡峰值 14891。短上下文 pp 1448 / tg 64.4 tok/s
  （没有 MTP，所以解码比 `5080-long` 慢约 35%）。没跑完整 bench。
- **256K 装不下**：KV 4608 + 权重 9685 + 状态 150 + CUDA 上下文 300 = 14743，正好等于桌面占用后剩下的空闲显存，
  计算缓冲已经没地方放。llama.cpp 的 KV 最小只有 q4_0，所以要把显示器接到核显才有可能。

## 换 llama.cpp 版本

Linux：`tools/build_llamacpp.sh`（最新 release tag）或 `tools/build_llamacpp.sh b12926`。源码在 `~/Software/llama.cpp`，
只编 sm_86（3090）和 sm_120a（5080），输出目录自带 cudart / cublas。需要 `cuda-toolkit-13-4 cmake ninja-build`。

Windows：把 CUDA 版 zip 解压到 `llamacpp\` 下带 `b<build 号>` 的新子目录（cudart 单独的 zip 解压到同一目录）。

默认用本平台 build 号最大的版本，`--llama <目录名>` 指定旧版。换版本后先跑一遍 `bench`，结果 json 里会记下版本。

## 显存不够时

桌面程序（浏览器、微信等）也占显存，5080 上常见 1.5～3 GB。先关掉这些程序，或者把显示器接到主板核显上。
