"""模型表：每个模型一项（权重文件、下载源、显存估算参数、预设）。加模型 / 改预设只改这里。

预设名全局唯一，命令行直接用：python run.py run ink-3090
"""
from __future__ import annotations

from dataclasses import dataclass, field

K = 1024


@dataclass(frozen=True)
class File:
    name: str        # 文件名，放在 models/<Family.dir>/ 下
    repo: str        # Hugging Face 仓库
    rev: str         # 固定版本（commit）
    size: int        # 字节
    sha256: str
    label: str = ""  # 菜单里的说明


@dataclass(frozen=True)
class Preset:
    """一个配置：用哪几张卡、多长上下文、开哪些功能。"""
    family: str            # FAMILIES 的 key
    gpu: str               # "3090"、"5080"，或双卡 "3090+5080"（顺序即分层顺序，最后一张卡放输出层和 MTP）
    quant: str             # Family.quants 的 key
    ctx: int
    kv: str
    vision: bool
    mtp: bool
    min_tg: float          # bench：短上下文 decode 下限，低于此值判定为异常（多半是溢出）
    min_tg_full: float     # bench：填到约 90% 上下文时的 decode 下限
    note: str              # 用途
    tested: str = ""       # 实测记录；空 = 未实测，只有估算
    split: str = ""        # 双卡：-ts 的层数，顺序同 gpu，加起来等于 Family.layers
    vision_gpu: int = 0    # 双卡：视觉投影放在 gpu 里的第几张卡
    ubatch: int = 0        # -ub；0 = llama.cpp 默认 512。计算缓冲随 上下文 × ubatch 增长
    slots: int = 1         # 并发槽位；>1 时所有槽位共用一个 KV 池，单个请求仍可用满整个上下文
    yarn: float = 0        # >1：用 YaRN 把原生上下文扩展这么多倍
    draft_kv: str = ""     # MTP 草稿上下文的 KV 类型；"" = f16
    draft_ubatch: int = 0  # MTP 草稿上下文的 ubatch
    draft_n: int = 2       # MTP 每次最多草拟几个 token
    comfyui: bool = False  # agent 模式：llama-server 只用本配置的卡，其余显卡留给 ComfyUI（Windows）
    no_pp: bool = False    # 双卡关掉流水线并行：它把计算缓冲复制 4 份，Inkling 1M 时单卡就要 17 GB
    lora: float = 0        # >0：叠加 Family.lora，强度（--lora-scaled）；0 = 不加载


@dataclass(frozen=True)
class Family:
    title: str
    dir: str                   # models/ 下的子目录
    alias: str                 # llama-server --alias
    quants: dict[str, File]
    mmproj: File
    kv_layers: tuple[int, ...]  # 每层有几份全注意力 KV（0 = 线性注意力 / 滑窗层）；长度 = 分层用的总层数
    kv_elems: int              # 一份全注意力 KV 每 token 的元素数（K+V）
    native_ctx: int
    max_ctx: int               # > native_ctx 时超出部分用 YaRN
    sampling: tuple[str, ...]
    think: tuple[dict, dict]   # bench 用的 chat_template_kwargs：(开思考, 关思考)
    video: bool
    draft_kv_elems: int = 0    # MTP 草稿层每 token 的 KV 元素数
    swa_elems: int = 0         # 所有滑窗层合计每 token 的 KV 元素数
    swa_window: int = 0
    lora: File | None = None   # 破甲 LoRA：启动时叠在任意权重上（Preset.lora 给强度）
    compute: tuple[float, float] = (3.2, 4.8)
    weight_slots: int = 0      # 前多少个槽位带权重（0 = 全部）；循环模型后面的槽位共用前面的权重
    min_build: int = 0         # 最低 llama.cpp build 号   # 计算缓冲 = 200 + 上下文K × (a + b × ubatch/512) MiB
    presets: dict[str, Preset] = field(default_factory=dict)

    @property
    def layers(self) -> int:
        return len(self.kv_layers)


# ---------------------------------------------------------------- Qwen3.8-27B（只留 huihui 破甲版）

HUIHUI = ("huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF", "c4b90228246aef7ecc6cb2be9d80575a911a0f3a")
QWEN = Family(
    title="Qwen3.8-27B 破甲（huihui）",
    dir="Qwen3.8-27B",
    alias="Qwen3.8-27B",
    quants={
        "Q4_K_XL": File("Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf", *HUIHUI, 17378626464,
                        "ebbc66b45cf36bf47dc052d560337ff047a8b4eef851c8919d83d623703b6aa4", "4 bit UD-Q4_K_XL"),
        "IQ3_XXS": File("Huihui-Qwen3.8-27B-abliterated-UD-IQ3_XXS.gguf", *HUIHUI, 11021122464,
                        "e86259c841888b06fd84750963a0263947c9aae3c3029b52cbb3faa34a554827", "3 bit UD-IQ3_XXS"),
    },
    # 破甲版只改了第 17～52 层，视觉没动，用 unsloth 原版的 mmproj
    mmproj=File("mmproj-BF16.gguf", "unsloth/Qwen3.8-27B-GGUF", "4ca720788d1e01f1bff70c033e0d0028fd02e502",
                931146432, "83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53"),
    # 64 层主干每 4 层一层全注意力（16 层 × 4 KV 头 × 256 维），其余是 DeltaNet；第 65 层是 MTP
    kv_layers=tuple(1 if i % 4 == 3 else 0 for i in range(64)) + (0,),
    kv_elems=2 * 4 * 256,
    draft_kv_elems=2 * 4 * 256,
    native_ctx=256 * K,
    max_ctx=512 * K,
    sampling=("--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"),
    think=({"enable_thinking": True}, {"enable_thinking": False}),
    video=True,
)
QWEN.presets.update({
    "dual-full": Preset("qwen", "3090+5080", "Q4_K_XL", 256 * K, "q4_0", True, True, 35, 15,
                        "双卡全能（原生上限）", "PASS 2026-11-15（原版 Q4_K_XL，b12407）",
                        split="52,13", ubatch=256, slots=2, draft_kv="q4_0", draft_ubatch=64),
    "dual-512k": Preset("qwen", "3090+5080", "Q4_K_XL", 512 * K, "q4_0", True, False, 20, 5,
                        "双卡超长（4 bit 装不下 MTP）", "47 万 token 取回 4/4（原版 Q4_K_XL）",
                        split="50,15", ubatch=128, yarn=2),
    "dual-512k-mtp": Preset("qwen", "3090+5080", "IQ3_XXS", 512 * K, "q4_0", True, True, 20, 5,
                            "双卡超长 + MTP（仅 3 bit）", split="50,15", ubatch=128, yarn=2,
                            draft_kv="q4_0", draft_ubatch=64),
    "dual-x4": Preset("qwen", "3090+5080", "Q4_K_XL", 128 * K, "q4_0", True, True, 35, 15,
                      "双卡 4 路并发（多 agent）", split="52,13", ubatch=256, slots=4,
                      draft_kv="q4_0", draft_ubatch=64),
    "3090-daily": Preset("qwen", "3090", "Q4_K_XL", 32 * K, "q4_0", True, True, 35, 25, "3090 日常"),
    "3090-long": Preset("qwen", "3090", "Q4_K_XL", 128 * K, "q4_0", False, True, 35, 15, "3090 长文（纯文字）"),
    "3090-256k": Preset("qwen", "3090", "IQ3_XXS", 256 * K, "q4_0", True, True, 35, 10,
                        "3090 单卡满上下文（仅 3 bit）", ubatch=256, draft_kv="q4_0", draft_ubatch=64),
    # 3090 独占跑满 256K，5080 整张留给 ComfyUI；2 路共用 KV 池，辅助请求不冲掉主对话的提示缓存
    "agent": Preset("qwen", "3090", "IQ3_XXS", 256 * K, "q4_0", True, True, 30, 10,
                    "agent：3090 跑 LLM + 5080 跑 ComfyUI", ubatch=256, slots=2,
                    draft_kv="q4_0", draft_ubatch=64, comfyui=True),
    "5080-daily": Preset("qwen", "5080", "IQ3_XXS", 64 * K, "q4_0", True, True, 45, 30,
                         "5080 日常", "32K 时 PASS；64K 只测过加载",
                         ubatch=256, draft_kv="q4_0", draft_ubatch=64),
    "5080-long": Preset("qwen", "5080", "IQ3_XXS", 100 * K, "q4_0", False, True, 45, 20,
                        "5080 长文（128K + MTP 会溢出）", "PASS 2026-10-29（原版 IQ3_XXS）"),
    "5080-128k": Preset("qwen", "5080", "IQ3_XXS", 128 * K, "q4_0", False, False, 30, 15,
                        "5080 长文 128K（无 MTP，纯文字）", ubatch=256),
})


# ---------------------------------------------------------------- Inkling 2 Mini

GGML_ORG = ("ggml-org/Inkling-2-Mini-GGUF", "0bdc580634ceac4c4d921f452777bf44228de9af")
UNSLOTH_INK = ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1")
INK = Family(
    title="Inkling 2 Mini 破甲（AtomicChat LoRA）",
    dir="Inkling-2-Mini",
    alias="Inkling-2-Mini",
    quants={
        # 原版 checkpoint 的专家权重本来就是 NVFP4，这个文件原样保留，其余 Q8_0；KLD 和 Q8_0 一样
        "NVFP4": File("Inkling-2-Mini-NVFP4.gguf", *GGML_ORG, 17627963488,
                      "d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37", "ggml-org NVFP4（原版权重）"),
        # 5080 单卡装不下 NVFP4，只能 3 bit
        "UD-IQ3_XXS": File("Inkling-2-Mini-UD-IQ3_XXS.gguf", *UNSLOTH_INK, 11663310784,
                           "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657", "unsloth 3 bit UD-IQ3_XXS"),
    },
    mmproj=File("mmproj-Inkling-2-Mini-BF16.gguf", *GGML_ORG, 641805984,
                "e914997fe07fb2066bfdce855ec7275c15bc2b624e5423149f1027839593d9cb"),
    # llama.cpp 把循环展开成 48 个槽位（src/models/inkling2-loop.cpp）：0～23 是物理层，24～35、36～47 是
    # 第 6～17 层的第 2、3 遍（共用权重，各有 KV）。执行顺序 0-5 → 6-17 → 24-35 → 36-47 → 18-23 → 输出。
    # 全注意力槽位 5、11、17、23、29、35、41、47，其余是 1024 窗口的滑窗。-ts 按 48 槽位 + 输出层切。
    kv_layers=tuple(1 if i % 6 == 5 else 0 for i in range(48)),
    weight_slots=24,
    compute=(1.8, 11.2),       # 实测：1M / -ub 128 每张卡 4.9 GB，768K 3.7 GB，512K / -ub 256 4.0 GB
    min_build=12611,           # inkling2_loop 架构
    kv_elems=2 * 8 * 128,
    # AtomicChat 破甲 LoRA：rank-1，把每层自己的"拒答方向"从 49 处写入残差流的权重里投影掉。
    # 叠在原版权重上，所以 3090 / 双卡照样用 NVFP4。强度 1.25 拒得更少，但 MMLU 掉得更多（1.0 时 -1.5 分）。
    lora=File("Inkling-2-Mini-Uncensored-LoRA.gguf", "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
              "08c8d66f208fc48bb0d801cd5374e38fc691cfd3", 43805184,
              "42914b85c874e7fe249e93f0ac6e8abf08dc0bdf32aa1ec46c72714e64808f12", "AtomicChat 破甲 LoRA"),
    swa_elems=40 * 2 * 8 * 128,   # 20 层滑窗 + 循环里 10 层再跑 2 遍
    swa_window=1024,
    native_ctx=1024 * K,
    max_ctx=1024 * K,
    sampling=("--temp", "1.0", "--top-p", "1.0", "--top-k", "50", "--min-p", "0"),   # GGUF 里的官方默认
    think=({"reasoning_effort": "high"}, {"reasoning_effort": "none"}),
    video=False,
)
# 双卡布局按网络结构定：5080 在前，只放槽位 0～5（物理层 0～5 + 1 份 KV + 视觉）；3090 放整个循环、18～23 层和输出层。
# 每个 token 只跨卡一次，也不用跨卡搬权重。切在循环中间（如 3090 在前）时，5080 上的第 3 遍要每次从 3090 搬权重，
# 实测 1M 3 bit 从 44.7 掉到 31 tok/s。-ot 让 llama.cpp 关掉流水线并行，否则计算缓冲要复制 4 份。
# 余量：每张卡至少留 2 GB。
INK.presets.update({
    "ink-dual-512k": Preset("ink", "5080+3090", "NVFP4", 512 * K, "q4_0", True, False, 30, 10,
                            "双卡 512K（原版权重）", split="6,43", vision_gpu=0, ubatch=128, lora=1.0, no_pp=True),
    "ink-dual-1m-iq3": Preset("ink", "5080+3090", "UD-IQ3_XXS", 1024 * K, "q4_0", True, False, 30, 5,
                              "双卡 1M（3 bit）", "加载 + 短请求 44.7 tok/s，3090 21.8 GB",
                              split="6,43", vision_gpu=0, ubatch=128, lora=1.0, no_pp=True),
    "ink-3090": Preset("ink", "3090", "NVFP4", 192 * K, "q8_0", True, False, 30, 10,
                       "3090 单卡（原版权重）", ubatch=256, lora=1.0),
    "ink-5080": Preset("ink", "5080", "UD-IQ3_XXS", 64 * K, "q4_0", True, False, 40, 20,
                       "5080 单卡（3 bit）", ubatch=256, lora=1.0),
})


FAMILIES = {"qwen": QWEN, "ink": INK}
PRESETS = {name: p for f in FAMILIES.values() for name, p in f.presets.items()}
