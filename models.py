"""模型表：每个模型一项（权重文件、下载源、显存估算参数、预设）。加模型 / 改预设只改这里。

预设名全局唯一，命令行直接用：python run.py run muse-dual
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
    gpu: str               # "3090"、"5080"，或双卡 "3090+5080"（顺序即分层顺序，最后一张卡放输出层）
    quant: str             # Family.quants 的 key
    ctx: int
    kv: str
    vision: bool
    draft: bool            # 投机解码（Family.spec_type：DFlash 草稿模型或 MTP 头）
    min_tg: float          # bench：短上下文 decode 下限，低于此值判定为异常（多半是溢出）
    min_tg_full: float     # bench：填到约 90% 上下文时的 decode 下限
    note: str              # 用途
    tested: str = ""       # 实测记录；空 = 未实测，只有估算
    split: str = ""        # 双卡：-ts 的层数，顺序同 gpu，加起来等于 Family.layers
    vision_gpu: int = 0    # 双卡：视觉投影放在 gpu 里的第几张卡
    ubatch: int = 0        # -ub；0 = llama.cpp 默认 512。计算缓冲随 上下文 × ubatch 增长
    slots: int = 6         # 并发槽位；>1 时所有槽位共用一个 KV 池，单个请求仍可用满整个上下文
    yarn: float = 0        # >1：用 YaRN 把原生上下文扩展这么多倍
    draft_kv: str = ""     # 草稿上下文的 KV 类型；"" = f16
    draft_ubatch: int = 0  # 草稿上下文的 ubatch
    draft_n: int = 2       # 每次最多草拟几个 token
    draft_gpu: int = -1    # 双卡：草稿模型放在 gpu 里的第几张卡（-1 = 最后一张）
    comfyui: bool = False  # agent 模式：llama-server 只用本配置的卡，其余显卡留给 ComfyUI（Windows）
    no_pp: bool = False    # 双卡关掉流水线并行：它把计算缓冲复制 4 份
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
    spec_type: str = ""        # --spec-type：draft-dflash（另带草稿模型）/ draft-mtp（权重里的 MTP 头）
    drafter: File | None = None  # DFlash 草稿模型
    draft_kv_elems: int = 0    # 草稿上下文每 token 的 KV 元素数
    draft_window: int = 0      # 草稿模型全是滑窗层时的窗口（KV 和计算缓冲只按窗口算）；0 = 按上下文全长
    uncensored: bool = False   # 破甲已烤进权重：bench 的拒答测试按必须通过算
    swa_elems: int = 0         # 所有滑窗层合计每 token 的 KV 元素数
    swa_window: int = 0
    lora: File | None = None   # 破甲 LoRA：启动时叠在任意权重上（Preset.lora 给强度）
    compute: tuple[float, float] = (3.2, 4.8)   # 计算缓冲 = 200 + 上下文K × (a + b × ubatch/512) MiB
    weight_slots: int = 0      # 前多少个槽位带权重（0 = 全部）；循环模型后面的槽位共用前面的权重
    min_build: int = 0         # 最低 llama.cpp build 号
    presets: dict[str, Preset] = field(default_factory=dict)

    @property
    def layers(self) -> int:
        return len(self.kv_layers)


# ---------------------------------------------------------------- Muse Glimmer 1.5 30B（AtomicChat 破甲版）

ATOMIC = ("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "bf8fdd74c85fb5203b6e015733f1a7621be8ac7d")
UNSLOTH = ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "2f2d818a542e31d00203291df69713c8fbbf11bf")
MUSE = Family(
    title="Muse Glimmer 1.5 30B 破甲（AtomicChat）",
    dir="Muse-Glimmer-1.5-30B",
    alias="Muse-Glimmer-1.5-30B",
    quants={
        # 破甲已烤进权重（52 层注意力输出 + FFN 输出 + token embedding 上的 rank-1 拒答方向消除）。
        # 对原版 BF16 的 KL（含破甲本身，AtomicChat 实测）：IQ4_XS 0.032，IQ3_S 0.063，Q8_0 0.017。
        # 进显卡的权重（token_embd 留在内存映射里）：IQ4_XS 13.50 GiB。
        "IQ4_XS": File("Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf", *ATOMIC, 15218454048,
                       "858bb9a45458b1e81eb45352596f79bca67a1d6d27cd64717c951260ee70365d", "4 bit IQ4_XS"),
        "IQ3_S": File("Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf", *ATOMIC, 12524101920,
                      "cff7b52515d4f6bf72653587bb75cf5c678af8f3cee1f754f6d5e55d101e5fa7", "3 bit IQ3_S"),
    },
    # 视觉编码器没动，和 unsloth / ggml-org 的 BF16 投影是同一个文件（sha256 相同）
    mmproj=File("mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf", *ATOMIC, 3852786720,
                "96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057"),
    # Meta 的 DFlash-2 草稿模型（约 2.8B，5 层，一次最多草拟 15 个 token），读主模型第 2/14/26/38/50 层的隐状态（GGUF 的 dflash.target_layers）。
    # 破甲改了这些隐状态，接受率可能略低于原版（mrfakename / alesha-pro 的说法）。
    spec_type="draft-dflash",
    # unsloth 实测接受率：Q4_K_M 24.1%、Q8_0 24.5%、BF16 24.4%
    drafter=File("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", *UNSLOTH, 1883987232,
                 "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9", "DFlash-2 Q4_K_M（unsloth）"),
    # GGUF 头：5 层全是 2048 窗口的滑窗，8 个 KV 头 × 128 维，所以草稿 KV 不随上下文增长
    draft_kv_elems=5 * 2 * 8 * 128,
    draft_window=2048,
    uncensored=True,
    # 52 层，每 4 层一层全注意力（13 层），其余 39 层是 2048 窗口的滑窗；GQA 32/2，头维 128
    kv_layers=tuple(1 if i % 4 == 3 else 0 for i in range(52)),
    kv_elems=2 * 2 * 128,
    swa_elems=39 * 2 * 2 * 128,
    swa_window=2048,
    native_ctx=1024 * K,
    max_ctx=1024 * K,
    sampling=("--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--min-p", "0"),   # 官方推荐
    think=({"reasoning_effort": "high"}, {"reasoning_effort": "low"}),   # low / medium / high / xhigh（默认）
    video=True,
    min_build=13494,   # #35153：Glimmer 1.5 视觉 / 视频
)
# 双卡：3090（扩展坞上，不接显示器）在前放 40 层 + 视觉；5080 放 12 层 + 输出层 + 草稿模型，给桌面留空间。
# 1M 不行：3090 上视觉计算缓冲（1.4 GiB）分配失败。800K 实测（b13504，6 路）：3090 22.5 GiB、剩 1.8 GiB；
# 5080 12.6 GiB（含桌面约 1.9）、剩 3.4 GiB。
MUSE.presets.update({
    "muse-5080": Preset("muse", "5080", "IQ4_XS", 32 * K, "q8_0", False, False, 35, 25,
                        "5080 日用（4 bit，不带草稿；显示器要接核显）", ubatch=256),
    "muse-5080-q3": Preset("muse", "5080", "IQ3_S", 32 * K, "q8_0", False, True, 40, 25,
                           "5080 单卡（3 bit + DFlash 草稿）", ubatch=256, draft_n=15),
    "muse-dual": Preset("muse", "3090+5080", "IQ4_XS", 800 * K, "q8_0", True, True, 25, 10,
                        "双卡工作（4 bit + 视觉 + DFlash 草稿）", split="40,12", vision_gpu=0, ubatch=256,
                        draft_n=15, tested="2026-12-20 b13504：720K tg 33 tok/s，5080 剩 1.5 GiB；取回只在 8K / 64K 验证"),
})


FAMILIES = {"muse": MUSE}
PRESETS = {name: p for f in FAMILIES.values() for name, p in f.presets.items()}
