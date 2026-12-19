#!/usr/bin/env bash
# Linux 下编译 llama.cpp（CUDA），装到 llamacpp/b<build>-bin-linux-cuda-<ver>-x64/。
#
#   tools/build_llamacpp.sh            # 最新 release tag
#   tools/build_llamacpp.sh b11982     # 指定 tag
#
# 需要：cuda-toolkit-13-x、cmake、ninja-build、gcc。源码放在 $LLAMA_SRC（默认 ~/Software/llama.cpp）。
# 输出目录自带 CUDA 运行库（cudart、cublas），RPATH=$ORIGIN，不依赖 /usr/local/cuda，可整目录拷走。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${LLAMA_SRC:-$HOME/Software/llama.cpp}"
CUDA="${CUDA_HOME:-/usr/local/cuda}"
ARCHS="${CUDA_ARCHS:-86-real;120a-real}"   # 3090 = sm_86，5080 = sm_120a

[ -x "$CUDA/bin/nvcc" ] || { echo "找不到 $CUDA/bin/nvcc：sudo apt-get install cuda-toolkit-13-4" >&2; exit 1; }

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$(dirname "$SRC")"
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" fetch --tags --quiet
TAG="${1:-$(git -C "$SRC" tag --list 'b[0-9]*' --sort=-v:refname | head -1)}"
git -C "$SRC" checkout --quiet "$TAG"

CUDA_VER="$("$CUDA/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
OUT="$ROOT/llamacpp/$TAG-bin-linux-cuda-$CUDA_VER-x64"
BUILD="$SRC/build-cuda"
echo "llama.cpp $TAG，CUDA $CUDA_VER，架构 $ARCHS -> $OUT"
# 源码目录搬过家的话，旧的 CMake 缓存不能用
if [ -f "$BUILD/CMakeCache.txt" ] && ! grep -qx "CMAKE_HOME_DIRECTORY:INTERNAL=$SRC" "$BUILD/CMakeCache.txt"; then
  rm -rf "$BUILD"
fi

cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN'
cmake --build "$BUILD" -j"$(nproc)" --target llama-server llama-bench

rm -rf "$OUT" && mkdir -p "$OUT"
cp "$BUILD"/bin/llama-server "$BUILD"/bin/llama-bench "$OUT"/
# ntfs 上不放符号链接：每个库只按 SONAME 复制一份实体文件
for f in "$BUILD"/bin/*.so*; do
  [ "$(basename "$f")" = "$(objdump -p "$f" | awk '/SONAME/ {print $2}')" ] && cp -L "$f" "$OUT"/
done
# 把用到的 CUDA 运行库按 soname 复制进来（驱动自带的 libcuda.so 不复制）
for f in "$OUT"/*; do ldd "$f" 2>/dev/null; done |
  awk -v cuda="$CUDA" '$3 ~ "^"cuda {print $1, $3}' | sort -u |
  while read -r soname path; do cp -L "$path" "$OUT/$soname"; done

if ldd "$OUT/llama-server" | grep -q 'not found'; then
  ldd "$OUT/llama-server" | grep 'not found' >&2; exit 1
fi
"$OUT/llama-server" --version
echo "完成：$OUT"
