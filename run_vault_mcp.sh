#!/bin/bash
# OpenBot 共享 Vault 的 Hybrid RAG MCP 统一入口。
#
# 用法：
#   ./run_vault_mcp.sh                         # stdio MCP
#   ./run_vault_mcp.sh sse --host 127.0.0.1 --port 8765
#   ./run_vault_mcp.sh index                   # 增量索引
#   ./run_vault_mcp.sh check                   # 启动前检查
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
export OBSIDIAN_VAULT_PATH="${OBSIDIAN_VAULT_PATH:-/Users/scottliyq/OpenBot/Shared/openbot_space/Vault}"
export VAULT_INDEX_DB="${VAULT_INDEX_DB:-/Users/scottliyq/OpenBot/Shared/openbot_space/data/hybrid-rag/vault-index.db}"
export HF_HUB_OFFLINE=1
# FASTEMBED_CACHE_PATH 与服务端 FASTEMBED_CACHE_DIR 指向同一缓存。
export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-$HOME/.cache/fastembed}"
# 模型缓存保持默认用户目录（~/.cache），避免每次重新下载
VENV="$DIR/.venv"
PYTHON="$VENV/bin/python"
MCP="$VENV/bin/vault-mcp"
INDEXER="$VENV/bin/vault-indexer"

fail() {
  echo "vault-mcp startup check failed: $*" >&2
  exit 1
}

check_runtime() {
  [[ -x "$PYTHON" ]] || fail "missing $PYTHON; create the uv environment first"
  [[ -x "$MCP" ]] || fail "missing $MCP; install the package with the models extra"
  [[ -x "$INDEXER" ]] || fail "missing $INDEXER; install the package with the models extra"
  [[ -d "$OBSIDIAN_VAULT_PATH" ]] || fail "Vault path does not exist: $OBSIDIAN_VAULT_PATH"
  [[ -r "$OBSIDIAN_VAULT_PATH" ]] || fail "Vault path is not readable: $OBSIDIAN_VAULT_PATH"
  mkdir -p "$(dirname "$VAULT_INDEX_DB")"
  "$PYTHON" - <<'PY'
import importlib.util
import sys

required = ("fastmcp", "sqlite_vec", "sentence_transformers", "fastembed", "torch")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print("missing Python packages: " + ", ".join(missing), file=sys.stderr)
    raise SystemExit(1)
PY
}

check_models() {
  "$PYTHON" - <<'PY'
import sys

try:
    from sentence_transformers import SentenceTransformer
    SentenceTransformer("BAAI/bge-m3", local_files_only=True)
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    TextCrossEncoder("jinaai/jina-reranker-v2-base-multilingual")
except Exception as exc:
    print(f"local model cache is incomplete or cannot be loaded: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
}

check_runtime

case "${1:-stdio}" in
  check)
    check_models
    echo "vault-mcp startup checks passed" >&2
    ;;
  index)
    shift
    check_models
    exec "$INDEXER" --vault-path "$OBSIDIAN_VAULT_PATH" --db-path "$VAULT_INDEX_DB" "$@"
    ;;
  stdio)
    check_models
    exec "$MCP" "${@:2}"
    ;;
  sse|streamable-http)
    check_models
    transport="$1"
    shift
    exec "$MCP" --transport "$transport" "$@"
    ;;
  *)
    check_models
    exec "$MCP" "$@"
    ;;
esac
