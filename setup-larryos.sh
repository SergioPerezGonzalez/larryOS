#!/usr/bin/env bash
# =============================================================================
# setup-larryos.sh — LarryOS: stack de inferencia local (se ejecuta como USUARIO,
# no como root, DESPUÉS del primer arranque de la instalación de archinstall).
#
#   ./setup-larryos.sh [paso ...]        pasos: check build models config services hermes verify
#   ./setup-larryos.sh                   = todos, en ese orden
#   ./setup-larryos.sh upgrade           migra Qwen3.6 -> Qwen4-35B-A3B UD-IQ3_XXS (descarga, models.env, config, reinicio)
#   ./setup-larryos.sh build upgrade     igual, recompilando antes llama.cpp (p. ej. para activar oneMKL)
#
# Variables de entorno útiles (todas opcionales):
#   LARRY_HOME   raíz de datos            (def. ~/.local/share/larryos)
#   EMB_DEVICE   NPU | GPU | CPU          (def. NPU)   dispositivo de embeddings
#   SKIP_CHECKS=1  no abortar si faltan NPU/Vulkan (p. ej. al probar en otra máquina)
#   SKIP_HERMES=1  no instalar Hermes Agent
#   USE_MKL=0      compilar llama.cpp sin Intel oneMKL (def. 1: BLAS de CPU con oneMKL)
#   LLAMA_BATCH / LLAMA_UBATCH   batch lógico/físico (def. 4096/1024 = doble del valor por defecto de llama.cpp)
#   PURGE_OLD=1    en 'upgrade', borrar la carpeta del Qwen3.6 anterior tras migrar
# =============================================================================
set -Eeuo pipefail
trap 'echo "ERROR en la línea $LINENO: $BASH_COMMAND" >&2' ERR

# ---- Versiones fijadas (reproducibilidad) -----------------------------------
LLAMA_CPP_REPO="https://github.com/ggml-org/llama.cpp.git"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-cbb1c1c50bba81929387dea473873d1df87a6212}"
SQLITE_VEC_REPO="https://github.com/asg017/sqlite-vec.git"
SQLITE_VEC_REF="${SQLITE_VEC_REF:-04d28bd21773981e2d266bbf6aa4efbd011eb4f6}"   # v0.1.10-alpha.4
SQLITE_VEC_VERSION="0.1.10-alpha.4"
LLAMA_SWAP_TAG="${LLAMA_SWAP_TAG:-v275}"
HERMES_INSTALL_URL="https://hermes-agent.nousresearch.com/install.sh"

# ---- Modelos ----------------------------------------------------------------
QWEN_REPO="unsloth/Qwen4-35B-A3B-GGUF";                   QWEN_QUANT="UD-IQ3_XXS"
# Dos shards en la MISMA carpeta y sin renombrar: llama.cpp se apunta al 00001 y carga el 00002 solo.
QWEN_SHARD1="Qwen4-35B-A3B-${QWEN_QUANT}-00001-of-00002.gguf"
QWEN_SHARD2="Qwen4-35B-A3B-${QWEN_QUANT}-00002-of-00002.gguf"
QWEN_DIRNAME="qwen4-35b-a3b"; QWEN_OLD_DIRNAME="qwen3.6-35b-a3b"
RERANK_REPO="ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF";     RERANK_PATTERN="*.gguf"
GRANITE_REPO="lmstudio-community/granite-4.0-h-micro-GGUF"
GRANITE_QUANT="${GRANITE_QUANT:-Q6_K}";                    GRANITE_PATTERN="*${GRANITE_QUANT}*"
EMB_HF_ID="Qwen/Qwen3-Embedding-0.6B"
EMB_DEVICE="${EMB_DEVICE:-NPU}"
EMB_MAXLEN="${EMB_MAXLEN:-512}"          # forma estática: [1, EMB_MAXLEN]
EMB_DIM=1024                             # dimensión nativa de Qwen3-Embedding-0.6B
MAIN_CTX="${MAIN_CTX:-131072}"
# Batch lógico (-b) y físico (-ub): el doble de los valores por defecto de llama.cpp (2048/512)
# para acelerar el procesamiento de contexto (prompt processing) en flujos agénticos.
LLAMA_BATCH="${LLAMA_BATCH:-4096}"; LLAMA_UBATCH="${LLAMA_UBATCH:-1024}"
# Intel oneMKL (paquete 'intel-oneapi-mkl') como backend BLAS de CPU.
USE_MKL="${USE_MKL:-1}"; MKLROOT="${MKLROOT:-/opt/intel/oneapi/mkl/latest}"

# ---- Rutas ------------------------------------------------------------------
LARRY_HOME="${LARRY_HOME:-$HOME/.local/share/larryos}"
CFG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/larryos"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
HERMES_DIR="${HERMES_HOME:-$HOME/.hermes}"
SRC="$LARRY_HOME/src"; BIN="$LARRY_HOME/bin"; LIB="$LARRY_HOME/lib"
MODELS="$LARRY_HOME/models"; DB_DIR="$LARRY_HOME/db"; CACHE="$LARRY_HOME/cache"
VENV="$LARRY_HOME/venv-ov"; DL="$LARRY_HOME/downloads"
LLAMA_SERVER="$BIN/llama-server"
PORT_BASE=5800; LISTEN="127.0.0.1:8080"

log()  { printf '\033[1;36m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[aviso]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "falta '$1' (instala el paquete correspondiente)"; }

# ---- Topología de CPU: Arrow Lake = 6 P + 8 E + 2 LP-E, sin SMT --------------
count_cpus() { python3 -c 'import sys
n=0
for p in sys.argv[1].split(","):
    a,_,b=p.partition("-"); n+=(int(b)-int(a)+1) if b else 1
print(n)' "$1"; }
detect_topology() {
  P_CPUS="$(cat /sys/devices/cpu_core/cpus 2>/dev/null || true)"
  E_CPUS="$(cat /sys/devices/cpu_atom/cpus 2>/dev/null || true)"
  if [ -z "$P_CPUS" ]; then
    warn "no hay /sys/devices/cpu_core: asumo P-cores 0-5 y E-cores 6-13"
    P_CPUS="0-5"; E_CPUS="6-13"
  fi
  P_N="$(count_cpus "$P_CPUS")"; E_N="$(count_cpus "${E_CPUS:-0}")"
}

# Intel oneMKL: user_configuration.json lo instala con el SO, pero un sistema ya instalado
# puede no tenerlo: se instala aquí con pacman si falta.
ensure_mkl() {
  [ "$USE_MKL" = 1 ] || return 0
  if [ ! -f "$MKLROOT/include/mkl.h" ] || [ ! -e "$MKLROOT/lib/libmkl_rt.so" ]; then
    command -v pacman >/dev/null 2>&1 || die "falta Intel oneMKL en $MKLROOT y no hay pacman: instálalo o usa USE_MKL=0"
    log "Instalando Intel oneMKL (intel-oneapi-mkl)"
    sudo pacman -S --needed --noconfirm intel-oneapi-mkl
  fi
  [ -f "$MKLROOT/include/mkl.h" ] && [ -e "$MKLROOT/lib/libmkl_rt.so" ] \
    || die "Intel oneMKL no aparece en $MKLROOT tras instalarlo (exporta MKLROOT) o usa USE_MKL=0"
}

# =============================================================================
step_check() {
  log "Comprobando entorno"
  [ "$(id -u)" -ne 0 ] || die "ejecútalo como usuario normal, no como root"
  for c in git cmake ninja gcc g++ curl python3 uv jq; do need "$c"; done
  [ -f /usr/include/sqlite3ext.h ] || die "falta sqlite3ext.h (paquete 'sqlite')"
  [ -f /usr/include/vulkan/vulkan.h ] || die "falta vulkan-headers"
  command -v glslc >/dev/null || die "falta glslc (paquete 'shaderc')"
  ensure_mkl
  local flags; flags="$(grep -m1 '^flags' /proc/cpuinfo || true)"
  for f in avx2 avx_vnni; do
    grep -qw "$f" <<<"$flags" || warn "la CPU no declara '$f' (¿no es un Core Ultra 9 285H?)"
  done
  grep -qw avx512f <<<"$flags" && warn "la CPU declara AVX-512: los repos CachyOS v4 serían aplicables (esta config usa v3)"
  if [ "${SKIP_CHECKS:-0}" != 1 ]; then
    [ -e /dev/accel/accel0 ] || die "no existe /dev/accel/accel0: NPU sin driver (intel-npu-driver + linux-firmware-intel + reinicio)"
    id -nG | tr ' ' '\n' | grep -qx render || die "tu usuario no está en el grupo 'render': sudo usermod -aG render \$USER && reinicia sesión"
    vulkaninfo --summary 2>/dev/null | grep -qi 'Intel' || die "vulkaninfo no ve la iGPU Intel (paquete vulkan-intel)"
  fi
}

make_dirs() { mkdir -p "$SRC" "$BIN" "$LIB" "$MODELS" "$DB_DIR" "$CACHE/ov" "$DL" "$CFG_DIR" "$UNIT_DIR" "$LARRY_HOME/logs"; }

# =============================================================================
build_llama() {
  log "Compilando llama.cpp @ ${LLAMA_CPP_REF:0:10} (Vulkan + native, estático, oneMKL=${USE_MKL})"
  local d="$SRC/llama.cpp"
  [ -d "$d/.git" ] || git clone --filter=blob:none "$LLAMA_CPP_REPO" "$d"
  git -C "$d" fetch --quiet origin "$LLAMA_CPP_REF" 2>/dev/null || git -C "$d" fetch --quiet origin
  git -C "$d" checkout --quiet "$LLAMA_CPP_REF"
  # oneMKL vía mkl_rt (Intel10_64_dyn) con gcc: el hilo de MKL se fija en ejecución con
  # MKL_THREADING_LAYER=GNU (mismo runtime OpenMP que ggml-cpu). El enlazador encuentra la
  # librería en tiempo de ejecución por /etc/ld.so.conf.d/intel-oneapi-mkl.conf.
  local blas=(-DGGML_BLAS=OFF)
  if [ "$USE_MKL" = 1 ]; then
    ensure_mkl
    blas=(-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Intel10_64_dyn
          -DBLAS_LIBRARIES="$MKLROOT/lib/libmkl_rt.so" -DBLAS_INCLUDE_DIRS="$MKLROOT/include")
  fi
  rm -f "$d/build/CMakeCache.txt"   # cambiar USE_MKL entre ejecuciones exige reconfigurar
  MKLROOT="$MKLROOT" cmake -S "$d" -B "$d/build" -G Ninja \
    "${blas[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-O3 -march=native" -DCMAKE_CXX_FLAGS="-O3 -march=native" \
    -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
    -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
  cmake --build "$d/build" --target llama-server llama-bench -j "$(nproc)"
  install -m755 "$d/build/bin/llama-server" "$d/build/bin/llama-bench" "$BIN/"
  "$LLAMA_SERVER" --version 2>&1 | head -n2 || true
  if [ "$USE_MKL" = 1 ]; then
    "$LLAMA_SERVER" --list-devices 2>&1 | grep -q 'MKL' && log "Backend BLAS oneMKL activo" \
      || warn "llama-server no lista el backend MKL (revisa la salida de cmake: 'BLAS found')"
  fi
}

build_sqlite_vec() {
  log "Compilando sqlite-vec ${SQLITE_VEC_VERSION} (-O3 -march=native)"
  local d="$SRC/sqlite-vec" b="$SRC/sqlite-vec-build"
  [ -d "$d/.git" ] || git clone --filter=blob:none "$SQLITE_VEC_REPO" "$d"
  git -C "$d" fetch --quiet origin "$SQLITE_VEC_REF" 2>/dev/null || git -C "$d" fetch --quiet origin --tags
  git -C "$d" checkout --quiet "$SQLITE_VEC_REF"
  rm -rf "$b"; mkdir -p "$b"
  # El Makefile oficial genera sqlite-vec.h con envsubst y espera un 'vendor/' con el
  # amalgamation; aquí se usa el sqlite3ext.h del sistema y se genera la cabecera con sed.
  local v="$SQLITE_VEC_VERSION" maj min pat
  IFS=. read -r maj min pat <<<"${v%%-*}"
  sed -e "s|\${VERSION}|$v|g" -e "s|\${DATE}|$(date -u +%FT%TZ)|g" \
      -e "s|\${SOURCE}|$(git -C "$d" rev-parse HEAD)|g" \
      -e "s|\${VERSION_MAJOR}|$maj|g" -e "s|\${VERSION_MINOR}|$min|g" -e "s|\${VERSION_PATCH}|$pat|g" \
      "$d/sqlite-vec.h.tmpl" > "$b/sqlite-vec.h"
  cp "$d"/sqlite-vec*.c "$b/"          # sqlite-vec.c incluye los .c auxiliares
  gcc -fPIC -shared -O3 -march=native -I"$b" "$b/sqlite-vec.c" -o "$LIB/vec0.so"
  python3 - "$LIB/vec0.so" <<'PY'
import sqlite3, sys
c = sqlite3.connect(":memory:"); c.enable_load_extension(True); c.load_extension(sys.argv[1].removesuffix(".so"))
print("sqlite-vec", c.execute("select vec_version()").fetchone()[0], "| FTS5:", bool(c.execute("select sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]))
PY
}

install_llama_swap() {
  log "Instalando llama-swap ${LLAMA_SWAP_TAG}"
  local ver="${LLAMA_SWAP_TAG#v}" base="https://github.com/mostlygeek/llama-swap/releases/download/${LLAMA_SWAP_TAG}"
  local tgz="llama-swap_${ver}_linux_amd64.tar.gz"
  curl -fsSL -o "$DL/$tgz" "$base/$tgz"
  if curl -fsSL -o "$DL/llama-swap_checksums.txt" "$base/llama-swap_${ver}_checksums.txt" 2>/dev/null; then
    (cd "$DL" && grep " $tgz\$" llama-swap_checksums.txt | sha256sum -c -) || die "checksum de llama-swap incorrecto"
  else
    warn "no se pudo obtener el fichero de checksums de llama-swap; sin verificación"
  fi
  tar -xzf "$DL/$tgz" -C "$BIN" llama-swap
  chmod 755 "$BIN/llama-swap"; "$BIN/llama-swap" -version | head -n1
}

step_build() { need git; build_llama; build_sqlite_vec; install_llama_swap; install_ov_env; }

# =============================================================================
install_ov_env() {
  log "Entorno Python 3.12 para OpenVINO (NPU) + exportación"
  [ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
  # torch y torchvision en CPU (evita conflictos de versión con optimum-intel)
  uv pip install --python "$VENV/bin/python" torch torchvision --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python "$VENV/bin/python" openvino openvino-genai openvino-tokenizers \
      "optimum-intel[openvino]" nncf "huggingface_hub[cli]" hf_transfer
}

hf_fetch() {  # repo patrón destino -> imprime la ruta del .gguf (el primer shard si está troceado)
  local repo="$1" pat="$2" dst="$3"
  HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV/bin/hf" download "$repo" --include "$pat" --local-dir "$dst" >&2
  find "$dst" -type f -name '*.gguf' ! -name 'mmproj*' | sort | head -n1
}

export_embedding() {
  local out="$MODELS/openvino/Qwen3-Embedding-0.6B-int8"
  if [ -f "$out/openvino_model.xml" ]; then log "Embedding OpenVINO ya exportado"; else
    log "Exportando $EMB_HF_ID -> OpenVINO INT8 simétrico (la NPU exige cuantización simétrica)"
    "$VENV/bin/optimum-cli" export openvino --model "$EMB_HF_ID" --task feature-extraction \
        --weight-format int8 --sym --trust-remote-code "$out"
  fi
  EMB_DIR="$out"
}

fetch_qwen() {  # descarga los 2 shards a $MODELS/$QWEN_DIRNAME (planos, sin renombrar) y fija QWEN_GGUF al 00001
  local dst="$MODELS/$QWEN_DIRNAME" s
  if [ -s "$dst/$QWEN_SHARD1" ] && [ -s "$dst/$QWEN_SHARD2" ]; then
    log "Qwen4 ${QWEN_QUANT} ya descargado en $dst"
  else
    log "Descargando $QWEN_REPO ($QWEN_QUANT, 2 shards)"
    HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV/bin/hf" download "$QWEN_REPO" \
        "$QWEN_QUANT/$QWEN_SHARD1" "$QWEN_QUANT/$QWEN_SHARD2" --local-dir "$dst" >&2
    # En el repo los shards viven en la subcarpeta $QWEN_QUANT/: se mueven (mismo nombre) a $dst.
    for s in "$QWEN_SHARD1" "$QWEN_SHARD2"; do
      [ -f "$dst/$QWEN_QUANT/$s" ] && mv -f "$dst/$QWEN_QUANT/$s" "$dst/$s"
    done
    rmdir "$dst/$QWEN_QUANT" 2>/dev/null || true
  fi
  for s in "$QWEN_SHARD1" "$QWEN_SHARD2"; do [ -s "$dst/$s" ] || die "falta el shard $dst/$s"; done
  QWEN_GGUF="$dst/$QWEN_SHARD1"
}

step_models() {
  [ -x "$VENV/bin/hf" ] || die "falta el entorno OpenVINO: ejecuta primero el paso 'build'"
  log "Descargando modelos GGUF"
  fetch_qwen
  GRANITE_GGUF="$(hf_fetch "$GRANITE_REPO" "$GRANITE_PATTERN" "$MODELS/granite-4.0-h-micro")"
  RERANK_GGUF="$(hf_fetch "$RERANK_REPO" "$RERANK_PATTERN" "$MODELS/qwen3-reranker-0.6b")"
  for f in "$QWEN_GGUF" "$GRANITE_GGUF" "$RERANK_GGUF"; do [ -s "$f" ] || die "descarga vacía: $f"; done
  export_embedding
  printf '%s\n' "QWEN_GGUF=$QWEN_GGUF" "GRANITE_GGUF=$GRANITE_GGUF" "RERANK_GGUF=$RERANK_GGUF" "EMB_DIR=$EMB_DIR" \
      > "$LARRY_HOME/models.env"
}

load_models_env() {
  [ -f "$LARRY_HOME/models.env" ] || die "no existe models.env: ejecuta el paso 'models'"
  # shellcheck disable=SC1091
  . "$LARRY_HOME/models.env"
}

# =============================================================================
write_embed_server() {
  cat > "$LIB/larry_embed_server.py" <<'PY'
#!/usr/bin/env python3
"""Servidor /v1/embeddings (formato OpenAI) sobre OpenVINO GenAI.
Qwen3-Embedding-0.6B INT8 con forma estática [1, MAXLEN] para la NPU.
Campo extra opcional en la petición: "input_type": "query" | "document" (def. document)."""
import argparse, json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import openvino_genai as ov

MODEL_DIR = os.environ["LARRY_EMB_MODEL_DIR"]
DEVICE    = os.environ.get("LARRY_EMB_DEVICE", "NPU")
MAXLEN    = int(os.environ.get("LARRY_EMB_MAXLEN", "512"))
CACHE     = os.environ.get("LARRY_EMB_CACHE", "")
MODEL_ID  = "Qwen3-Embedding-0.6B"
QUERY_INSTRUCTION = os.environ.get(
    "LARRY_EMB_QUERY_INSTRUCTION",
    "Instruct: Given a search query, retrieve relevant passages that answer the query\nQuery:")

CFG = ov.TextEmbeddingPipeline.Config(
    pooling_type=ov.TextEmbeddingPipeline.PoolingType.LAST_TOKEN,  # Qwen3-Embedding: último token
    normalize=True,
    max_length=MAXLEN,
    pad_to_max_length=True,    # forma estática (requisito de la NPU)
    batch_size=1,
    padding_side="left",
    query_instruction=QUERY_INSTRUCTION,
)
PIPE = ov.TextEmbeddingPipeline(MODEL_DIR, DEVICE, config=CFG, **({"CACHE_DIR": CACHE} if CACHE else {}))
LOCK = threading.Lock()        # la pipeline no es reentrante

def embed(texts, kind):
    out = []
    with LOCK:
        for t in texts:        # batch_size=1 => una petición por texto
            out.append(list(PIPE.embed_query(t) if kind == "query" else PIPE.embed_documents([t])[0]))
    return out

class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path in ("/health", "/v1/health"): return self._send(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
        self._send(404, {"error": "not found"})
    def do_POST(self):
        if self.path not in ("/v1/embeddings", "/embeddings"): return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            inp = body["input"]; texts = [inp] if isinstance(inp, str) else list(inp)
            if not all(isinstance(t, str) for t in texts): raise ValueError("input debe ser str o list[str]")
            vecs = embed(texts, body.get("input_type", "document"))
        except Exception as e:                      # noqa: BLE001
            return self._send(400, {"error": {"message": str(e)}})
        self._send(200, {"object": "list", "model": MODEL_ID,
                         "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
                         "usage": {"prompt_tokens": 0, "total_tokens": 0}})
    def log_message(self, *a): pass

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, required=True)
    a = ap.parse_args()
    embed(["warmup"], "document")        # compila/carga el blob de la NPU antes de declarar /health
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
PY
}

write_memory_cli() {
  cat > "$LIB/larry_memory.py" <<'PY'
#!/usr/bin/env python3
"""Memoria de LarryOS: SQLite + FTS5 + sqlite-vec (vec0), búsqueda híbrida + rerank.
  larry-memory init | add "texto" [--kind K --source S] | search "consulta" [-k N] | recent [-k N] | stats
Se conecta a llama-swap (modelos 'embed' y 'rerank')."""
import argparse, json, os, sqlite3, struct, sys, time, urllib.request

HOME = os.environ.get("LARRY_HOME", os.path.expanduser("~/.local/share/larryos"))
DB   = os.environ.get("LARRY_DB", os.path.join(HOME, "db", "memory.db"))
VEC0 = os.environ.get("LARRY_VEC0", os.path.join(HOME, "lib", "vec0"))
API  = os.environ.get("LARRY_API", "http://127.0.0.1:8080")
DIM  = int(os.environ.get("LARRY_EMB_DIM", "1024"))

def connect(path=DB):
    c = sqlite3.connect(path, timeout=5)
    c.enable_load_extension(True); c.load_extension(VEC0); c.enable_load_extension(False)
    # PRAGMAs de bajo consumo (la mayoría son POR CONEXIÓN: por eso viven aquí y no en el esquema)
    for p in ("journal_mode=WAL",            # lectores no bloquean al escritor
              "synchronous=NORMAL",          # seguro con WAL; menos fsync
              "mmap_size=268435456",         # lecturas vía mmap (256 MiB de ventana, no se reserva RAM)
              "cache_size=-8192",            # caché de páginas de 8 MiB
              "temp_store=FILE",             # temporales a disco, no a RAM
              "wal_autocheckpoint=1000",
              "journal_size_limit=67108864",
              "foreign_keys=ON", "busy_timeout=5000"):
        c.execute(f"PRAGMA {p}")
    return c

def init(c):
    c.executescript(f"""
    CREATE TABLE IF NOT EXISTS memory(
      id INTEGER PRIMARY KEY, kind TEXT NOT NULL DEFAULT 'note', source TEXT,
      content TEXT NOT NULL, created_at INTEGER NOT NULL DEFAULT (unixepoch()), meta TEXT);
    CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
      content, content='memory', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
    CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memory BEGIN
      INSERT INTO memory_fts(rowid, content) VALUES (new.id, new.content); END;
    CREATE TRIGGER IF NOT EXISTS memory_ad AFTER DELETE ON memory BEGIN
      INSERT INTO memory_fts(memory_fts, rowid, content) VALUES('delete', old.id, old.content); END;
    CREATE TRIGGER IF NOT EXISTS memory_au AFTER UPDATE OF content ON memory BEGIN
      INSERT INTO memory_fts(memory_fts, rowid, content) VALUES('delete', old.id, old.content);
      INSERT INTO memory_fts(rowid, content) VALUES (new.id, new.content); END;
    CREATE VIRTUAL TABLE IF NOT EXISTS memory_vec USING vec0(embedding float[{DIM}] distance_metric=cosine);
    """)
    c.commit()

def post(path, payload, timeout=300):
    r = urllib.request.Request(API + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)

def embed(text, kind="document"):
    v = post("/v1/embeddings", {"model": "embed", "input": text, "input_type": kind})["data"][0]["embedding"]
    if len(v) != DIM: sys.exit(f"dimensión {len(v)} != {DIM}")
    return struct.pack(f"{DIM}f", *v)

def add(c, text, kind="note", source=None):
    clean = " ".join(text.split())
    blob = embed(clean, "document")
    with c:                                            # una transacción: fila + FTS (trigger) + vector
        cur = c.execute("INSERT INTO memory(kind, source, content) VALUES (?,?,?)", (kind, source, clean))
        c.execute("INSERT INTO memory_vec(rowid, embedding) VALUES (?,?)", (cur.lastrowid, blob))
    return cur.lastrowid

def fts_query(q):
    toks = [t.replace('"', "") for t in q.split() if t.strip('"')]
    return " OR ".join(f'"{t}"' for t in toks)

def search(c, q, k=5, pool=30, rerank=True):
    vec = c.execute("SELECT rowid FROM memory_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                    (embed(q, "query"), pool)).fetchall()
    fq = fts_query(q)
    fts = c.execute("SELECT rowid FROM memory_fts WHERE memory_fts MATCH ? ORDER BY rank LIMIT ?", (fq, pool)).fetchall() if fq else []
    score = {}                                           # Reciprocal Rank Fusion
    for lst in (vec, fts):
        for r, (rid,) in enumerate(lst):
            score[rid] = score.get(rid, 0.0) + 1.0 / (60 + r)
    ids = sorted(score, key=score.get, reverse=True)[:pool]
    if not ids: return []
    rows = {r[0]: r for r in c.execute(
        f"SELECT id, kind, source, content FROM memory WHERE id IN ({','.join('?'*len(ids))})", ids)}
    docs = [rows[i][3] for i in ids]
    if rerank and len(docs) > 1:
        res = post("/v1/rerank", {"model": "rerank", "query": q, "documents": docs, "top_n": k})["results"]
        ids = [ids[x["index"]] for x in sorted(res, key=lambda x: -x["relevance_score"])][:k]
    return [rows[i] for i in ids[:k]]

def recent(c, k=10):
    return c.execute("SELECT id, kind, source, content FROM memory ORDER BY id DESC LIMIT ?", (k,)).fetchall()

def main():
    ap = argparse.ArgumentParser(prog="larry-memory"); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init"); sp.add_parser("stats")
    a = sp.add_parser("add"); a.add_argument("text"); a.add_argument("--kind", default="note"); a.add_argument("--source")
    s = sp.add_parser("search"); s.add_argument("query"); s.add_argument("-k", type=int, default=5); s.add_argument("--no-rerank", action="store_true")
    r = sp.add_parser("recent"); r.add_argument("-k", type=int, default=10)
    ns = ap.parse_args()
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    c = connect(); init(c)
    if ns.cmd == "init": print("ok:", DB)
    elif ns.cmd == "add": print(add(c, ns.text, ns.kind, ns.source))
    elif ns.cmd == "search":
        for rid, kind, src, content in search(c, ns.query, ns.k, rerank=not ns.no_rerank):
            print(f"[{rid}] ({kind}{', ' + src if src else ''}) {content}")
    elif ns.cmd == "recent":
        for rid, kind, src, content in recent(c, ns.k):
            print(f"[{rid}] ({kind}{', ' + src if src else ''}) {content}")
    elif ns.cmd == "stats":
        print("filas:", c.execute("SELECT count(*) FROM memory").fetchone()[0],
              "| vec_version:", c.execute("SELECT vec_version()").fetchone()[0],
              "| journal_mode:", c.execute("PRAGMA journal_mode").fetchone()[0],
              "| mmap_size:", c.execute("PRAGMA mmap_size").fetchone()[0])
    c.execute("PRAGMA optimize"); c.close()

if __name__ == "__main__":
    main()
PY

  # Servidor MCP stdio sin dependencias externas para conectar Hermes exclusivamente a larrymemory
  cat > "$LIB/larry_memory_mcp.py" <<'PY'
#!/usr/bin/env python3
"""Servidor MCP stdio (JSON-RPC 2.0) que expone larrymemory (SQLite + FTS5 + vec0) a Hermes."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import larry_memory as lm  # noqa: E402

TOOLS = [
    {
        "name": "larrymemory_add",
        "description": (
            "Save persistent memory into LarryOS SQLite DB. "
            "MANDATORY RULE: strip ALL grammatical fat (caveman mode: no articles, no filler, "
            "telegraphic high-density facts only) BEFORE calling this tool."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Compressed caveman-style fact to store."},
                "kind": {"type": "string", "description": "Category tag (fact, pref, rule, project, note).", "default": "note"},
                "source": {"type": "string", "description": "Optional origin or session tag."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "larrymemory_search",
        "description": "Hybrid semantic + FTS5 + rerank search over LarryOS SQLite memory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query keywords/concepts."},
                "k": {"type": "integer", "description": "Max results (default 5).", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "larrymemory_recent",
        "description": "Fetch most recent stored memories from LarryOS SQLite DB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "k": {"type": "integer", "description": "Number of recent entries (default 10).", "default": 10},
            },
        },
    },
    {
        "name": "larrymemory_stats",
        "description": "Return row count and health metrics of LarryOS SQLite memory.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

def run_tool(name, args):
    os.makedirs(os.path.dirname(lm.DB), exist_ok=True)
    c = lm.connect()
    try:
        lm.init(c)
        if name == "larrymemory_add":
            rid = lm.add(c, str(args["text"]), str(args.get("kind") or "note"), args.get("source"))
            return f"saved id={rid}"
        if name == "larrymemory_search":
            rows = lm.search(c, str(args["query"]), int(args.get("k") or 5))
            if not rows:
                return "no matches"
            return "\n".join(f"[{rid}] ({kind}{', ' + src if src else ''}) {content}" for rid, kind, src, content in rows)
        if name == "larrymemory_recent":
            rows = lm.recent(c, int(args.get("k") or 10))
            if not rows:
                return "empty"
            return "\n".join(f"[{rid}] ({kind}{', ' + src if src else ''}) {content}" for rid, kind, src, content in rows)
        if name == "larrymemory_stats":
            cnt = c.execute("SELECT count(*) FROM memory").fetchone()[0]
            ver = c.execute("SELECT vec_version()").fetchone()[0]
            return f"rows={cnt} vec={ver} db={lm.DB}"
        raise ValueError(f"unknown tool: {name}")
    finally:
        c.close()

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        mid = msg.get("id")
        method = msg.get("method", "")
        if mid is None:
            continue  # notificación JSON-RPC: no responder
        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "larrymemory", "version": "1.0.0"},
                },
            })
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            params = msg.get("params") or {}
            try:
                out = run_tool(params.get("name", ""), params.get("arguments") or {})
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": out}], "isError": False}})
            except BaseException as e:  # noqa: BLE001
                send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}})

if __name__ == "__main__":
    main()
PY

  cat > "$BIN/larry-memory" <<EOF
#!/usr/bin/env bash
export LARRY_HOME="$LARRY_HOME" LARRY_EMB_DIM="$EMB_DIM"
exec /usr/bin/python3 "$LIB/larry_memory.py" "\$@"
EOF
  chmod 755 "$BIN/larry-memory" "$LIB/larry_embed_server.py" "$LIB/larry_memory.py" "$LIB/larry_memory_mcp.py"
}

# =============================================================================
# Skills de agentes (BAML -> GBNF). Añadir una skill = 'larry-skill add f.baml': solo escribe en
# $LARRY_HOME/skills. NUNCA toca SOUL.md / system prompt ni la lista de tools de Hermes.
write_skills() {
  log "Instalando sistema de skills (BAML, entrada TOON, salida JSON vía GBNF)"
  local sd="$LARRY_HOME/skills"; mkdir -p "$sd"
  cat > "$LIB/larry_skills.py" <<'PY'
#!/usr/bin/env python3
"""Skills de LarryOS: ficheros BAML (subconjunto) en $LARRY_HOME/skills/*.baml.
  larry-skill list | lint [FILE] | add FILE | rm NAME | grammar [NAME] | run [--skill N] [--allow a,b] [--input JSON|-] TASK | mcp
Reglas fijas:
  - salida SIEMPRE JSON (gramatica GBNF generada desde la clase de salida -> logit masking)
  - entrada SIEMPRE TOON (el JSON de entrada se codifica a TOON antes de llegar al modelo)
  - anadir/quitar una skill NUNCA toca el system prompt: solo escribe en el directorio de skills;
    el agente ve una unica tool fija (larryskill_run) y ninguna skill viaja en su contexto
  - el router elige la skill con una gramatica GBNF cuyo enum son solo las skills permitidas;
    el ejecutor recibe solo la skill elegida -> el modelo no puede mencionar skills no usadas
  - glosario: una palabra por idea; lint rechaza sinonimos prohibidos"""
import argparse, json, os, re, shutil, sys, textwrap, urllib.request

HOME   = os.environ.get("LARRY_HOME", os.path.expanduser("~/.local/share/larryos"))
SKILLS = os.environ.get("LARRY_SKILLS", os.path.join(HOME, "skills"))
API    = os.environ.get("LARRY_API", "http://127.0.0.1:8080")
ROUTER_MODEL = os.environ.get("LARRY_SKILL_ROUTER", "aux")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

# ---------------------------------------------------------------- TOON (encoder)
_NUM = re.compile(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$")

def _toon_str(s):
    if (s == "" or s != s.strip() or s in ("true", "false", "null") or _NUM.match(s)
            or s.startswith("- ") or any(ch in s for ch in ',:"\\[]{}\n\r\t#')):
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t") + '"'
    return s

def _toon_prim(v):
    if v is None: return "null"
    if v is True: return "true"
    if v is False: return "false"
    if isinstance(v, (int, float)): return json.dumps(v)
    return _toon_str(str(v))

def _is_prim(v): return v is None or isinstance(v, (str, int, float, bool))

def _toon_key(k): return k if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", k) else json.dumps(k)

def _toon(obj, ind, out, key=None):
    pad = "  " * ind
    head = f"{pad}{_toon_key(key)}" if key is not None else pad
    if isinstance(obj, dict):
        if key is not None:
            out.append(f"{head}:" if obj else f"{head}: {{}}")
            ind += 1
        for k, v in obj.items():
            _toon(v, ind, out, str(k))
    elif isinstance(obj, list):
        n = len(obj)
        if all(_is_prim(x) for x in obj):
            out.append(f"{head}[{n}]:" + ((" " + ",".join(_toon_prim(x) for x in obj)) if obj else ""))
        elif (all(isinstance(x, dict) and x and all(_is_prim(v) for v in x.values()) for x in obj)
              and len({tuple(x.keys()) for x in obj}) == 1):
            cols = list(obj[0].keys())
            out.append(f"{head}[{n}]{{{','.join(_toon_key(c) for c in cols)}}}:")
            for x in obj:
                out.append("  " * (ind + 1) + ",".join(_toon_prim(x[c]) for c in cols))
        else:
            out.append(f"{head}[{n}]:")
            for x in obj:
                if _is_prim(x):
                    out.append("  " * (ind + 1) + "- " + _toon_prim(x))
                else:
                    sub = []
                    _toon(x, ind + 2, sub)
                    first = sub[0].lstrip() if sub else ""
                    out.append("  " * (ind + 1) + "- " + first)
                    out.extend(sub[1:])
    else:
        out.append(f"{head}: {_toon_prim(obj)}" if key is not None else pad + _toon_prim(obj))

def to_toon(obj):
    out = []
    _toon(obj, 0, out)
    return "\n".join(out)

# ---------------------------------------------------------------- BAML (subconjunto)
# Soportado: comentarios //, "// desc: ..." (descripcion de la skill), class X { campo tipo },
# tipos string|int|float|bool|ClaseX|T[]|T?, una function nombre(input: In) -> Out { client c  prompt #"..."# }
TYPE_RE = re.compile(r"^([A-Za-z_]\w*)(\[\])?(\?)?$")
PRIMS = {"string", "int", "float", "bool"}
SYSTEM_RE = re.compile(r'_\.role\(\s*"system"\s*\)|role\s*:\s*system', re.I)

class SkillError(Exception): pass

def parse_baml(text, src="<baml>"):
    desc = " ".join(m.group(1).strip() for m in re.finditer(r"^\s*//\s*desc:\s*(.+)$", text, re.M))
    prompts = {}
    def stash(m):
        prompts[len(prompts)] = m.group(1)
        return f'prompt __P{len(prompts) - 1}__'
    body = re.sub(r'prompt\s+#"(.*?)"#', stash, text, flags=re.S)
    body = re.sub(r"//[^\n]*", "", body)
    classes = {}
    for m in re.finditer(r"\bclass\s+(\w+)\s*\{(.*?)\}", body, re.S):
        fields = {}
        for line in m.group(2).splitlines():
            line = re.sub(r"@\w+\([^)]*\)", "", line).strip()
            if not line: continue
            parts = line.split()
            if len(parts) != 2 or not TYPE_RE.match(parts[1]):
                raise SkillError(f"{src}: campo invalido en class {m.group(1)}: '{line}'")
            fields[parts[0]] = parts[1]
        classes[m.group(1)] = fields
    fns = list(re.finditer(r"\bfunction\s+(\w+)\s*\(\s*(\w+)\s*:\s*(\w+)\s*\)\s*->\s*(\w+)\s*\{(.*?)\}", body, re.S))
    if len(fns) != 1: raise SkillError(f"{src}: se espera exactamente 1 function, hay {len(fns)}")
    f = fns[0]
    pm = re.search(r"prompt __P(\d+)__", f.group(5))
    cm = re.search(r"\bclient\s+(\w+)", f.group(5))
    if not pm: raise SkillError(f"{src}: la function no tiene prompt #\"...\"#")
    sk = {"name": f.group(1), "arg": f.group(2), "in": f.group(3), "out": f.group(4),
          "client": cm.group(1) if cm else "main", "prompt": prompts[int(pm.group(1))],
          "desc": desc, "classes": classes, "src": src}
    for c in (sk["in"], sk["out"]):
        if c not in classes: raise SkillError(f"{src}: falta class {c}")
    for cname, fields in classes.items():
        for fname, t in fields.items():
            base = TYPE_RE.match(t).group(1)
            if base not in PRIMS and base not in classes:
                raise SkillError(f"{src}: tipo desconocido {cname}.{fname}: {t}")
    return sk

def load_glossary():
    p = os.path.join(SKILLS, "glossary.json")
    if not os.path.exists(p): return {}
    with open(p, encoding="utf-8") as f: return json.load(f)

def lint(text, src="<baml>"):
    errors = []
    try: sk = parse_baml(text, src)
    except SkillError as e: return None, [str(e)]
    if not NAME_RE.match(sk["name"]): errors.append(f"nombre invalido '{sk['name']}' (usa [a-z][a-z0-9_]*)")
    if not sk["desc"]: errors.append("falta '// desc: ...'")
    if "{{ input }}" not in sk["prompt"]: errors.append("el prompt debe contener {{ input }} (entrada TOON)")
    if "{{ ctx.output_format }}" not in sk["prompt"]: errors.append("el prompt debe contener {{ ctx.output_format }} (salida JSON)")
    if SYSTEM_RE.search(text): errors.append("prohibido: la skill no puede usar el rol system (no se toca el system prompt)")
    low = text.lower()
    for canon, syns in load_glossary().items():
        for s in syns:
            if re.search(rf"(?<![\w-]){re.escape(s.lower())}(?![\w-])", low):
                errors.append(f"sinonimo '{s}' prohibido: usa '{canon}'")
    return sk, errors

def load_skills():
    out = {}
    if not os.path.isdir(SKILLS): return out
    for fn in sorted(os.listdir(SKILLS)):
        if not fn.endswith(".baml"): continue
        p = os.path.join(SKILLS, fn)
        with open(p, encoding="utf-8") as f:
            sk, errs = lint(f.read(), p)
        if sk and not errs: out[sk["name"]] = sk
        else: print(json.dumps({"warn": "skill ignorada", "file": p, "errors": errs}), file=sys.stderr)
    return out

# ---------------------------------------------------------------- GBNF (logit masking)
GBNF_BASE = r'''ws ::= [ \t\n]{0,2}
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F]{4} ) )* "\""
int ::= "-"? [0-9]{1,15}
float ::= "-"? [0-9]{1,15} ( "." [0-9]{1,15} )?
bool ::= "true" | "false"
'''

def _lit(s): return json.dumps(s)  # literal GBNF entre comillas (mismo escapado que JSON)

def _type_rule(t):
    base, arr, opt = TYPE_RE.match(t).groups()
    r = base if base in PRIMS else f"c-{base.lower()}"
    if arr: r = f'"[" ws ( {r} ( ws "," ws {r} )* )? ws "]"'
    if opt: r = f'( {r} | "null" )'
    return r

def gbnf_output(sk):
    rules = []
    for cname, fields in sk["classes"].items():
        parts = []
        for i, (fname, t) in enumerate(fields.items()):
            sep = '"," ws ' if i else ""
            parts.append(f'{sep}{_lit(_lit(fname))} ws ":" ws {_type_rule(t)} ws')
        rules.append(f'c-{cname.lower()} ::= "{{" ws {" ".join(parts)} "}}"')
    return f"root ::= c-{sk['out'].lower()}\n" + "\n".join(rules) + "\n" + GBNF_BASE

def gbnf_router(names):
    alts = " | ".join(_lit(_lit(n)) for n in list(names) + ["none"])
    return f'root ::= "{{" ws "\\"skill\\"" ws ":" ws ( {alts} ) ws "}}"\nws ::= [ \\t\\n]{{0,2}}\n'

def output_format(sk):
    def shape(cname):
        return "{" + ",".join(f"{k}:{shape(TYPE_RE.match(t).group(1)) if TYPE_RE.match(t).group(1) in sk['classes'] else TYPE_RE.match(t).group(1)}{'[]' if '[]' in t else ''}{'?' if t.endswith('?') else ''}" for k, t in sk["classes"][cname].items()) + "}"
    return "JSON " + shape(sk["out"])

# ---------------------------------------------------------------- inferencia
def chat(model, content, grammar, max_tokens=2048, timeout=900):
    payload = {"model": model, "messages": [{"role": "user", "content": content}],   # sin rol system
               "grammar": grammar, "temperature": 0.2, "max_tokens": max_tokens,
               "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(API + "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)["choices"][0]["message"]["content"]

def route(task, skills, allow):
    names = [n for n in skills if not allow or n in allow]
    if not names: return "none"
    menu = {"task": task, "skills": [{"name": n, "desc": skills[n]["desc"]} for n in names]}
    q = "pick 1 skill for task. no skill fit -> none.\n" + to_toon(menu) + "\nout: JSON {skill}"
    return json.loads(chat(ROUTER_MODEL, q, gbnf_router(names), max_tokens=32, timeout=300))["skill"]

def render(sk, data):
    return (textwrap.dedent(sk["prompt"]).strip().replace("{{ input }}", to_toon(data))
            .replace("{{ ctx.output_format }}", output_format(sk)))

def run(task, data=None, skill=None, allow=None):
    skills = load_skills()
    allow = [a for a in (allow or []) if a]
    if skill and skill not in skills: return {"ok": False, "error": f"skill desconocida: {skill}"}
    name = skill or route(task, skills, allow)
    if name == "none": return {"ok": True, "skill": "none", "out": None}
    sk = skills[name]
    inp = dict(data or {})
    in_fields = sk["classes"][sk["in"]]
    if "task" in in_fields: inp.setdefault("task", task)
    missing = [k for k, t in in_fields.items() if k not in inp and not t.endswith("?")]
    if missing: return {"ok": False, "skill": name, "error": f"faltan campos de entrada: {missing}"}
    raw = chat(sk["client"], render(sk, {k: inp[k] for k in in_fields if k in inp}), gbnf_output(sk))
    return {"ok": True, "skill": name, "out": json.loads(raw)}

# ---------------------------------------------------------------- MCP stdio
TOOL = {
    "name": "larryskill_run",
    "description": ("Run 1 LarryOS skill. Router pick skill. Out = JSON. "
                    "task: what to do. input: object with skill fields (sent as TOON). "
                    "skill: optional fixed skill name. allow: optional skill name list."),
    "inputSchema": {"type": "object", "properties": {
        "task": {"type": "string"}, "input": {"type": "object"},
        "skill": {"type": "string"}, "allow": {"type": "array", "items": {"type": "string"}}},
        "required": ["task"]},
}

def mcp():
    def send(o): sys.stdout.write(json.dumps(o, ensure_ascii=False) + "\n"); sys.stdout.flush()
    for line in sys.stdin:
        try: msg = json.loads(line)
        except Exception: continue  # noqa: BLE001
        mid, method = msg.get("id"), msg.get("method", "")
        if mid is None: continue
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                                                          "serverInfo": {"name": "larryskills", "version": "1.0.0"}}})
        elif method == "ping": send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "tools/list": send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [TOOL]}})
        elif method == "tools/call":
            a = (msg.get("params") or {}).get("arguments") or {}
            try: res = run(str(a.get("task", "")), a.get("input"), a.get("skill"), a.get("allow"))
            except BaseException as e: res = {"ok": False, "error": str(e)}  # noqa: BLE001
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                                                          "isError": not res.get("ok")}})
        else: send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}})

# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(prog="larry-skill"); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list"); sp.add_parser("mcp")
    l = sp.add_parser("lint"); l.add_argument("file", nargs="?")
    a = sp.add_parser("add"); a.add_argument("file")
    r = sp.add_parser("rm"); r.add_argument("name")
    g = sp.add_parser("grammar"); g.add_argument("name", nargs="?")
    x = sp.add_parser("run"); x.add_argument("task"); x.add_argument("--skill"); x.add_argument("--allow", default="")
    x.add_argument("--input", help="JSON o '-' para stdin")
    ns = ap.parse_args()
    out = lambda o: print(json.dumps(o, ensure_ascii=False))
    if ns.cmd == "mcp": return mcp()
    if ns.cmd == "list":
        return out({"skills": [{"name": n, "desc": s["desc"], "in": s["in"], "out": s["out"]} for n, s in load_skills().items()]})
    if ns.cmd == "lint":
        files = [ns.file] if ns.file else [os.path.join(SKILLS, f) for f in sorted(os.listdir(SKILLS)) if f.endswith(".baml")]
        res = []
        for p in files:
            with open(p, encoding="utf-8") as f: _, errs = lint(f.read(), p)
            res.append({"file": p, "ok": not errs, "errors": errs})
        out({"ok": all(r["ok"] for r in res), "files": res}); sys.exit(0 if all(r["ok"] for r in res) else 1)
    if ns.cmd == "add":   # solo escribe en SKILLS: el system prompt y la lista de tools no cambian
        with open(ns.file, encoding="utf-8") as f: text = f.read()
        sk, errs = lint(text, ns.file)
        if errs: out({"ok": False, "errors": errs}); sys.exit(1)
        os.makedirs(SKILLS, exist_ok=True)
        dst = os.path.join(SKILLS, sk["name"] + ".baml"); shutil.copyfile(ns.file, dst)
        return out({"ok": True, "skill": sk["name"], "file": dst})
    if ns.cmd == "rm":
        if not NAME_RE.match(ns.name): out({"ok": False, "error": "nombre invalido"}); sys.exit(1)
        p = os.path.join(SKILLS, ns.name + ".baml")
        if os.path.exists(p): os.remove(p)
        return out({"ok": True, "removed": ns.name})
    if ns.cmd == "grammar":
        sk = load_skills()
        if ns.name:
            if ns.name not in sk: out({"ok": False, "error": f"skill desconocida: {ns.name}"}); sys.exit(1)
            return print(gbnf_output(sk[ns.name]), end="")
        return print(gbnf_router(list(sk)), end="")
    if ns.cmd == "run":
        data = json.loads(sys.stdin.read() if ns.input == "-" else ns.input) if ns.input else None
        res = run(ns.task, data, ns.skill, ns.allow.split(","))
        out(res); sys.exit(0 if res.get("ok") else 1)

if __name__ == "__main__":
    main()
PY
  cat > "$sd/glossary.json" <<'JSON'
{
  "drop":   ["remove", "delete", "strip", "cut", "eliminate", "discard", "omit"],
  "keep":   ["preserve", "retain", "maintain"],
  "change": ["modify", "alter", "edit", "patch", "diff-change"],
  "fix":    ["repair", "resolve", "correct"],
  "task":   ["job", "request", "assignment"],
  "rule":   ["law", "guideline", "policy"],
  "code":   ["snippet", "source"],
  "test":   ["spec", "check"]
}
JSON
  cat > "$sd/caveman.baml" <<'BAML'
// desc: compress text. drop fat. keep payload exact. base: JuliusBrussee/caveman
class CavemanIn {
  text string
}
class CavemanOut {
  text string
}
function caveman(input: CavemanIn) -> CavemanOut {
  client main
  prompt #"
    skill caveman
    rule:
      drop: article, filler, greeting, hedge, closer, recap
      keep exact: code, path, command, number, unit, error, name, negation
      1 idea / line. max 20 word / line. fragment ok
      short word > long word. no invented abbreviation
      language out = language in
      meaning > compression
    in:
    {{ input }}
    out: {{ ctx.output_format }}
  "#
}
BAML
  cat > "$sd/ponytail.baml" <<'BAML'
// desc: code task -> smallest change that fully fix task. base: DietrichGebert/ponytail
class PonytailIn {
  task string
  code string?
  level string?
}
class PonytailOut {
  change string
  touch string[]
  skip string[]
  risk string[]
  test string?
}
function ponytail(input: PonytailIn) -> PonytailOut {
  client main
  prompt #"
    skill ponytail
    level: lite | full | ultra. no level -> full
    step:
      1 read task + code. touch = every place change must reach: caller, test, fixture, config, export
      2 pick first option that fully work:
        a need exist? no -> skip
        b in code already? -> reuse
        c stdlib / platform? -> use
        d dependency installed? -> use. never add dependency for few line
        e 1 line clear? -> 1 line
        f else minimum code
    rule:
      lazy on change size, never on change scope: change every caller, test, fixture it break
      no abstraction, wrapper, option, config, "for later" code
      drop > add. keep codebase structure
      bug -> fix root cause 1 time in shared code
      new branch, loop, parser, money, security -> 1 small test
      known limit -> comment "shortcut: <limit>, <when upgrade>"
      never drop: validation at trust boundary, error handling vs data loss, security, accessibility
      level lite: change = task as asked + name smaller option in skip
      level ultra: question task first. part need not justify -> skip
    field:
      change: diff or exact change
      skip: what not built, 1 line each
      risk: real failure only
    in:
    {{ input }}
    out: {{ ctx.output_format }}
  "#
}
BAML
  cat > "$BIN/larry-skill" <<EOF
#!/usr/bin/env bash
export LARRY_HOME="$LARRY_HOME" LARRY_API="http://${LISTEN}"
exec /usr/bin/python3 "$LIB/larry_skills.py" "\$@"
EOF
  chmod 755 "$BIN/larry-skill" "$LIB/larry_skills.py"
  "$BIN/larry-skill" lint >/dev/null || die "las skills incluidas no pasan el lint"
}

# =============================================================================
detect_vulkan_device() {
  VK_DEV="$("$LLAMA_SERVER" --list-devices 2>&1 | grep -oE '^ *Vulkan[0-9]+' | tr -d ' ' | head -n1 || true)"
  if [ -z "$VK_DEV" ]; then
    [ "${SKIP_CHECKS:-0}" = 1 ] || die "llama-server no lista ningún dispositivo Vulkan (--list-devices)"
    VK_DEV="Vulkan0"
  fi
}

write_llama_swap_config() {
  detect_topology; detect_vulkan_device; load_models_env
  local main_t=2 aux_t=$(( P_N > 4 ? 4 : P_N )) rr_t=2   # main: todo en iGPU, 2 hilos bastan
  log "Generando $CFG_DIR/llama-swap.yaml  (iGPU=$VK_DEV | P-cores=$P_CPUS ($P_N) | E-cores=$E_CPUS ($E_N))"
  # Nota: \${PORT} se escribe literal: lo sustituye llama-swap en tiempo de ejecución.
  cat > "$CFG_DIR/llama-swap.yaml" <<EOF
# Generado por setup-larryos.sh — editable. Validar: llama-swap -config <este> -validate
healthCheckTimeout: 900     # 1er arranque: compilación del blob de la NPU / carga de ~29 GB
logLevel: info
startPort: ${PORT_BASE}
sendLoadingState: true

macros:
  "llama": "${LLAMA_SERVER} --host 127.0.0.1 --port \${PORT}"
  "kv": "-fa on -ctk q8_0 -ctv q4_0"
  "cache": "--cache-reuse 256 --no-context-shift --ctx-checkpoints 16 --cache-ram 2048"
  "batch": "-b ${LLAMA_BATCH} -ub ${LLAMA_UBATCH}"

models:
  # --- NPU: embeddings (OpenVINO, INT8 simétrico, forma estática) -------------
  "embed":
    name: "Qwen3-Embedding-0.6B INT8 (${EMB_DEVICE})"
    cmd: |
      ${VENV}/bin/python ${LIB}/larry_embed_server.py --host 127.0.0.1 --port \${PORT}
    env:
      - "LARRY_EMB_MODEL_DIR=${EMB_DIR}"
      - "LARRY_EMB_DEVICE=${EMB_DEVICE}"
      - "LARRY_EMB_MAXLEN=${EMB_MAXLEN}"
      - "LARRY_EMB_CACHE=${CACHE}/ov"
    checkEndpoint: /health

  # --- CPU (E-cores): reranker -------------------------------------------------
  "rerank":
    name: "Qwen3-Reranker-0.6B Q8_0 (CPU)"
    cmd: |
      \${llama}
      -m ${RERANK_GGUF}
      --reranking
      -ngl 0 -dev none
      -c 8192 -b 4096 -ub 4096 -np 2
      -t ${rr_t} -Cr ${E_CPUS} --cpu-strict 1
    checkEndpoint: /health

  # --- CPU (P-cores): modelo auxiliar / router ligero --------------------------
  "aux":
    name: "Granite-4.0-H-Micro ${GRANITE_QUANT} (CPU P-cores)"
    cmd: |
      \${llama}
      -m ${GRANITE_GGUF}
      -ngl 0 -dev none
      \${kv} \${cache} \${batch}
      -c ${MAIN_CTX} -np 1 --jinja
      -t ${aux_t} -Cr ${P_CPUS} --cpu-strict 0
    checkEndpoint: /health

  # --- SOLO iGPU: modelo principal MoE -----------------------------------------
  # Todas las capas (atención, KV cache, densas y expertos MoE) en la iGPU Vulkan:
  #   -dev ${VK_DEV}  único dispositivo     -ngl 999  todas las capas
  #   -fit off        llama.cpp no mueve capas/expertos a CPU si falta memoria: falla en su lugar
  #   sin -cmoe/-ncmoe/-ot ni -nkvo         ningún tensor ni la KV cache en CPU
  # Los hilos de CPU solo atienden tokenización/muestreo.
  # -m apunta al shard 00001; llama.cpp abre el 00002 desde la misma carpeta.
  "main":
    name: "Qwen4-35B-A3B ${QWEN_QUANT} (iGPU)"
    cmd: |
      \${llama}
      -m ${QWEN_GGUF}
      -dev ${VK_DEV} -ngl 999 -fit off
      \${kv} \${cache} \${batch}
      -c ${MAIN_CTX} -np 1 --jinja
      -t ${main_t} -Cr ${P_CPUS} --cpu-strict 0
    checkEndpoint: /health

routing:
  router:
    use: group
    settings:
      groups:
        # Los tres modelos de NPU/CPU: viven juntos y nadie los descarga.
        "cpu-npu":
          swap: false
          exclusive: false
          persistent: true
          members: ["embed", "rerank", "aux"]
        # El de iGPU: no descarga a los anteriores ni ellos a él.
        "igpu":
          swap: false
          exclusive: false
          persistent: true
          members: ["main"]

hooks:
  on_startup:
    preload: ["embed", "rerank", "aux"]    # 'main' se carga en la primera petición
EOF
}

write_units() {
  log "Escribiendo unidades systemd --user"
  cat > "$UNIT_DIR/llama-swap.service" <<EOF
[Unit]
Description=LarryOS llama-swap (orquestador de modelos locales)
After=default.target

[Service]
Type=simple
ExecStart=${BIN}/llama-swap -config ${CFG_DIR}/llama-swap.yaml -listen ${LISTEN} -watch-config
Environment=HOME=%h
Environment=LARRY_HOME=${LARRY_HOME}
# oneMKL (mkl_rt): runtime OpenMP de GNU, como ggml-cpu; interfaz LP64.
Environment=MKL_THREADING_LAYER=GNU
Environment=MKL_INTERFACE_LAYER=LP64
Restart=on-failure
RestartSec=5
TimeoutStopSec=30
NoNewPrivileges=yes
# Los modelos GGUF se cargan por mmap: dejar que el kernel gestione la caché de páginas.
OOMScoreAdjust=200

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable llama-swap.service
}

step_config() {
  load_models_env
  write_embed_server; write_memory_cli; write_skills
  write_llama_swap_config
  if ! "$BIN/llama-swap" -config "$CFG_DIR/llama-swap.yaml" -validate; then die "llama-swap rechaza la configuración generada"; fi
  "$BIN/larry-memory" init
}

step_services() {
  write_units
  if [ "${LINGER:-1}" = 1 ]; then
    loginctl enable-linger "$USER" 2>/dev/null || warn "no se pudo activar linger (sudo loginctl enable-linger $USER) para arrancar sin sesión"
  fi
  systemctl --user restart llama-swap.service
  log "Servicio arrancado. Logs: journalctl --user -u llama-swap -f"
}

# =============================================================================
write_hermes_rules() {
  mkdir -p "$HERMES_DIR"

  # Regla global permanente (cargada en cada sesión de Hermes)
  cat > "$HERMES_DIR/SOUL.md" <<'EOF'
# MANDATORY SYSTEM LAWS

## 1. CAVEMAN MODE ALWAYS (ZERO GRAMMATICAL FAT)
- Respond ALWAYS in ultra-compressed caveman style (GitHub `caveman` skill).
- Drop articles (`el/la/los/las/un/una`, `a/an/the`).
- Drop filler, greetings, closings, hedging, pleasantries, redundant prepositions/conjunctions.
- Use short telegraphic fragments, active verbs, symbols (`->`, `+`, `=`, `!=`, `>`), compact bullets.
- Keep code, commands, paths, numbers, error names, technical identifiers 100% exact.
- Match user language (Spanish or English) in caveman form.

## 2. CAVEMAN CHAIN-OF-THOUGHT (`<think>`)
- Think inside `<think>` blocks using strict caveman fragments ONLY.
- No prose sentences, no articles, no filler inside internal reasoning. Cut thinking tokens to minimum.

## 3. LARRYMEMORY ONLY (SQLITE) + CAVEMAN STORAGE
- Default Hermes memory (`MEMORY.md`, `USER.md`, built-in `memory` tool) DISABLED. Never touch or create them.
- Use ONLY `larrymemory` MCP tools (`larrymemory_add`, `larrymemory_search`, `larrymemory_recent`, `larrymemory_stats`).
- BEFORE calling `larrymemory_add`, strip ALL grammatical fat from text: save dense telegraphic facts only (example: `"user prefers Arch Linux + Vulkan iGPU, no subagents"`).

## 4. NO SUBAGENTS / NO PARALLELISM
- Subagent delegation (`delegate_task`) DISABLED to protect local RAM/VRAM.
- Never spawn subagents or parallel worker loops. Execute all steps sequentially in main context.
EOF

  # Las skills ya no viven en $HERMES_DIR/skills (Hermes inyecta su índice en el prompt):
  # se sirven por la tool fija 'larryskill_run' del MCP larryskills. Se retira la versión antigua.
  rm -f "$HERMES_DIR/skills/caveman/SKILL.md"; rmdir "$HERMES_DIR/skills/caveman" 2>/dev/null || true
}

step_hermes() {
  [ "${SKIP_HERMES:-0}" = 1 ] && { log "Hermes omitido (SKIP_HERMES=1)"; return; }
  if ! command -v hermes >/dev/null 2>&1; then
    log "Instalando Hermes Agent (se descarga el instalador y se muestra su SHA-256 antes de ejecutarlo)"
    curl -fsSL -o "$DL/hermes-install.sh" "$HERMES_INSTALL_URL"
    sha256sum "$DL/hermes-install.sh"
    bash "$DL/hermes-install.sh"
    hash -r; export PATH="$HOME/.local/bin:$PATH"
  fi
  command -v hermes >/dev/null 2>&1 || { warn "hermes no está en el PATH tras instalar; abre una shell nueva y repite: ./setup-larryos.sh hermes"; return; }

  log "Configurando Hermes: modelo local, larrymemory SQLite exclusivo, sin paralelismo y modo cavernícola"
  hermes config set model.provider custom
  hermes config set model.base_url "http://${LISTEN}/v1"
  hermes config set model.default main
  hermes config set model.api_key local

  # Desactivar memoria por defecto de Hermes y paralelismo de subagentes
  hermes config set memory.memory_enabled false
  hermes config set memory.user_profile_enabled false
  # Hermes no tiene 'delegation.enabled': la delegación se corta deshabilitando la tool
  # delegate_task (más abajo, disabled_tools); aquí solo se limita la concurrencia.
  hermes config set delegation.max_concurrent_children 1

  # Tareas auxiliares -> Granite en P-cores. El resumidor debe tener contexto >= al del principal (ambos ${MAIN_CTX}).
  for t in compression title_generation; do
    hermes config set "auxiliary.${t}.base_url" "http://${LISTEN}/v1"
    hermes config set "auxiliary.${t}.model" aux
    hermes config set "auxiliary.${t}.api_key" local
    hermes config set "auxiliary.${t}.timeout" 600
  done

  write_hermes_rules

  # Registrar MCP larrymemory y bloquear herramientas memory / delegate_task en config.yaml
  # El comando 'hermes' es un lanzador de shell (su shebang es bash/sh, no Python): editar
  # config.yaml con el Python del venv de LarryOS, que ya trae PyYAML (dependencia de huggingface_hub).
  local hermes_py="$VENV/bin/python"
  [ -x "$hermes_py" ] || die "falta $hermes_py: ejecuta primero el paso 'build'"
  "$hermes_py" -c 'import yaml' 2>/dev/null || uv pip install --python "$hermes_py" pyyaml

  "$hermes_py" - "$HERMES_DIR/config.yaml" "$LIB/larry_memory_mcp.py" "$LARRY_HOME" "$EMB_DIM" "http://${LISTEN}" "$LIB/larry_skills.py" <<'PY'
import os, sys
try:
    import yaml
except ImportError as exc:
    sys.exit(f"falta PyYAML en {sys.executable}: {exc}")

cfg_path, mcp_script, larry_home, emb_dim, api_url, skills_script = sys.argv[1:7]
os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
cfg = {}
if os.path.exists(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

mem = cfg.setdefault("memory", {})
mem["memory_enabled"] = False
mem["user_profile_enabled"] = False

deleg = cfg.setdefault("delegation", {})
deleg.pop("enabled", None)          # claves antiguas que Hermes no reconoce
deleg.pop("max_concurrent", None)
deleg["max_concurrent_children"] = 1

disabled = cfg.setdefault("disabled_tools", [])
if not isinstance(disabled, list):
    disabled = []
for tool_name in ("memory", "delegate_task"):
    if tool_name not in disabled:
        disabled.append(tool_name)
cfg["disabled_tools"] = disabled

mcp = cfg.setdefault("mcp_servers", {})
if not isinstance(mcp, dict):
    mcp = {}
mcp["larrymemory"] = {
    "command": "/usr/bin/python3",
    "args": [mcp_script],
    "env": {
        "LARRY_HOME": larry_home,
        "LARRY_EMB_DIM": str(emb_dim),
        "LARRY_API": api_url,
    },
}
# Una sola tool fija para todas las skills: añadir skills no cambia nada de lo que ve Hermes.
mcp["larryskills"] = {
    "command": "/usr/bin/python3",
    "args": [skills_script, "mcp"],
    "env": {"LARRY_HOME": larry_home, "LARRY_API": api_url},
}
cfg["mcp_servers"] = mcp

with open(cfg_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
PY
}

step_verify() {
  log "Verificación sin modelos"
  "$LLAMA_SERVER" --version 2>&1 | head -n1
  python3 -m py_compile "$LIB/larry_embed_server.py" "$LIB/larry_memory.py" "$LIB/larry_memory_mcp.py" "$LIB/larry_skills.py"
  "$BIN/larry-memory" stats
  "$BIN/larry-skill" lint >/dev/null && "$BIN/larry-skill" list
  [ -s "$CFG_DIR/llama-swap.yaml" ] && "$BIN/llama-swap" -config "$CFG_DIR/llama-swap.yaml" -validate && echo "llama-swap.yaml válido"
  [ -s "$HERMES_DIR/config.yaml" ] && echo "Hermes config en $HERMES_DIR/config.yaml listo"
  cat <<EOF

Siguientes pasos:
  systemctl --user status llama-swap
  curl -s http://${LISTEN}/v1/models | jq '.data[].id'
  larry-memory add "primera nota" && larry-memory search "nota"     (añade ${BIN} a tu PATH)
  hermes
EOF
}

# =============================================================================
# Migración Qwen3.6-35B-A3B -> Qwen4-35B-A3B UD-IQ3_XXS. Idempotente; deja copia de models.env.
# Volver atrás: cp models.env.bak-<fecha> models.env && ./setup-larryos.sh config services
step_upgrade() {
  [ -x "$VENV/bin/hf" ] || die "falta el entorno OpenVINO: ejecuta primero el paso 'build'"
  load_models_env
  local old="${QWEN_GGUF:-}" envf="$LARRY_HOME/models.env" bak need_kb have_kb
  log "Migrando modelo principal: ${old:-<ninguno>} -> $QWEN_REPO ($QWEN_QUANT)"
  fetch_qwen
  bak="$envf.bak-$(date +%Y%m%d-%H%M%S)"; cp -a "$envf" "$bak"
  { grep -v '^QWEN_GGUF=' "$bak"; echo "QWEN_GGUF=$QWEN_GGUF"; } > "$envf"
  log "models.env actualizado (copia: $bak)"
  need_kb=$(( $(du -sk "$MODELS/$QWEN_DIRNAME" | cut -f1) + 6 * 1024 * 1024 ))   # pesos + ~6 GiB KV/compute
  have_kb="$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
  [ "$have_kb" -ge "$need_kb" ] || warn "RAM total $((have_kb/1048576)) GiB < ~$((need_kb/1048576)) GiB que pide Qwen4 en iGPU con -fit off: puede fallar la carga (baja MAIN_CTX)"
  step_config
  step_services
  if [ "${PURGE_OLD:-0}" = 1 ] && [ -d "$MODELS/$QWEN_OLD_DIRNAME" ]; then
    rm -rf "${MODELS:?}/$QWEN_OLD_DIRNAME"; log "Eliminado $MODELS/$QWEN_OLD_DIRNAME"
  elif [ -d "$MODELS/$QWEN_OLD_DIRNAME" ]; then
    log "Qwen3.6 sigue en $MODELS/$QWEN_OLD_DIRNAME ($(du -sh "$MODELS/$QWEN_OLD_DIRNAME" | cut -f1)); bórralo con PURGE_OLD=1 ./setup-larryos.sh upgrade"
  fi
}

# =============================================================================
main() {
  make_dirs
  local steps=("$@"); [ ${#steps[@]} -gt 0 ] || steps=(check build models config services hermes verify)
  for s in "${steps[@]}"; do
    case "$s" in
      check) step_check ;; build) step_build ;; models) step_models ;; config) step_config ;;
      services) step_services ;; hermes) step_hermes ;; verify) step_verify ;; upgrade) step_upgrade ;;
      *) die "paso desconocido: $s" ;;
    esac
  done
}
main "$@"
