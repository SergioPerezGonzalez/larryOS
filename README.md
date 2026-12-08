<div align="center">

# 🧠 LarryOS

**Arch Linux convertido en una estación de IA local: NPU, iGPU y CPU trabajando a la vez, sin nube.**

[![Arch Linux](https://img.shields.io/badge/Arch_Linux-CachyOS_v3-1793D1?style=for-the-badge&logo=archlinux&logoColor=white)](https://archlinux.org)
[![Bash](https://img.shields.io/badge/Bash-setup-4EAA25?style=for-the-badge&logo=gnubash&logoColor=white)](./setup-larryos.sh)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-Vulkan_+_oneMKL-000000?style=for-the-badge)](https://github.com/ggml-org/llama.cpp)
[![OpenVINO](https://img.shields.io/badge/OpenVINO-NPU-0071C5?style=for-the-badge&logo=intel&logoColor=white)](https://github.com/openvinotoolkit/openvino)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](./LICENSE)

[Características](#-características) • [Instalación](#-inicio-rápido) • [Uso](#-uso) • [Arquitectura](#-arquitectura) • [Skills](#-skills-de-agentes)

<!-- DEMO: sustituye por una captura o GIF real -->
![Demo](./assets/demo.gif)

</div>

---

## 💡 ¿Por qué LarryOS?

Un portátil moderno de Intel tiene **tres aceleradores** (NPU, iGPU y CPU híbrida P/E-cores), y la mayoría de stacks locales solo usan uno. LarryOS reparte el trabajo entre los tres:

- los **embeddings** van a la NPU,
- el **modelo principal MoE** va entero a la iGPU,
- el **reranker** y el **modelo auxiliar** van a la CPU.

Así los modelos no compiten por el mismo hardware. Todo queda detrás de **una única API compatible con OpenAI** en `127.0.0.1:8080`, con memoria persistente y un agente (Hermes) ya configurado.

> [!NOTE]
> Está ajustado para un **Intel Core Ultra 9 285H (Arrow Lake)**: 6 P-cores + 8 E-cores, iGPU Arc y NPU. Funciona en otro hardware Intel con `SKIP_CHECKS=1`, pero el reparto de núcleos y dispositivos está pensado para ese chip.

## ✨ Características

| | Funcionalidad | Detalle |
|---|---|---|
| 🎮 | **Modelo principal solo en iGPU** | `Qwen4-35B-A3B` (MoE, `UD-IQ3_XXS`) con todas las capas, expertos y KV cache en Vulkan (`-ngl 999 -fit off`) |
| ⚡ | **Embeddings en la NPU** | `Qwen3-Embedding-0.6B` INT8 simétrico con OpenVINO GenAI y forma estática |
| 🧮 | **CPU con Intel oneMKL** | llama.cpp compilado con BLAS oneMKL para el reranker (E-cores) y Granite-4.0-H-Micro (P-cores) |
| 🔀 | **Orquestación con llama-swap** | 4 modelos coexistiendo por grupos, precarga al arrancar y servicio `systemd --user` |
| 🗄️ | **Memoria híbrida** | SQLite + FTS5 + `sqlite-vec`, fusión RRF y rerank (`larry-memory`) |
| 🤖 | **Hermes Agent integrado** | Modelo local, memoria exclusiva `larrymemory` (MCP), sin subagentes y en modo caveman |
| 🧩 | **Skills BAML → GBNF** | Entrada TOON, salida JSON forzada por gramática, router con logit masking y el system prompt intacto |
| 🚀 | **Contexto agéntico rápido** | Batch `-b 4096 -ub 1024` (el doble del valor por defecto), `--cache-reuse` y checkpoints de contexto |
| 🔁 | **Actualizaciones reproducibles** | Commits fijados de llama.cpp, sqlite-vec y llama-swap, y paso `upgrade` con copia de seguridad |

## 🚀 Inicio rápido

### Prerrequisitos

- Portátil con **Intel Core Ultra** (NPU + iGPU Arc) y suficiente RAM: el modelo principal ocupa unos 29 GB más la KV cache.
- Una ISO de **Arch Linux** reciente con `archinstall`.
- Conexión a internet: se descargan unos 32 GB de modelos.

### 1. Instalar el sistema base

Desde la ISO de Arch:

```bash
curl -fsSLO https://raw.githubusercontent.com/SergioPerezGonzalez/larryOS/main/user_configuration.json
archinstall --config user_configuration.json
```

Esto instala el kernel `linux-cachyos` con los repos x86-64-v3, los drivers de Vulkan y la NPU, Intel oneMKL y solo el firmware que necesita tu hardware.

> [!IMPORTANT]
> Después del primer arranque, añade tu usuario al grupo `render` y vuelve a iniciar sesión:
> ```bash
> sudo usermod -aG render $USER
> ```

### 2. Montar el stack de inferencia

Ejecútalo **como usuario normal, no como root**:

```bash
git clone https://github.com/SergioPerezGonzalez/larryOS.git
cd larryOS
./setup-larryos.sh
```

Esto ejecuta, por orden, los pasos `check → build → models → config → services → hermes → verify`. Para ejecutar solo algunos:

```bash
./setup-larryos.sh build config services
```

### Variables de entorno

| Variable | Descripción | Ejemplo | Obligatoria |
|---|---|---|---|
| `LARRY_HOME` | Carpeta de datos (binarios, modelos, DB) | `~/.local/share/larryos` | No |
| `EMB_DEVICE` | Dispositivo para los embeddings | `NPU` \| `GPU` \| `CPU` | No (def. `NPU`) |
| `MAIN_CTX` | Contexto del modelo principal y del auxiliar | `131072` | No |
| `LLAMA_BATCH` / `LLAMA_UBATCH` | Batch lógico y físico | `4096` / `1024` | No |
| `USE_MKL` | Compilar llama.cpp con Intel oneMKL | `1` \| `0` | No (def. `1`) |
| `MKLROOT` | Ruta de oneMKL | `/opt/intel/oneapi/mkl/latest` | No |
| `GRANITE_QUANT` | Cuantización del modelo auxiliar | `Q6_K` | No |
| `SKIP_CHECKS` | No abortar si faltan la NPU o Vulkan | `1` | No |
| `SKIP_HERMES` | No instalar Hermes Agent | `1` | No |
| `PURGE_OLD` | En `upgrade`, borrar el Qwen3.6 anterior | `1` | No |
| `LINGER` | Arrancar el servicio sin sesión iniciada | `1` | No (def. `1`) |

```env
# Ejemplo: menos contexto, embeddings en iGPU y sin MKL
MAIN_CTX=65536 EMB_DEVICE=GPU USE_MKL=0 ./setup-larryos.sh
```

## 🛠 Uso

```bash
# Estado y logs del orquestador
systemctl --user status llama-swap
journalctl --user -u llama-swap -f

# Modelos disponibles en la API OpenAI
curl -s http://127.0.0.1:8080/v1/models | jq '.data[].id'
# -> "embed" "rerank" "aux" "main"

# Memoria persistente
larry-memory add "pref: iGPU only para el modelo main" --kind pref
larry-memory search "qué prefiere el usuario sobre la GPU"

# Agente
hermes
```

<details>
<summary><b>Llamar a la API directamente</b></summary>

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"main","messages":[{"role":"user","content":"Hola"}]}' | jq -r '.choices[0].message.content'

curl -s http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embed","input":"texto","input_type":"query"}' | jq '.data[0].embedding | length'
# -> 1024
```
</details>

<details>
<summary><b>Migrar de Qwen3.6 a Qwen4 (<code>upgrade</code>)</b></summary>

```bash
./setup-larryos.sh upgrade            # descarga, actualiza models.env, regenera la config y reinicia
./setup-larryos.sh build upgrade      # igual, recompilando antes llama.cpp (por ejemplo para activar oneMKL)
PURGE_OLD=1 ./setup-larryos.sh upgrade  # además borra models/qwen3.6-35b-a3b
```

Los dos shards se guardan juntos y con su nombre original en `models/qwen4-35b-a3b/`. llama.cpp se apunta a `…-00001-of-00002.gguf` y carga el `00002` solo.

Para volver atrás:

```bash
cp ~/.local/share/larryos/models.env.bak-<fecha> ~/.local/share/larryos/models.env
./setup-larryos.sh config services
```
</details>

<details>
<summary><b>Reinstalar llama-swap desde cero</b></summary>

```bash
./reinicioswap.sh                       # borra servicio, binarios y config de llama-swap (no toca modelos ni DB)
./setup-larryos.sh build config services verify
```
</details>

## 🏗 Arquitectura

```mermaid
flowchart LR
    U[Usuario] --> H[Hermes Agent]
    H -- OpenAI API --> LS{{llama-swap<br/>127.0.0.1:8080}}
    H -- MCP --> MEM[larrymemory<br/>SQLite + FTS5 + vec0]
    H -- MCP --> SK[larryskills<br/>BAML → GBNF]

    LS --> MAIN[main · Qwen4-35B-A3B<br/>iGPU Vulkan]
    LS --> AUX[aux · Granite-4.0-H-Micro<br/>CPU P-cores + oneMKL]
    LS --> RR[rerank · Qwen3-Reranker-0.6B<br/>CPU E-cores + oneMKL]
    LS --> EMB[embed · Qwen3-Embedding-0.6B<br/>NPU OpenVINO]

    MEM -- /v1/embeddings --> LS
    MEM -- /v1/rerank --> LS
    SK -- router GBNF --> AUX
    SK -- skill + JSON GBNF --> MAIN
```

| Modelo | Dispositivo | Grupo llama-swap | Carga |
|---|---|---|---|
| `embed` | NPU | `cpu-npu` | al arrancar |
| `rerank` | E-cores | `cpu-npu` | al arrancar |
| `aux` | P-cores | `cpu-npu` | al arrancar |
| `main` | iGPU | `igpu` | en la primera petición |

Los dos grupos tienen `swap: false` y `exclusive: false`: ningún modelo descarga a otro.

## 🧩 Skills de agentes

Las skills son ficheros **BAML** en `$LARRY_HOME/skills/`. Hermes ve **una sola tool fija** (`larryskill_run`), así que añadir o quitar skills no cambia ni el system prompt ni la lista de tools.

```mermaid
sequenceDiagram
    participant H as Hermes
    participant S as larryskills
    participant A as aux (router)
    participant M as main
    H->>S: larryskill_run {task, input}
    S->>A: menú TOON + GBNF enum(skills permitidas | none)
    A-->>S: {"skill":"ponytail"}
    S->>M: solo la skill elegida + input en TOON + GBNF de salida
    M-->>S: JSON válido por construcción
    S-->>H: {"ok":true,"skill":"ponytail","out":{...}}
```

| Regla | Cómo se cumple |
|---|---|
| Salida siempre JSON | Gramática GBNF generada desde la `class` de salida |
| Entrada siempre TOON | El JSON de entrada se codifica a TOON antes del prompt |
| System prompt intacto | `larry-skill add` solo escribe en `skills/`; el lint rechaza el rol `system` |
| Una palabra por idea | El lint rechaza los sinónimos de `skills/glossary.json` |
| Sin mencionar skills no usadas | El router elige con un enum GBNF; el ejecutor solo recibe la skill elegida |

Skills incluidas: **`caveman`** (texto comprimido) y **`ponytail`** (el cambio más pequeño que resuelve la tarea).

```bash
larry-skill list
larry-skill run "comprime esto" --input '{"text":"Hola, básicamente quiero que..."}'
larry-skill add mi_skill.baml        # pasa el lint antes de instalarse
larry-skill grammar ponytail         # muestra la GBNF de salida
```

<details>
<summary><b>Plantilla de skill BAML</b></summary>

```baml
// desc: una línea que el router usa para elegir
class MiIn {
  text string
}
class MiOut {
  result string
  notes string[]
}
function mi_skill(input: MiIn) -> MiOut {
  client main
  prompt #"
    skill mi_skill
    rule:
      ...
    in:
    {{ input }}
    out: {{ ctx.output_format }}
  "#
}
```

Tipos soportados: `string`, `int`, `float`, `bool`, otras `class`, `T[]` y `T?`.
</details>

> [!TIP]
> `larry-skill run ... --allow caveman,ponytail` limita las skills que el router puede elegir.

## 📁 Estructura

```text
.
├── user_configuration.json   # archinstall: paquetes, CachyOS v3, firmware mínimo
├── setup-larryos.sh          # stack de inferencia, memoria, skills y Hermes
├── reinicioswap.sh           # desinstalación limpia de llama-swap
└── LICENSE
```

## 📄 Licencia

[MIT](./LICENSE)
