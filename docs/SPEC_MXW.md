# SPEC_MXW.md – Binärformat `.mxw` v1 (Maxwell-LLM)

Status: **FREIGEGEBEN (v1)**  
Zugehörige Header: [`include/mxw_format.h`](../include/mxw_format.h), [`include/engine.h`](../include/engine.h)  
Ziel-Hardware: NVIDIA Quadro K620 (`GM107`, Maxwell 1.0, `sm_50`, 2.048 MiB DDR3 / ~1.993 MiB nutzbar / < 1.850 MB Zielbudget, 26,0 GB/s netto), Host i5-2500K (kein AVX2/FMA/BMI2).

---

## 1. Verifizierte Modell-Architektur (Qwen3-0.6B & Qwen3-1.7B)

Quelle: direkt aus HuggingFace (`artifacts/qwen3-0.6b/` und `artifacts/qwen3-1.7b/`).

| Parameter | `Qwen/Qwen3-0.6B` | `Qwen/Qwen3-1.7B` | Hinweis |
|---|---:|---:|---|
| `model_type` | `qwen3` | `qwen3` | `Qwen3ForCausalLM` |
| `vocab_size` | `151936` | `151936` | identisch |
| `hidden_size` ($H$) | `1024` | `2048` | |
| `intermediate_size` ($I$) | `3072` | `6144` | SwiGLU |
| `num_hidden_layers` ($L$) | `28` | `28` | |
| `num_attention_heads` ($n_H$) | `16` | `16` | |
| `num_key_value_heads` ($n_{KV}$) | `8` | `8` | GQA 2:1 |
| `head_dim` ($D$) | `128` | `128` | **Achtung 0.6B:** $n_H \cdot D = 2048 \neq H = 1024$! |
| `attention_bias` | `false` | `false` | keine QKV/O-Biases |
| `qk_norm` (per-head RMSNorm) | **ja** (`q_norm`, `k_norm`) | **ja** (`q_norm`, `k_norm`) | Shape `[head_dim] = [128]` |
| `hidden_act` | `silu` | `silu` | |
| `rms_norm_eps` | `1e-6` | `1e-6` | |
| `rope_theta` | `1000000.0` | `1000000.0` | `rope_scaling: null` |
| `max_position_embeddings` | `40960` | `40960` | Runtime-Arena begrenzt auf `max_seq_len = 4096` |
| `tie_word_embeddings` | `true` | `true` | `lm_head.weight` wird mit `embed_tokens.weight` geteilt |
| `torch_dtype` (Original) | `bfloat16` | `bfloat16` | |

### Tokenizer & Special Tokens (byte-identisch zwischen 0.6B und 1.7B)

Verifiziert via `cmp` auf `tokenizer_config.json`, `tokenizer.json`, `vocab.json`, `merges.txt`: **alle 4 Dateien sind identisch**.

| Token | ID | Rolle |
|---|---:|---|
| `<\|endoftext\|>` | `151643` | `bos_token_id` in `config.json`, `pad_token` in `tokenizer_config.json` (`add_bos_token: false`) |
| `<\|im_start\|>` | `151644` | ChatML Start (`special: true`) |
| `<\|im_end\|>` | `151645` | ChatML Ende / `eos_token` / `eos_token_id` (`special: true`) |
| `<think>` | `151667` | Qwen3 Thinking-Block Start (`special: false` im decoder, ID fest im Header) |
| `</think>` | `151668` | Qwen3 Thinking-Block Ende (`special: false` im decoder, ID fest im Header) |

Tensor-Namen im Original-Checkpoint (verifiziert via `model.safetensors.index.json`):
- Global: `model.embed_tokens.weight`, `model.norm.weight` (und `lm_head.weight`, geteilt bei `tie_word_embeddings: true`)
- Pro Layer `i` in `0..27`:
  - `model.layers.i.input_layernorm.weight`
  - `model.layers.i.post_attention_layernorm.weight`
  - `model.layers.i.self_attn.{q_norm, k_norm}.weight`
  - `model.layers.i.self_attn.{q_proj, k_proj, v_proj, o_proj}.weight`
  - `model.layers.i.mlp.{gate_proj, up_proj, down_proj}.weight`

---

## 2. Binäres Dateilayout (`.mxw` v1)

Little-Endian, keine externen Header oder JSON-Parser zur Laufzeit nötig. Alle Tensoren sind auf **256 Bytes** ausgerichtet (`MXW_ALIGNMENT = 256`), sodass sie direkt per `mmap()` gelesen und per `cudaMemcpy()` in 256-Byte-alignte Device-Pointer kopiert werden können.

```text
Offset 0                  : MxwHeader        (exakt 256 Bytes, Magic "MXW1" = 0x3157584D)
Offset 256                : MxwTensorDesc[N] (N * 64 Bytes, für Qwen3 tied: N = 310 -> 19.840 Bytes)
Padding (bis 256B-Grenze) : 0x00             (für N=310: 128 Bytes -> data_offset = 20.224)
Offset data_offset        : Tensor-Payload-Arena (jeder Tensor-Start & -Größe Vielfaches von 256 B)
```

- `MxwHeader`: fest 256 Bytes (`_Static_assert` / `static_assert`). Enthält alle Architektur-Konstanten, Token-IDs, `flags`, `num_tensors`, Offsets und `total_file_size`.
- `MxwTensorDesc`: fest 64 Bytes. Enthält `role`, `layer_idx` (`-1` für global), `dtype`, `ndim`, `rows`, `cols`, `data_offset` (ab Dateianfang, 256B-aligned), `data_bytes` (Vielfaches von 256), `scales_offset` (relativ zu `data_offset`, 256B-aligned, `0` bei FP32), `num_blocks`.

---

## 3. Q4-Blockformat: `MXW_DTYPE_Q4_S` (Symmetrisch, Split-Stream / SoA)

### Entscheidung: Symmetrisch (`Q4_S`) statt Asymmetrisch (`Q4_A`)

- **Blockgröße:** 32 Gewichte pro Block (`cols` ist bei allen Qwen3-Matrizen Vielfaches von 128).
- **Wertebereich:** unsigned Nibble $q \in [0..15]$ mit festem Zero-Point `8`:
  $$\hat{w}_i = (q_i - 8) \cdot s_b$$
  mit **vorzeichenbehaftetem FP32-Scale** $s_b \in \mathbb{R}$ (v1.1: analog `ggml Q4_0` Extremwert-Skalierung $s_b = \text{ext}_b / -8.0$, wobei $\text{ext}_b = w_{\arg\max_i |w_i|}$, optional verfeinert per 1D-MSE-Skalensuche; `0.0f` bei Null-Block; Quantisierung: $q_i = \text{clamp}(\text{round}(w_i / s_b), -8, 7) + 8 \in [0, 15]$). Negative Block-Scales sind ausdrücklich gültig und müssen in allen Loadern/Kerneln unverändert (ohne `scale > 0`-Filter oder `fabsf`) verarbeitet werden.
  *(Historisch v1.0: $s_b = \max_i |w_i| / 7.0 \ge 0$.)*
- **Technische Begründung:**
  1. **Speichereffizienz auf 2 GiB DDR3:** Asymmetrisches Q4 benötigt pro Block einen zweiten Parameter (`min` oder `zero_point`). Als FP32 wären das +4 B pro 16 B Gewichten (+20 % Bandbreite = +215 MB bei 1.7B!). Als INT8 müsste `zero_point` extra geladen, ausgepackt und konvertiert werden. Bei symmetrischem Q4 mit festem Offset `8` entfällt dieser Traffic komplett (4,0 bpw Gewichte + 1,0 bpw FP32-Scale = **5,0 bpw** effektiv).
  2. **GM107-ALU & Instruction-Count:** Auf `sm_50` existiert kein `dp4a` und kein schnelles FP16. Die Dequantisierung pro Block lautet schlicht `fmaf(q - 8.0f, scale, 0.0f)` bzw. noch günstiger im Skalarprodukt: `acc += scale * dot(q, x) - 8.0f * scale * sum(x)` (ein einzelner `scale`-Load pro 32 Gewichte, keine pro-Element-Add-Correction für variablen Zero-Point).
  3. **Verteilungscharakteristik:** LLM-Gewichte (im Gegensatz zu Aktivierungen nach SiLU) sind annähernd null-zentriert und symmetrisch verteilt. Der Qualitätsnachteil gegenüber asymmetrischem Q4 bei `block_size = 32` ist gering; bei Bedarf bleibt `MXW_DTYPE_Q8_S` (reservierter Enum-Wert `2`) als Option für empfindliche Tensoren (z. B. `embed_tokens`).

### Layout: Split-Stream (SoA) statt Interleaved (AoS)

Jeder `Q4_S`-Tensor besteht aus zwei aufeinanderfolgenden, jeweils **256-Byte-alignten** Sub-Streams:

```text
[data_offset + 0]             : uint32_t qs[num_blocks * 4]   // 16 B pro Block, 256B-aligned padded
[data_offset + scales_offset] : float    scales[num_blocks]   //  4 B pro Block, 256B-aligned padded
```

- **Nibble-Packing (Little-Endian, pro Block `b`):**  
  Gewicht $i \in [0..31]$ liegt in Bits `[4*(i % 8) .. 4*(i % 8) + 3]` von `qs[b * 4 + (i / 8)]`:
  - `qs[0]`: Gewichte `0..7` (Bits 0..3 = Gewicht 0, ..., Bits 28..31 = Gewicht 7)
  - `qs[1]`: Gewichte `8..15`
  - `qs[2]`: Gewichte `16..23`
  - `qs[3]`: Gewichte `24..31`
- **Warum Split-Stream statt AoS (`struct { float scale; uint32_t qs[4]; }` = 20 Bytes)?**
  1. **Perfektes 32-Bit/128-Bit-Coalescing auf DDR3:** Ein AoS-Block ist 20 Bytes groß (nicht 16-Byte-aligned!). Benachbarte Threads einer Warp, die denselben Wort-Index über mehrere Blöcke laden, erzeugen Stride-20-Zugriffe und sprengen Cachelines/Memory-Transactions.
  2. Im Split-Stream liegt `qs` als reines, 256B-aligned `uint32_t`-Array vor (jeder Block exakt 16 B = `uint4`-tauglich!). `scales` liegt als separates, 256B-aligned `float`-Array vor. Auf GM107 (kein `dp4a`, 128-Byte-Cachelines) liefert das saubere, coalesced 32-Bit-Loads (`__ldg`) ohne unaligned Stride.

---

## 4. Tensor-Dtype-Richtlinie & Tied Embeddings

| Tensor-Gruppe | Anzahl (28L, tied) | Datentyp (Q4-Export) | Datentyp (FP32-Ref) | Begründung |
|---|---:|---|---|---|
| `input_layernorm`, `post_attention_layernorm` | 56 | **FP32** | FP32 | Sehr klein, hohe Sensitivität |
| `q_norm`, `k_norm` (je `head_dim = 128`) | 56 | **FP32** | FP32 | Kritisch für QK-Norm-Stabilität |
| `model.norm` (`final_norm`) | 1 | **FP32** | FP32 | Direkt vor LM-Head |
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | 112 | **Q4_S** (FP32-Scale) | FP32 | Bandbreiten-dominant |
| `gate_proj`, `up_proj`, `down_proj` | 84 | **Q4_S** (FP32-Scale) | FP32 | Bandbreiten-dominant |
| `embed_tokens` (`[151936, H]`) | 1 | **Q8_S** (Default-Export, FP32-Scale); `Q4_S` optional für Benchmarks | FP32 | Bessere Top-1-/Greedy-Stabilität (`+74 MiB` bei 0.6B, `+148 MiB` bei 1.7B) |
| `lm_head` | 0 (Alias) | — | — | Bei `MXW_FLAG_TIE_WORD_EMBEDDINGS == 1` nicht doppelt gespeichert; zeigt auf `embed_tokens` |

> **Standard-Export (nach Phase-3-Review):** `tools/export_mxw.py` exportiert im `q4_s`-Modus standardmäßig alle Layer-Linears als `MXW_DTYPE_Q4_S` und `embed_tokens`/`lm_head` als `MXW_DTYPE_Q8_S` (`429,69 MiB` bei 0.6B; `~1.174 MiB` Gewichte / `~1.406 MiB` Total-Arena inkl. 4k INT8-KV bei 1.7B). `include/mxw_format.h` bleibt unverändert. `--embed-dtype q4_s` steht für Vergleichs-Benchmarks weiter zur Verfügung.

---

## 5. Exakte Byte-Größen- und VRAM-Rechnung

Berechnet mit exaktem 256-Byte-Alignment für jeden einzelnen Tensor und Sub-Stream (`qs` und `scales`).

### 5.1 `.mxw`-Dateigrößen & Gewichts-VRAM

| Komponente | `Qwen3-0.6B` (Bytes) | `Qwen3-0.6B` (MiB) | `Qwen3-1.7B` (Bytes) | `Qwen3-1.7B` (MiB) |
|---|---:|---:|---:|---:|
| Header + Tensor-Tabelle (310 Tensoren, padded) | `20,224` | `0.02` | `20,224` | `0.02` |
| `embed_tokens` (`Q4_S`, tied mit `lm_head`) | `97,239,040` | `92.73` | `194,478,080` | `185.47` |
| 1 Transformer-Layer (`Q4_S` + Norms FP32) | `9,839,616` | `9.38` | `31,474,688` | `30.02` |
| Alle 28 Layer (`Q4_S` + Norms FP32) | `275,509,248` | `262.75` | `881,291,264` | `840.46` |
| `final_norm` (`FP32`) | `4,096` | `0.00` | `8,192` | `0.01` |
| **Gesamt Gewichte im VRAM (`Q4_S`)** | **`372,752,384`** | **`355.48`** | **`1,075,777,536`** | **`1,025.94`** |
| **`.mxw`-Datei komplett (`Q4_S`)** | **`372,772,608`** | **`355.50`** | **`1,075,797,760`** | **`1,025.96`** |
| `.mxw`-Datei komplett (`FP32`-Ref, nur CPU!) | `2,384,219,904` | `2,273.77` | `6,882,320,128` | `6,563.49` |

### 5.2 Gesamt-VRAM-Budget (`max_seq_len = 4096`, `B = 1` Decode)

- **KV-Cache `INT8` (symmetrisch per-head-per-token + FP32-Scale):**  
  $2 \times 28 \times 4096 \times 8 \times (128 \times 1 + 4) = 242{,}221{,}056\text{ B} = \mathbf{231.00\text{ MiB}}$ (identisch für 0.6B und 1.7B, da `L=28`, `n_KV=8`, `D=128` identisch!).
- **KV-Cache `FP32` (zum Vergleich):**  
  $2 \times 28 \times 4096 \times 8 \times 128 \times 4 = 939{,}524{,}096\text{ B} = \mathbf{896.00\text{ MiB}}$.
- **Aktivierungs-Scratchpad (Decode, `B=1`, FP32):**  
  `3*H + nH*D + 2*nKV*D + nH*4096 + 2*I + V` Floats, 256B-aligned: `923,136 B` (0.88 MiB) für 0.6B; `960,000 B` (0.92 MiB) für 1.7B.

| Szenario | `Qwen3-0.6B` (MiB / MB) | `Qwen3-1.7B` (MiB / MB) | Zielbudget `< 1.850 MB` |
|---|---:|---:|:---:|
| **`Q4_S` + `INT8`-KV (4k) + Aktivierungen** | **`587.36 MiB` (`615.90 MB`)** | **`1,257.86 MiB` (`1,318.96 MB`)** | **✅ +531 MB Headroom (1.7B)** |
| `Q4_S` + `FP32`-KV (4k) + Aktivierungen | `1,252.36 MiB` (`1,313.20 MB`) | `1,922.86 MiB` (`2,016.26 MB`) | ❌ überschritten (1.7B) |

> **Fazit:** Mit `Q4_S` + `INT8`-KV-Cache (4k) verbraucht `Qwen3-1.7B` nur **1.258 MiB** Arena-VRAM. Selbst inkl. ~100–150 MiB CUDA-Kontext verbleiben **> 500 MiB Headroom** unter dem 1.993 MiB Hardware-Limit der K620.

---

## 6. Inferenz-Rechenvertrag (Qwen3, für CPU-Ref & CUDA)

Pro Token `token_id` an Position `pos`:
1. **Embedding:** `x = dequant_row(embed_tokens, token_id)` (`[H]`).
2. **Pro Layer `l = 0..L-1`:**
   - `xb = rms_norm(x, input_norm[l], eps)`
   - `q = q_proj[l] @ xb` (`[nH * D]`), `k = k_proj[l] @ xb` (`[nKV * D]`), `v = v_proj[l] @ xb` (`[nKV * D]`)
   - **QK-Norm (pro Head):** für jeden Head `h`: `q[h] = rms_norm(q[h], q_norm[l], eps)` und `k[h] = rms_norm(k[h], k_norm[l], eps)`
   - **RoPE (Qwen3 / HF half-split):** `inv_freq` in **`double`** berechnen:
     $$\text{inv\_freq}_j = \text{rope\_theta}^{-2j / D}, \quad \theta_j = \text{pos} \cdot \text{inv\_freq}_j \quad (j = 0 \dots D/2 - 1)$$
     Paar `(x[j], x[j + D/2])` rotieren mit expliziten HuggingFace-Vorzeichen:
     $$x'[j] = x[j] \cdot \cos(\theta_j) - x[j + D/2] \cdot \sin(\theta_j)$$
     $$x'[j + D/2] = x[j + D/2] \cdot \cos(\theta_j) + x[j] \cdot \sin(\theta_j)$$
   - **KV-Cache speichern** an `[l, pos]` (in FP32 oder symmetrischem INT8 + FP32-Scale pro Head und Token):
     $$\text{scale} = \frac{\max_i |v_i|}{127.0\text{f}}, \quad q_i = \text{clamp}(\text{round}(v_i / \text{scale}), -127, 127)$$
     (Bei `max == 0.0f`: `scale = 0.0f`, `q_i = 0`; Dequantisierung: $\hat{v}_i = q_i \cdot \text{scale}$.)
   - **GQA Attention:** Head `h` nutzt KV-Head `h / (nH / nKV)` (hier `h / 2`), Skalarprodukt skaliert mit `1 / sqrt(head_dim)` (`1 / sqrt(128)`), Softmax über `0..pos`.
   - `x += o_proj[l] @ attn_out`
   - `xb = rms_norm(x, post_attn_norm[l], eps)`
   - `mlp = down_proj[l] @ (silu(gate_proj[l] @ xb) * (up_proj[l] @ xb))`
   - `x += mlp`
3. **Final Norm & LM-Head:**
   - `x = rms_norm(x, final_norm, eps)`
   - `logits = lm_head @ x` (bei `tie_word_embeddings`: `embed_tokens @ x`, Shape `[vocab_size]`).
