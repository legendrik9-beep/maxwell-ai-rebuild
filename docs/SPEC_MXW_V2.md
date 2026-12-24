# SPEC_MXW_V2.md – Binärformat `.mxw` v2 (Maxwell-LLM: Qwen3 + LFM3 Hybrid)

Status: **ENTWURF (Phase 0 – wartet auf Supervisor-Freigabe)**  
Basis: [`docs/SPEC_MXW.md`](SPEC_MXW.md) (v1), [`include/mxw_format.h`](../include/mxw_format.h)  
Ziel-Hardware: NVIDIA Quadro K620 (`GM107`, Maxwell 1.0, `sm_50`, 2.048 MiB DDR3, **<= 1.760 MiB Arena-Budget**, 26,0 GB/s netto), Host i5-2500K (kein AVX2/FMA/BMI2).

---

## 1. Design-Ziele

1. **100 % Abwärtskompatibilität zu `.mxw` v1 (Qwen3):**
   - `sizeof(MxwHeader) == 256` Bytes, `sizeof(MxwTensorDesc) == 64` Bytes unverändert.
   - Bytes `0..119` des `MxwHeader` bleiben **bit-identisch** zu v1.
   - Alle v1-Dateien (`version == 1`, `arch_id == MXW_ARCH_QWEN3`, Bytes `120..255 == 0`) bleiben ohne Re-Export ladbar.
   - `MXW_DTYPE_Q4_S` und `MXW_DTYPE_Q8_S` (Split-Stream SoA, 256B-aligned, vorzeichenbehafteter FP32-Scale) bleiben unverändert.
   - **v2.2 Erweiterung (FP16-Scales & Planares Bit-Plane-`lm_head`, voll rückwärtskompatibel):**
     - `MXW_DTYPE_Q4_S_F16 = 3` (`uint32 qs[4] + IEEE-754 FP16 scale`, `18 B / 32 Werte`, Sub-Streams je 256B-aligned) und `MXW_DTYPE_Q8_S_F16 = 4` (`int8 qs[32] + IEEE-754 FP16 scale`, `34 B / 32 Werte`). Auf `sm_50` bleiben Scales als `uint16_t` im VRAM und werden per Hardware-`cvt.f32.f16` beim Load in FP32 konvertiert (~104 MiB VRAM- & Bandbreiten-Ersparnis auf `LFM3-1.7B`, bitgenau verlustfrei für aus GGUF `Q4_0` stammende Scales).
     - `MXW_DTYPE_Q8_SP_F16 = 5` (planares High-/Low-Nibble Bit-Plane-Split-Format für `embed_tokens` / `lm_head`, exakt `34 B / 32 Werte`, identische Dateigröße & 0 B Mehr-VRAM gegenüber `Q8_S_F16`): Für jedes `int8_t`-Gewicht $q \in [-128, 127]$ gilt $u = \mathrm{uint8}(q + 128)$, `hi = u >> 4` und `lo = u & 0xF` (jeweils im `Q4_S`-`uint32[4]`-Nibble-Layout). Der Tensor speichert zusammenhängend `hi_nibbles` (`V * (H/2)` B, Offset `0`, 16B-aligned), direkt gefolgt von `lo_nibbles` (`V * (H/2)` B, Offset `num_blocks * 16`, 16B-aligned), sowie 256B-aligned `fp16_scales` (`V * (H/32) * 2` B ab `scales_offset = align256(num_blocks * 32)`). Erlaubt einen zweistufigen `lm_head` (`logit_coarse = sum_b s_b * (16 * dot_q4(hi_b, x_b) + 7.5 * sum_x_b)` über alle `V` Zeilen + exaktes Fine-Delta `s_b * (dot_q4(lo_b, x_b) + 0.5 * sum_x_b)` auf den Top-`K_CAND` Kandidaten) bei exakter Rekonstruktion `q = ((hi << 4) | lo) - 128` für Tied-Embedding-Lookups und Top-K-Logits.
2. **Hybride Architektur-Unterstützung (`LiquidAI/LFM3-1.7B`):**
   - Pro Layer expliziter Operator-Typ (`full_attention`, `sliding_attention`, `conv`).
   - Sandwich-Norms (`operator_norm`, `post_operator_norm`, `ffn_norm`, `post_ffn_norm`).
   - Per-Head Attention Output Gate (`gate_proj` mit Sigmoid).
   - Dual-Frequenz Zero-Tail Partial RoPE (global `θ=1e6, factor=0.5`; local/SWA `θ=1e4, factor=1.0`).
   - `Lfm3ShortConv` mit Depthwise-Causal-Conv1d (`kernel = 7`, optionaler Bias).
   - Ring-Buffer KV-Cache für `sliding_attention` (`window = 256`) für **4k–32k Kontext auf 2 GiB VRAM**.

---

## 2. Verifizierte Architektur: `LiquidAI/LFM3-1.7B`

Quelle: `artifacts/lfm3-1.7b/{config.json, modeling_lfm3.py, lfm3_conv.py, model.safetensors}`.

| Parameter | `LiquidAI/LFM3-1.7B` | `Qwen/Qwen3-1.7B` (v1) |
|---|---:|---:|
| `model_type` | `lfm3` | `qwen3` |
| `vocab_size` | `128000` | `151936` |
| `hidden_size` ($H$) | `2048` | `2048` |
| `intermediate_size` ($I$) | `7680` | `6144` |
| `num_hidden_layers` ($L$) | `24` | `28` |
| Layer-Typen | `13x conv`, `6x full_attn`, `5x sliding_attn` | `28x full_attn` |
| `num_attention_heads` ($n_H$) | `16` | `16` |
| `num_key_value_heads` ($n_{KV}$) | `4` (GQA 4:1) | `8` (GQA 2:1) |
| `head_dim` ($D$) | `128` | `128` |
| `conv_L_cache` ($K$) | `7` (`conv_bias = false`) | — |
| `sliding_window` | `256` | — |
| `use_sandwich_norm` | `true` (4 Norms/Layer) | `false` (2 Norms/Layer) |
| `has_attn_gate` | `true` (`gate_proj`: `[16, 2048]`) | `false` |
| `rms_norm_eps` | `1e-5` | `1e-6` |
| `rope_theta` (global / local) | `1e6` (`partial=0.5`) / `1e4` (`partial=1.0`) | `1e6` (`partial=1.0`) |
| `tie_word_embeddings` | `true` | `true` |
| `max_position_embeddings` | `262144` | `40960` |
| `bos_token_id` | `124894` (`<\|startoftext\|>`) | `151643` (`<\|endoftext\|>`) |
| `eos_token_id` | `124900` (`<\|im_end\|>`) | `151645` (`<\|im_end\|>`) |
| `pad_token_id` | `124893` (`<\|pad\|>`) | `151643` (`<\|endoftext\|>`) |
| `im_start_token_id` | `124899` (`<\|im_start\|>`) | `151644` (`<\|im_start\|>`) |
| `think_start / end` | `124901` / `124902` | `151667` / `151668` |

Exaktes LFM3-Layer-Muster (`0..23`):
`C, C, F, C, S, C, F, C, S, C, F, C, S, C, F, C, S, C, F, C, S, C, F, C`  
(`C` = `conv` [13]: `0,1,3,5,7,9,11,13,15,17,19,21,23`; `F` = `full_attention` [6]: `2,6,10,14,18,22`; `S` = `sliding_attention` [5]: `4,8,12,16,20`).

---

## 3. Header-Erweiterung (Bytes `120..255` von `MxwHeader`)

`MXW_MAGIC` bleibt `"MXW1"` (`0x3157584Du`) zur einheitlichen Dateierkennung; Unterscheidung über `version` (`1` = Qwen3 v1, `2` = Hybrid v2) und `arch_id`.

Neue Konstanten & Flags:
```c
#define MXW_FORMAT_VERSION_V2        2u
#define MXW_ARCH_QWEN3               1u
#define MXW_ARCH_LFM3                2u
#define MXW_MAX_LAYERS               64u

/* Bestehende flags (Bits 0..2) bleiben unverändert */
#define MXW_FLAG_TIE_WORD_EMBEDDINGS (1u << 0)
#define MXW_FLAG_QK_NORM             (1u << 1)
#define MXW_FLAG_ATTENTION_BIAS      (1u << 2)
/* Neue flags für v2 (Bits 3..6) */
#define MXW_FLAG_SANDWICH_NORM       (1u << 3)
#define MXW_FLAG_ATTN_GATE           (1u << 4)
#define MXW_FLAG_CONV_BIAS           (1u << 5)
#define MXW_FLAG_ZERO_TAIL_ROPE      (1u << 6)

typedef enum MxwLayerType {
    MXW_LAYER_FULL_ATTENTION    = 0,
    MXW_LAYER_SLIDING_ATTENTION = 1,
    MXW_LAYER_CONV              = 2
} MxwLayerType;
```

Belegung der bisher reservierten Bytes `120..255` (exakt 136 Bytes):

| Offset | Typ | Feld | Wert (Qwen3 v1) | Wert (LFM3-1.7B v2) |
|---:|---|---|---:|---:|
| `120` | `uint32_t` | `sliding_window` | `0` | `256` |
| `124` | `uint32_t` | `conv_kernel` | `0` | `7` |
| `128` | `float` | `rope_theta_local` | `0.0f` | `10000.0f` |
| `132` | `float` | `rope_theta_global` | `0.0f` (`rope_theta` nutzen) | `1000000.0f` |
| `136` | `float` | `partial_rotary_factor_global` | `0.0f` (→ `1.0f`) | `0.5f` |
| `140` | `float` | `partial_rotary_factor_local` | `0.0f` (→ `1.0f`) | `1.0f` |
| `144` | `uint32_t` | `reserved_flags` | `0` | `0` |
| `148` | `uint8_t[64]` | `layer_types[MXW_MAX_LAYERS]` | `0` (`FULL_ATTENTION`) | LFM3-Muster (`0`/`1`/`2`) |
| `212` | `uint8_t[44]` | `reserved_v2[44]` | `0` | `0` |

> **Hinweis zu `arch_id` (Abwärtskompatibilität):** In [`include/mxw_format.h`](../include/mxw_format.h) (v1) liegt `arch_id` an Offset `8` (`MXW_ARCH_QWEN3 = 1u`). Der Loader behandelt sowohl `arch_id == 1` als auch einen ggf. zero-filled Legacy-Wert `0` als **Qwen3 (v1)**. **`MXW_ARCH_LFM3` erhält `2u`** (keine Kollision mit bestehenden v1-Headern!). In `reserved[136]` (Bytes `120..255`) bleiben alle neuen Felder bei v1-Dateien exakt `0`.

---

## 4. Tensor-Rollen & Namensschema (v2)

Bestehende `MxwTensorRole`-Werte (`0..26`) bleiben **unverändert**. Neue Rollen für v2 starten bei `30`:

| `MxwTensorRole` | Wert | HF-Tensor-Name (LFM3) | Shape (2D/1D) | Dtype (Export Default) |
|---|---:|---|---|---|
| `MXW_TENSOR_EMBED_TOKENS` | `0` | `model.embed_tokens.weight` | `[128000, 2048]` | `Q8_S` (optional `Q4_S`) |
| `MXW_TENSOR_FINAL_NORM` | `2` | `model.embedding_norm.weight` | `[2048]` | `FP32` |
| `MXW_TENSOR_INPUT_NORM` | `10` | `model.layers.i.operator_norm.weight` | `[2048]` | `FP32` |
| `MXW_TENSOR_POST_ATTN_NORM` | `11` | `model.layers.i.ffn_norm.weight` | `[2048]` | `FP32` |
| `MXW_TENSOR_Q_NORM` | `12` | `model.layers.i.self_attn.q_norm.weight` | `[128]` | `FP32` |
| `MXW_TENSOR_K_NORM` | `13` | `model.layers.i.self_attn.k_norm.weight` | `[128]` | `FP32` |
| `MXW_TENSOR_Q_PROJ` | `20` | `model.layers.i.self_attn.q_proj.weight` | `[2048, 2048]` | `Q4_S` |
| `MXW_TENSOR_K_PROJ` | `21` | `model.layers.i.self_attn.k_proj.weight` | `[512, 2048]` | `Q4_S` |
| `MXW_TENSOR_V_PROJ` | `22` | `model.layers.i.self_attn.v_proj.weight` | `[512, 2048]` | `Q4_S` |
| `MXW_TENSOR_O_PROJ` | `23` | `model.layers.i.self_attn.o_proj.weight` | `[2048, 2048]` | `Q4_S` |
| `MXW_TENSOR_GATE_PROJ` | `24` | `model.layers.i.feed_forward.w1.weight` | `[7680, 2048]` | `Q4_S` |
| `MXW_TENSOR_UP_PROJ` | `25` | `model.layers.i.feed_forward.w3.weight` | `[7680, 2048]` | `Q4_S` |
| `MXW_TENSOR_DOWN_PROJ` | `26` | `model.layers.i.feed_forward.w2.weight` | `[2048, 7680]` | `Q4_S` |
| **`MXW_TENSOR_POST_OPERATOR_NORM`** | **`30`** | `model.layers.i.post_operator_norm.weight` | `[2048]` | `FP32` |
| **`MXW_TENSOR_POST_FFN_NORM`** | **`31`** | `model.layers.i.post_ffn_norm.weight` | `[2048]` | `FP32` |
| **`MXW_TENSOR_ATTN_GATE_PROJ`** | **`32`** | `model.layers.i.self_attn.gate_proj.weight` | `[16, 2048]` | `FP32` *(tiny: 128 KiB/Layer; alt. `Q4_S`)* |
| **`MXW_TENSOR_CONV_IN_PROJ`** | **`33`** | `model.layers.i.conv.in_proj.weight` | `[6144, 2048]` | `Q4_S` |
| **`MXW_TENSOR_CONV_WEIGHT`** | **`34`** | `model.layers.i.conv.conv.weight` | `[2048, 7]` *(gesqueezed aus `[2048,1,7]`)* | `FP32` |
| **`MXW_TENSOR_CONV_OUT_PROJ`** | **`35`** | `model.layers.i.conv.out_proj.weight` | `[2048, 2048]` | `Q4_S` |
| `MXW_TENSOR_CONV_BIAS` *(opt.)* | `36` | `model.layers.i.conv.conv.bias` | `[2048]` | `FP32` |

Gesamtzahl Tensoren `LFM3-1.7B` (tied, ohne Conv-Bias): `1 (embed) + 1 (final_norm) + 13 × 10 (conv) + 11 × 14 (attn) = 286 Tensoren` (Header + Tabelle gepadded: `18.688 B`).

---

## 5. Exaktes Arena- & VRAM-Budget auf K620 (`<= 1.760 MiB`)

### 5.1 Gewichte (mit 256B-Alignment pro Tensor & Sub-Stream)

| Variante | `embed_tokens` | 13× Conv-Layer | 11× Attn-Layer | Gesamt Gewichte |
|---|---:|---:|---:|---:|
| **`Q4_S` + `emb=Q8_S` + `gate=FP32` (Default)** | `281.25 MiB` | `496.73 MiB` (`38.21`/L) | `379.87 MiB` (`34.53`/L) | **`1,157.85 MiB`** |
| `Q4_S` + `emb=Q8_S` + `gate=Q4_S` | `281.25 MiB` | `496.73 MiB` | `378.71 MiB` (`34.43`/L) | `1,156.69 MiB` |
| `Q4_S` + `emb=Q4_S` + `gate=FP32` | `156.25 MiB` | `496.73 MiB` | `379.87 MiB` | `1,032.85 MiB` |
| `Q4_S` + `emb=Q4_S` + `gate=Q4_S` | `156.25 MiB` | `496.73 MiB` | `378.71 MiB` | `1,031.69 MiB` |

### 5.2 Statische Runtime-Arena (Decode `B=1` + Chunked Prefill `C<=128`, INT8-KV + SWA-Ring-Buffer `W=256`, `R=512`)

- **Conv-State (`13 × 2048 × 6 × FP32`):** **`0.61 MiB`** (`638,976 B`, konstant für alle Kontextlängen!)
- **SWA-KV (`5 × 512 × 1,056 B`, Ring-Buffer `R = 512`, `slot = pos & 511`):** **`2.58 MiB`** (+1,29 MiB gegenüber `R = 256`; schützt vor Chunked-Prefill-Overwrite für Chunks bis `C <= 257`, insb. `C = 128`, da `[start_pos - 255 .. start_pos + C - 1]` gleichzeitig konfliktfrei im Ring liegen!)
- **State-Snapshot-Puffer (Rewind / `<think>`-Stripping im Multi-Turn-Chat):** **`1.90 MiB`** (`0.61 MiB` Conv-State + `1.29 MiB` aktive 256 SWA-Fenster-Slots; erlaubt verlustfreies Zurücksetzen auf das Turn-Ende ohne Re-Prefill!)
- **KV pro Token & Layer (INT8 symmetrisch + FP32-Scale pro Head):** `2 × 4 × (128 + 4) = 1,056 B`
- **Full-Attn-KV (`6 × ctx × 1,056 B`):** linear in `ctx`

| Kontext | Full-KV (INT8, 6L) | SWA-KV (Ring 512, 5L) | Conv-State | Snapshot | Scratchpad | **Arena (`emb=Q8_S`)** | **Headroom ≤ 1.760 MiB** | Arena (`emb=Q4_S`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4k (4096)** | `24.75 MiB` | `2.58 MiB` | `0.61 MiB` | `1.90 MiB` | `0.86 MiB` | **`1,188.56 MiB`** | **`+571.44 MiB`** | `1,062.40 MiB` |
| **8k (8192)** | `49.50 MiB` | `2.58 MiB` | `0.61 MiB` | `1.90 MiB` | `1.11 MiB` | **`1,213.56 MiB`** | **`+546.44 MiB`** | `1,087.40 MiB` |
| **16k (16384)** | `99.00 MiB` | `2.58 MiB` | `0.61 MiB` | `1.90 MiB` | `1.61 MiB` | **`1,263.56 MiB`** | **`+496.44 MiB`** | `1,137.40 MiB` |
| **32k (32768)** | `198.00 MiB` | `2.58 MiB` | `0.61 MiB` | `1.90 MiB` | `2.61 MiB` | **`1,363.56 MiB`** | **`+396.44 MiB`** | `1,237.40 MiB` |

> **Fazit:** Durch den hybriden Aufbau (nur 6 Full-Attention-Layer, `nKV=4`, konfliktfreier SWA-Ring-Buffer `W=256 / R=512`, 13 Conv-Layer mit 0,61 MiB State) passt **`LFM3-1.7B` selbst mit `emb=Q8_S`, `1,90 MiB` Rewind-Snapshot und 32k Kontext komfortabel in ~1.364 MiB Arena-VRAM** auf der Quadro K620!

### 5.3 Geplanter verlustfreier `QAD-Q4_0`-GGUF-Importpfad

Zusätzlich zum direkten Safetensors-Export (`BF16` → `Q4_S`) soll `tools/export_mxw.py` optional direkt aus `artifacts/lfm3-1.7b-qad-q4_0.gguf` importieren können:
- **Alle 153 `Q4_0`-Linears:** **verlustfreie Repackung `Q4_0` → `Q4_S`** (Blockgröße 32 identisch; `ggml Q4_0` FP16-Scale → exakt darstellbarer FP32-Scale, Nibble-Layout von Split-Half auf Little-Endian `uint32_t[4]` SoA umsortieren; `q` bleibt exakt `[0..15]`!).
- **`token_embd.weight` (`Q6_K`, 1 Tensor):** Dequantisierung in FP32 und Re-Quantisierung nach **`Q8_S`** (bzw. optional `Q4_S` für Minimal-VRAM).
- **Alle 133 `F32`-Tensoren (Norms + `shortconv.conv.weight`):** bit-identische Übernahme als `FP32` (GGUF `shortconv.conv.weight` `[7, 2048]` entspricht direkt dem Row-Major `[2048, 7]` in `.mxw` v2!).

---

## 6. Inferenz-Rechenvertrag (LFM3)

1. `x = dequant_row(embed_tokens, token_id)` (`[2048]`)
2. Für Layer `l = 0..23`:
   - `residual = x`
   - `xb = rms_norm(x, operator_norm[l], 1e-5)`
   - **Falls `conv`:**
     - `BCx = in_proj[l] @ xb` (`[6144]`), Split in `B = BCx[0:2048]`, `C = BCx[2048:4096]`, `x_in = BCx[4096:6144]`
     - `u = B * x_in`
     - Ring-/Shift-Buffer mit letzten `6` Werten (`state[0..5]` + aktuelles `u` als Position `6`)
     - `h[d] = sum_{k=0..6} w[d, k] * window[d, k]` (FP32)
     - `op_out = out_proj[l] @ (C * h)`
   - **Falls `full_attention` oder `sliding_attention`:**
     - `q = q_proj[l] @ xb` (`[16, 128]`), `k = k_proj[l] @ xb` (`[4, 128]`), `v = v_proj[l] @ xb` (`[4, 128]`)
     - Per-head `rms_norm` mit `q_norm[l]`, `k_norm[l]` (`eps = 1e-5`)
     - **Zero-Tail Partial RoPE (FP32, half-split):**
       - `rope_angles = int(partial_rotary_factor * head_dim) / 2` (`32` bei `full_attention`, `64` bei `sliding_attention`)
       - Für `j < rope_angles`: `inv_freq[j] = rope_theta^(-2j / head_dim)`; für `j >= rope_angles`: `inv_freq[j] = 0` (`cos=1, sin=0`).
     - GQA 4:1 (`kv_head = h / 4`), Skalierung `1 / sqrt(128)`, Softmax über `0..pos` (`full`) bzw. `max(0, pos - 255)..pos` (`sliding`).
     - `gate[h] = sigmoid((gate_proj[l] @ xb)[h])` (`xb` = **nach** `operator_norm`!)
     - `attn_out[h, :] *= gate[h]`
     - `op_out = o_proj[l] @ attn_out`
   - `x = residual + rms_norm(op_out, post_operator_norm[l], 1e-5)`
   - `ffn_in = rms_norm(x, ffn_norm[l], 1e-5)`
   - `ffn_out = w2[l] @ (silu(w1[l] @ ffn_in) * (w3[l] @ ffn_in))`
   - `x = x + rms_norm(ffn_out, post_ffn_norm[l], 1e-5)`
3. `x = rms_norm(x, embedding_norm, 1e-5)`
4. `logits = embed_tokens @ x` (`[128000]`)
