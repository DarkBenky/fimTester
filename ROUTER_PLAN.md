# Router plan

Router: `llama_model_router.py` on `:8013`. Dashboard: `:8013/dashboard`.

## Models

| role | model | judge /10 | median | notes |
|---|---|---|---|---|
| main chat | Qwen 3.8 Next Flash | - | - | 3090, unloads after 30 min idle |
| secondary chat | qwen4-35b-a3b | 2.82 | 836 ms | Strata, one request at a time |
| FIM primary | Ornith-1.5-9B + FIM LoRA | 5.03 | 899 ms | port 8030 through the 8031 capture proxy |
| FIM future | Qwen2.5-Coder-3B full FT, CPU | 5.00 | - | 440-hole suite, not wired yet |

Judge numbers come from the same judge model on the 425-hole corpus, see
`data/summary.csv`.

## States

- available: engine answers `/health` and its slot is free
- busy: slot taken, Strata serves one request at a time
- loading: unit started, `/health` not yet 200
- off: unit inactive or model unloaded

## GPU placement, existing logic

- fast mode: qwen4 on the 3090 (15.9 GB), 3060 free
- shared mode: main on the 3090 (21.2 GB), qwen4 on the 3060 (10.9 GB)
- Ornith lives on the 3060 (11.5 GB). It fits next to nothing: the 3060 holds
  either qwen4 or Ornith, never both
- so in shared mode Ornith is a recovery path only, reachable when the qwen4
  engine is absent and Ornith was started on the freed card

## Routing for /infill, today

```
/infill
  |
  +-- qwen4 slot free?   -- yes --> qwen4           reason=infill
  |                        no
  +-- Ornith healthy?    -- yes --> Ornith          reason=infill-ornith
  |                        no
  +-- wait INFILL_WAIT_S (5 s), then 503            reason=infill-drop
```

`relay_infill` loops every 150 ms. qwen4 always wins when idle, so Ornith only
answers while qwen4 is busy or loading.

## Routing for /infill, future

fast mode, qwen4 on the 3090:

```
/infill
  |
  +-- Ornith available?          -- yes --> Ornith        better FIM model
  |                                no
  +-- CPU Qwen2.5-Coder-3B?      -- yes --> CPU 3B        (future) keeps the GPU free
  |                                no
  +-- qwen4 available?           -- yes --> qwen4         thinking off, fast, weaker
  |                                no
  +-- wait INFILL_WAIT_S, then drop with 503
```

shared mode, qwen4 on the 3060:

```
/infill
  |
  +-- CPU Qwen2.5-Coder-3B?      -- yes --> CPU 3B        (future) first, keeps the 3060 free
  |                                no
  +-- qwen4 available?           -- yes --> qwen4
  |                                no
  +-- Ornith available?          -- yes --> Ornith        recovery: qwen4 engine absent
  |                                no
  +-- wait, then drop
```

## Rules

- Order comes from `router.mode`, never from a second flag that can disagree
  with placement
- Infill never goes to an API model
- Infill waiting never cancels a running chat
- Infill waits at most `INFILL_WAIT_S`, then is dropped; the editor retries on
  the next keystroke
- Fallback triggers on transport failure only: probe down, non-200, timeout
- An empty answer from Ornith is not a failure, no second call
- The qwen4 fallback always runs with thinking off
- The CPU model, when it exists, is a normal candidate in the list

## Known defects in the current code

1. Ornith almost never answers, because an idle qwen4 always takes the request
2. The Ornith leg drops the line being typed: `zeta_proxy.py` reads
   `input_prefix` and ignores `prompt`, the same bug already fixed for qwen4
3. The Ornith leg cannot fall back: `relay_local` streams to the client while
   reading, so a failure is already half-sent
4. The order is hardcoded and ignores placement

## Code changes, all in llama_model_router.py

1. `ornithFirst()` returning `router.mode != "shared"`, the same expression
   `ensure_qwen4` already uses
2. `relay_infill` becomes an ordered candidate list per mode
3. Ornith leg buffered: read status and body, check, then respond
4. `prompt` merged into `input_prefix` before the proxy
5. Reasons: `infill-ornith`, `infill-cpu`, `infill-qwen4-fallback`,
   `infill-drop` with `wait_ms`

## Logging

- Every request is logged with the routing reason and `model_served`
- Dropped infill is logged with the wait time
- The dashboard splits the reasons with no new columns

## Verification

- unit: order test for fast and shared, no network
- e2e: Ornith up answers; probe forced down falls back to qwen4
- 425-hole rerun through `:8013/infill`, compare 5.03 (Ornith) and 2.82 (qwen4)
