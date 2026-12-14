# Sources and matching

## Pull order (every run)

1. Fast-forward `JiusiServe/omni-reviewbot` `main` so `kanban/data/vllm_omni/buildkite_nightly_raw` and `framework_comparison` are current.
2. Sync the deploy/card confirmation checkout to latest `vllm-omni` `origin/main` (commonly `/workspace/vllm-omni-main-tip`). Confirm card counts and stage topology from that tip's tests JSON + deploy YAML. Never use a stale local checkout for 「几卡几stage」.

## Issue #192 scenes

- Read the **current** issue body every run.
- Include every high-priority scene.
- Front-column text follows the issue wording (`模型`, `Owner`, `机型`, `部署`, `SG-LANG场景`, `数据集`, `流量设置`).
- `流量设置` is the **vLLM traffic intent**.
- `SG-LANG场景` is the **SGLang-side contract** when the two differ (for example MiniCPM NPU speculation / card count).
- Keep GPU and NPU SGLang scenarios as separate rows/blocks; do not merge them.

## Data day

Nightly sync writes `buildkite_nightly_raw/<UTC-YYYYMMDD>/…`. A morning Asia/Shanghai sync can place today's archived artifacts under **yesterday's UTC** folder.

Treat a nightly file's data day as the Asia/Shanghai date of the **omni-reviewbot commit that archived it**, not the folder name.

## Fill windows

| Side | Window |
|------|--------|
| vLLM-Omni | Same Asia/Shanghai data day as the report date only |
| SGLang | Latest tight match whose Asia/Shanghai data day is the report day **or the previous calendar day** |

Do not use a rolling 48-hour window. Do not fall back to older SGLang records.

Exception (2026-12-14): when the user points to a specific Buildkite build and asks to fill missing MiniMax-H3-Image cells from it, use that build's artifacts even if the archived nightly match is from an earlier data day. Do not apply this exception to other rows. See MiniMax-H3-Image missing cells below.

## Independent sides

Fill each side when a tight match exists. Do not blank a filled side because the other side is missing. One-sided rows still display the available values and count as **无对照数据** for Vs / 差于 / 优于 / 持平 aggregates.

## Tight-match checklist

Require agreement on:

- Model family
- 机型 (with 910 / A3 / Atlas A3 → 910C; 910B distinct)
- Dataset
- Card count (from JSON + YAML, not filename tokens; `single_device` ≡ `single_gpu` ≡ 1 card)
- Traffic variant (chunk / async / speculative intent as defined by the row)
- Concurrency
- Resolution / steps / frames / fps when the scene uses them

On mismatch: leave **that side** blank. When the row still has data and is not covered by the 2026-12-14 empty-data or duplex remark rules, put the concrete difference in `备注`. For a row whose data is empty, the 2026-12-14 empty-data remark wins over that difference text. See [remarks-and-model-rules.md](remarks-and-model-rules.md).

## MiniMax-H3-Image null geometry

When formal `framework_comparison` / nightly records have null width/height/steps, backfill those fields from the artifact filename when the filename carries them. Still do not invent 4-card or NPU SGLang fills when framework_comparison only has 1-card H100.

## MiniMax-H3-Image missing cells (2026-12-14)

When the user points to a specific Buildkite build and asks to fill missing MiniMax-H3-Image data from it, take the corresponding artifacts from that build and fill the missing cells, even if the archived nightly match is from an earlier data day. This is a user-directed fill of those missing cells. It does not widen the standing same-day vLLM window for other rows.

On 2026-12-14 the missing GPU H100 1-card random T2I vLLM-Omni cells (MM1-T1 and MM1-T16) were filled from `vllm/vllm-omni` build 22446.

- Do not replace already-filled edit rows unless the user asks.
- A later archived copy of the same day's report can still be the morning version. When judging whether those cells are filled, check the latest generated HTML rather than the 08:31 archive.

## Duplex metric fields

Map live #192 metric prose. Current wording:

### Duplex red marking (2026-12-14)

In duplexEval scenes, when a filled vLLM-Omni or SGLang value has no value on the other side of that same metric, mark that filled value red with the same worse styling (`#b42318` on `#fdecea`, class `worse`). Do not recolor the Vs cell for this reason. This is separate from the ±5% worse/better coloring. For those one-sided duplexEval value cells, this red rule wins over the unresolved t203u green-on-unsupported note.

Remark text for these rows is separate: both sides filled → 「两侧指标不一致」; only one side filled → the empty-data remark. See [remarks-and-model-rules.md](remarks-and-model-rules.md).

### MiniCPM duplexEval

- Compare: `unit_lag_s.p90`, `unit_miss_rate`, plus 完成/预期 unit 数
- Keep busy RTF as vLLM-Omni diagnostic only

### Qwen3-Omni duplexEval

- Compare: `real_time_factor.p90`, plus 有效 reply 数
- Keep busy RTF as vLLM-Omni diagnostic only

If a matched artifact lacks a displayed field, leave that cell blank — do not derive it from another metric or another concurrency.
