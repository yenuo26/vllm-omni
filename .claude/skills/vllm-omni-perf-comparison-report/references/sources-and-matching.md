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

On mismatch: leave **that side** blank; put the concrete difference in `备注`.

## MiniMax-H3-Image null geometry

When formal `framework_comparison` / nightly records have null width/height/steps, backfill those fields from the artifact filename when the filename carries them. Still do not invent 4-card or NPU SGLang fills when framework_comparison only has 1-card H100.

## Duplex metric fields

Map live #192 metric prose. Current wording:

### MiniCPM duplexEval

- Compare: `unit_lag_s.p90`, `unit_miss_rate`, plus 完成/预期 unit 数
- Keep busy RTF as vLLM-Omni diagnostic only

### Qwen3-Omni duplexEval

- Compare: `real_time_factor.p90`, plus 有效 reply 数
- Keep busy RTF as vLLM-Omni diagnostic only

If a matched artifact lacks a displayed field, leave that cell blank — do not derive it from another metric or another concurrency.
