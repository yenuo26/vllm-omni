---
name: vllm-omni-perf-comparison-report
description: "Diagnose why a vLLM-Omni性能日报 (vLLM-Omni vs SGLang performance comparison) row looks empty when a nightly result file exists. Use when someone asks why a scene such as MiniCPM H100 duplexEval concurrency 8 has no data, and points at a result JSON under tests/dfx/perf/results/. Check whether that file was matched, which metric cells are actually blank, whether the artifact contains the displayed metric fields, and whether the other side failed a tight match such as concurrency."
---

# vLLM-Omni performance comparison: a cited result file is not the same as filled metric cells

Use this when a vLLM-Omni性能日报 row looks like it has no data, but a nightly result file for that scene exists.

Do not conclude that the file was ignored just because some cells in the row are blank. Check the matched artifact and each displayed metric separately.

## Worked example: MiniCPM H100 duplexEval concurrency 8

Question (2026-12-11): MiniCPM H100 的 8 并发为什么没数据？

Cited file:

`tests/dfx/perf/results/result_test_minicpmo_4_5_omni_duplex_eval_omni-duplex-eval_8_120_inna_outna_20261210-124331.json`

That file is the MiniCPM-o 4.5 H100 duplexEval concurrency-8 result. In the archived nightly tree it lives under:

`kanban/data/vllm_omni/buildkite_nightly_raw/20261210/tests/dfx/perf/results/`

It is Hardware `H100`, `max_concurrency` 8, `mean_duplex_busy_rtf` 0.52685.

Scene in the 2026-12-11 report: `MC-D8`, minicpm, GPU（H100）, duplexEval, traffic 「chunk 并发8」, deploy 「1GPU 3stage stage2 -> 2副本」.

Issue #192 metric text on that row:

「C1 对比：unit_lag_s.p90、unit_miss_rate，附完成/预期 unit 数；busy RTF 保留作 vLLM-Omni 诊断」

What the row actually showed:

| 指标 | vLLM-Omni | SGLang |
| --- | --- | --- |
| unit_lag_s.p90 | blank | blank |
| unit_miss_rate | blank | blank |
| 完成/预期 unit 数 | blank | blank |
| busy RTF | 0.5269 | blank |

备注: 「SGLang 为并发1，不是 8；SGLang 数据集为 omni-duplex-eval」

The cited file was matched as the vLLM-Omni artifact for `MC-D8`:

`buildkite_nightly_raw/20261210/tests/dfx/perf/results/result_test_minicpmo_4_5_omni_duplex_eval_omni-duplex-eval_8_120_inna_outna_20261210-124331.json`

So the file was not dropped. It filled busy RTF (0.5269, from `mean_duplex_busy_rtf` 0.52685).

The three comparison metrics stayed blank because the matched vLLM record does not contain those fields. Matching recorded:

- `matched vLLM record lacks unit_lag_s_p90`
- `matched vLLM record lacks unit_miss_rate`
- `matched vLLM record lacks units_completed_expected`
- `no fillable SGLang record`

The named perf JSON does not contain `unit_lag`, `unit_miss`, `units_completed`, `units_expected`, or `real_time_factor`.

SGLang is blank for a different reason: the closest SGLang duplex record is concurrency 1, not 8, so it is not a tight match for this row. The SGLang duplex file that did fill MiniCPM GPU concurrency 1 is a `result_test_sglang_minicpmo_duplex_eval_h100_c1_...` artifact, and that file has `unit_lag_s.p90`, `unit_miss_rate`, and `units_completed` / `units_expected`.

Nearby row `MC-D1` (MiniCPM GPU duplexEval concurrency 1) shows the contrast: SGLang unit_lag_s.p90 0.1771, unit_miss_rate 0.0000, 577/577, and vLLM busy RTF 0.5111. The vLLM unit metrics on `MC-D1` are also blank.

## How to diagnose a similar “没数据” question

1. Identify the report row: model, 机型, dataset, concurrency. Do not assume the whole row is empty.
2. Read each metric cell on that row. A filled diagnostic metric, such as busy RTF, means the side was matched.
3. Find the matched artifact in the report matching output. If it is the file the question cites, the file was used.
4. Open that artifact and check whether it contains the fields behind the blank cells. For the duplex unit comparison those fields are `unit_lag_s`, `unit_miss_rate`, `units_completed`, and `units_expected`.
5. For the other framework, check the 备注. A concurrency mismatch, such as 「SGLang 为并发1，不是 8」, means a nearby record exists but is not a tight match, so those cells stay blank.
6. Answer with the split: which cells came from the cited file, which cells are blank because the file lacks that metric, and which cells are blank because the other side did not tightly match.

## Do not

- Do not say the cited MiniCPM H100 duplexEval concurrency-8 file is missing from the day's data when `MC-D8` busy RTF was filled from it.
- Do not fill unit_lag_s.p90, unit_miss_rate, or 完成/预期 unit 数 from busy RTF or from another concurrency.
- Do not fill the SGLang concurrency-8 row from a concurrency-1 SGLang duplex record.
