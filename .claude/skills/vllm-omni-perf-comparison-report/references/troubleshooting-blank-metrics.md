# Troubleshooting: cited result file but blank metric cells

A vLLM-Omni性能日报 row can look empty even when a nightly result JSON for that scene exists. Do not conclude the file was ignored until you check the matched artifact and each displayed metric separately.

## Worked example: MiniCPM H100 duplexEval concurrency 8

Question (2026-12-11): MiniCPM H100 的 8 并发为什么没数据？

Cited file:

`tests/dfx/perf/results/result_test_minicpmo_4_5_omni_duplex_eval_omni-duplex-eval_8_120_inna_outna_20261210-124331.json`

In the archived nightly tree:

`kanban/data/vllm_omni/buildkite_nightly_raw/20261210/tests/dfx/perf/results/`

Scene: `MC-D8`, minicpm, GPU（H100）, duplexEval, traffic 「chunk 并发8」.

Issue #192 metrics on that row: unit_lag_s.p90, unit_miss_rate, 完成/预期 unit 数; busy RTF kept as vLLM-Omni diagnostic.

What the row showed:

| 指标 | vLLM-Omni | SGLang |
| --- | --- | --- |
| unit_lag_s.p90 | blank | blank |
| unit_miss_rate | blank | blank |
| 完成/预期 unit 数 | blank | blank |
| busy RTF | 0.5269 | blank |

备注: 「SGLang 为并发1，不是 8；SGLang 数据集为 omni-duplex-eval」

That 备注 is what the 2026-12-11 report showed. From 2026-12-14, a duplexEval row where only one side has a value keeps the empty-data remark 「用例运行失败，无性能结果」. That newer rule wins over writing the concurrency or dataset difference into `备注`. Gray SGLang-unsupported sentences stay. The cell-level diagnosis below is unchanged.

The cited file **was** matched. It filled busy RTF from `mean_duplex_busy_rtf`. The three comparison metrics stayed blank because the vLLM artifact lacks those fields. SGLang stayed blank because the closest SGLang duplex record is concurrency 1, not a tight match for concurrency 8.

Nearby row `MC-D1` (concurrency 1) shows SGLang unit metrics filled, while vLLM unit metrics on that row are also blank for the same missing-field reason.

## Diagnosis checklist

1. Identify the report row: model, 机型, dataset, concurrency. Do not assume the whole row is empty.
2. Read each metric cell. A filled diagnostic metric (for example busy RTF) means that side was matched.
3. Find the matched artifact in the generator matching output. If it is the cited file, the file was used.
4. Open the artifact and check whether it contains the fields behind the blank cells.
5. For the other framework, read `备注` and the matched artifact. A concurrency mismatch means a nearby record exists but is not a tight match. From 2026-12-14, the displayed 备注 on a one-sided duplexEval row is 「用例运行失败，无性能结果」 rather than that difference text; use the artifact and the tight-match check to explain the blank cells.
6. Answer with the split: which cells came from the cited file, which are blank because the file lacks that metric, and which are blank because the other side did not tightly match.

## Do not

- Do not say the cited file is missing from the day's data when a diagnostic metric was filled from it.
- Do not fill unit / RTF comparison metrics from busy RTF or from another concurrency.
- Do not fill an SGLang concurrency-N row from a concurrency-M record.
