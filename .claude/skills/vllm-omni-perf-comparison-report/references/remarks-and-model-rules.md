# Remarks and model-specific rules

## 备注 wording

- vLLM-Omni mismatch / staleness notes start with 「vLLM-Omni …」. Never 「看板 …」.
- SGLang notes start with 「SGLang …」 (or the exact #403 official phrase when mapping unsupported cases).
- Card / stage mismatches state YAML/JSON-confirmed topology, for example 「2卡 3stage」. Never 「看板未记录卡数」.
- Map official **#403** wording without rewriting it.
- Re-read #403 every run. Do not use PR #402 or `comparison-scenario-remarks.json`.
- Do **not** apply #403 remarks to MiniMax H3 T2VA scenes (`MV-T1` / `N-MV-T1`).
- On a row whose data is empty, the 2026-12-14 empty-data remark below wins over these mismatch notes. On a duplexEval row where both sides have values, 「两侧指标不一致」 wins over both the mismatch notes and the empty-data sentence.

## Empty-data remarks (2026-12-14)

This newer rule wins over older remarks that wrote the concrete mismatch into `备注` when the row's data is empty. That includes 「vLLM-Omni …」 / 「SGLang …」 difference notes, 「几卡几stage」 notes, and traffic / concurrency / resolution difference text.

- Except for remark text that explicitly marks SGLang unsupported and is shown gray, and except for qwen3-tts and lingbot-world, remarks for rows whose data is empty should be 「用例运行失败，无性能结果」.
- Keep the explicit gray unsupported portions, including 「SG-LANG：未开async chunk，不支持icl计算」 and 「sglang npu无官方部署提供」.
- If a mixed remark also has other mismatch text, replace the non-kept part with 「用例运行失败，无性能结果」 and keep the gray unsupported sentence.
- qwen3-tts and lingbot-world keep their own remarks. The 2026-12-14 问题总结 records them as 用例未更新. Do not replace those remarks with the empty-data sentence.

## duplexEval both sides have values (2026-12-14)

- For a duplexEval row where both vLLM-Omni and SGLang have values, the remark is 「两侧指标不一致」.
- This overrides 「用例运行失败，无性能结果」 for those rows.
- On 2026-12-14 that applied to MiniCPM GPU concurrency 1 and MiniCPM NPU concurrency 1.
- Duplex rows where only one side has a value keep the empty-data remark rule.

## Duplex / playback (t243u)

- Do **not** write 「SG-LANG不支持playback.ack」 on duplexEval rows.
- Do **not** gray duplexEval solely because it is duplex.
- The duplex playback section was deleted from #403.
- Qwen3-Omni **NPU** still keeps 「sglang npu无官方部署提供」 and the corresponding gray cells. The 2026-12-14 empty-data rule keeps that gray sentence. If the same remark also has other mismatch text, replace the non-kept part with 「用例运行失败，无性能结果」.
- Duplex red marking (2026-12-14) is a cell color, not a 备注 change. See [sources-and-matching.md](sources-and-matching.md). Do not recolor the Vs cell because one side of a duplex metric is empty. When both sides of a duplexEval row have values, the remark is 「两侧指标不一致」 (section above), which wins over 「用例运行失败，无性能结果」.

## MiniCPM ICL

- 备注 must be exactly: 「SG-LANG：未开async chunk，不支持icl计算」
- This gray unsupported sentence is kept under the 2026-12-14 empty-data rule. Do not replace it with 「用例运行失败，无性能结果」. If the same remark also has other mismatch text, keep this sentence and replace the non-kept part.
- ICL value source: `mean_audio_icl_ms` only, including `0.0`
- Blank only when the field is missing / non-numeric
- Never use `stage_icl_ms` or `mean_itl_ms`

## Speculation and traffic contracts

- If speculation cannot be determined, **default on**.
- Explicit speculation-off must **not** fill a 投机 row, **except** when issue #192 「SG-LANG场景」 itself says SGLang 没开启投机 (MiniCPM NPU case).
- MiniCPM NPU SGLang card count follows 「SG-LANG场景」 / official `examples/configs/minicpm_o_npu.yaml` (= **1卡**), not vLLM 部署 **2卡**.
- MiniCPM GPU seed-tts chunk+投机 vLLM source: `test_minicpmo_4_5_cuda_async_seed_tts` (not default or async_prefix).
- MiniCPM NPU seed-tts chunk+投机 vLLM source: `test_minicpmo_4_5_a3_2card`.
- As of 2026-12-10, main uses Turn deploy `minicpmo_4_5_2device_turn.yaml`. When merging Turn YAML with the base platform, patch stages by `stage_id` instead of replacing the whole stage list. When 部署 names that Turn YAML and speculation/ngram is on, do **not** reject vLLM for prefix caching under chunk + 投机.

## Unsupported gray vs green vLLM cells

Gray `SGLang` / `Vs SGLang` = unsupported per live #403.

Historical rule t203u asked to paint filled vLLM-Omni metric cells green whenever those SGLang cells are gray. The delivered 2026-12-11 report does this for some unsupported rows (for example several Hunyuan cells) but leaves MiniCPM ICL vLLM values uncolored while SGLang cells are gray. Document the conflict; prefer the live generator behavior over inventing a uniform green rule. For duplexEval value cells covered by the 2026-12-14 duplex red marking, that red rule wins over this green note. Do not paint those one-sided duplex values green under t203u.
