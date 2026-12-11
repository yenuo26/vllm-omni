# Remarks and model-specific rules

## 备注 wording

- vLLM-Omni mismatch / staleness notes start with 「vLLM-Omni …」. Never 「看板 …」.
- SGLang notes start with 「SGLang …」 (or the exact #403 official phrase when mapping unsupported cases).
- Card / stage mismatches state YAML/JSON-confirmed topology, for example 「2卡 3stage」. Never 「看板未记录卡数」.
- Map official **#403** wording without rewriting it.
- Re-read #403 every run. Do not use PR #402 or `comparison-scenario-remarks.json`.
- Do **not** apply #403 remarks to MiniMax H3 T2VA scenes (`MV-T1` / `N-MV-T1`).

## Duplex / playback (t243u)

- Do **not** write 「SG-LANG不支持playback.ack」 on duplexEval rows.
- Do **not** gray duplexEval solely because it is duplex.
- The duplex playback section was deleted from #403.
- Qwen3-Omni **NPU** still keeps 「sglang npu无官方部署提供」 and the corresponding gray cells.

## MiniCPM ICL

- 备注 must be exactly: 「SG-LANG：未开async chunk，不支持icl计算」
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

Historical rule t203u asked to paint filled vLLM-Omni metric cells green whenever those SGLang cells are gray. The delivered 2026-12-11 report does this for some unsupported rows (for example several Hunyuan cells) but leaves MiniCPM ICL vLLM values uncolored while SGLang cells are gray. Document the conflict; prefer the live generator behavior over inventing a uniform green rule.
