---
name: vllm-omni-perf-comparison-report
description: "Generate, email, and archive the daily vLLM-Omni性能日报 (vLLM-Omni vs SGLang performance comparison). Use when the daily-vllm-omni routine fires, or when someone asks to produce, regenerate, send, or archive that day's 性能日报 HTML. Covers reading issue #192 scenes, filling from buildkite_nightly_raw and framework_comparison, applying #403 gap remarks, sending Gmail HTML to wangyu382@huawei.com, and pushing the standalone HTML to omni-reviewbot sglang_comparison_report/. Also covers diagnosing blank metric cells when a nightly result file exists."
---

# vLLM-Omni性能日报 (generate → email → archive)

Standing daily workflow for the vLLM-Omni vs SGLang performance comparison report.
Default schedule is **08:00 Asia/Shanghai**. The report date is that day's Asia/Shanghai calendar date.

**Output filename:** `vLLM-Omni性能日报-YYYY-MM-DD.html`

Delivered format examples (structure only — do not hardcode their numbers as rules):

- Standalone HTML: `vLLM-Omni性能日报-YYYY-MM-DD.html`
- Email HTML body (inline styles / Outlook-safe `bgcolor`): keep merged cells, gray unsupported cells, ±5% red/green deltas, and duplex worse styling (`class="worse"`)
- 问题总结, when that day's report has one: after the header and before 配置对照表, in both the standalone HTML and the email body
- Plain-text part: short intro with item counts and measurement links

If source data has not changed, **still regenerate**, **still send**, and **still archive** that day's file. Never reuse a previous day's HTML. Never invent numbers.

## Generator script

The current generator is the **local report script when present** on the machine that runs this workflow. It is not vendored in this skill.

Do **not** treat older workspace copies (for example a Dec 2026-12-07 `generate_report.py`) as current. A current generator must implement at least:

- SGLang fill window: report day **or previous calendar day** (Asia/Shanghai), not a rolling 48 hours
- No duplexEval 「SG-LANG不支持playback.ack」 phrase (playback section removed from #403)
- Live #192 duplex metric mapping (`unit_lag_s.p90` / `unit_miss_rate` / units for MiniCPM; `real_time_factor.p90` / reply count for Qwen3-Omni; busy RTF kept as vLLM-Omni diagnostic)
- Duplex red marking (2026-12-14): in a duplexEval scene, a filled vLLM-Omni or SGLang value with no value on the other side of that same metric uses the same worse styling (`#b42318` on `#fdecea`, class `worse`). Do not recolor the Vs cell for this reason. This is separate from the ±5% worse/better coloring.
- Empty-data and duplex remarks (2026-12-14): for a row whose data is empty, 备注 is 「用例运行失败，无性能结果」, except gray SGLang-unsupported sentences (including 「SG-LANG：未开async chunk，不支持icl计算」 and 「sglang npu无官方部署提供」) and except qwen3-tts and lingbot-world. A mixed remark keeps the gray unsupported sentence and replaces the other mismatch text with that empty-data sentence. A duplexEval row where both sides have values uses 「两侧指标不一致」, which wins over the empty-data sentence. A duplex row with only one side filled keeps the empty-data remark.

If the script is missing or clearly stale, follow this skill as the procedure and say so in the status note. Do not invent a path that does not exist. Do not change the generator as part of ordinary daily runs unless the user explicitly asks.

## Agent quick path

1. **Pull sources** — fast-forward `JiusiServe/omni-reviewbot` `main`. Sync deploy/card confirmation checkout `/workspace/vllm-omni-main-tip` (or equivalent) to **latest** `vllm-omni` `origin/main`. Never confirm cards/replicas from a stale local checkout.
2. **Read live issues (every run)** — current body of `JiusiServe/vllm-omni-project-manage` **#192** (scenes only). Current body of `JiusiServe/omni-reviewbot` **#403** (gap remarks). Do **not** use PR #402 or `comparison-scenario-remarks.json`.
3. **Generate** — produce `vLLM-Omni性能日报-YYYY-MM-DD.html` for today's Asia/Shanghai date, plus email HTML body and short plain-text intro.
4. **Email** — send through connected Gmail **only** to `wangyu382@huawei.com`. Styled HTML in the body; never attach the HTML; never send via a draft review card; never CC `zengchuang3@huawei.com`.
5. **Archive** — commit and push **only** that day's standalone HTML to `JiusiServe/omni-reviewbot` `main` at `kanban/data/vllm_omni/sglang_comparison_report/`. Fast-forward first. Do not push other kanban data or temporary Hunyuan files.
6. **Chat status** — deliver the standalone HTML with data dates, filled vs blank counts (including vLLM-only and SGLang-only), whether email was sent, archive path and commit. If send or push fails, say so.

## Sources (strict)

| Side | Allowed source | Forbidden |
|------|----------------|-----------|
| Scene rows / front columns | Live body of project-manage **#192** | Cached copies, old JSON scene lists |
| vLLM-Omni values | `kanban/data/vllm_omni/buildkite_nightly_raw` only | `framework_comparison`, local_nightly_raw |
| SGLang values | `kanban/data/vllm_omni/framework_comparison` only | `buildkite_nightly_raw` |
| Gap / unsupported remarks | Live body of omni-reviewbot **#403** | PR #402, `comparison-scenario-remarks.json` |

Include **every** high-priority scene from #192. Keep GPU and NPU SGLang scenarios separate.

Front columns follow #192 wording, in order:

`模型`, `Owner`, `机型`, `部署`, `SG-LANG场景`, `数据集`, `流量设置`, then `指标`, `vLLM-Omni`, `SGLang`, `Vs SGLang`, `备注`

No `状态` column.

Details: [references/sources-and-matching.md](references/sources-and-matching.md)

## Data day and fill windows

- A nightly file's **data day** is the Asia/Shanghai date of the **omni-reviewbot commit that archived it**, not the UTC folder name. Nightly sync names `buildkite_nightly_raw` folders with the UTC date, so a morning Asia/Shanghai sync can land in the previous UTC day's folder.
- **vLLM-Omni** value cells: **same-day only** (report day's Asia/Shanghai data day).
- **SGLang** value cells: latest tightly matching `framework_comparison` SGLang record whose Asia/Shanghai data day is the **report day or the previous calendar day**. Not a rolling 48 hours. Do not use older SGLang records.
- Exception (2026-12-14): when the user points to a specific Buildkite build and asks to fill missing MiniMax-H3-Image cells from it, use that build's artifacts even if the archived nightly match is from an earlier data day. Do not apply this exception to other rows, and do not replace already-filled edit rows unless the user asks.
- Sides fill **independently**. Presence on one side never hides the other.

## Tight match

Match model family, 机型, dataset, card count, traffic variant, concurrency, resolution/steps/frames/fps.

- Hardware `910` and `A3` / `Atlas A3` count as **910C**; `910B` does not.
- `single_device` and `single_gpu` are the same 1-card config.
- Confirm card count from tests JSON + deploy YAML, not filename tokens.
- If traffic / concurrency / resolution differs, leave that side blank. When the row still has data and is not covered by the 2026-12-14 empty-data or duplex remark rules, write the concrete difference in `备注`. For a row whose data is empty, the 2026-12-14 empty-data remark wins over that difference text.

## Coloring and blanks

- `|Vs%| ≤ 5%` inclusive → **持平**, no red/green.
- Beyond 5%: worse red (`#b42318` / `#fdecea`); better green (`#17663a` / `#eaf6ee`).
- Duplex red marking (2026-12-14), separate from the ±5% rule: in duplexEval scenes, when a filled vLLM-Omni or SGLang value has no value on the other side of that same metric, mark that filled value red with the same worse styling (`#b42318` on `#fdecea`, class `worse`). Do not recolor the Vs cell for this reason.
- One-sided scenes are **无对照数据** but still show the available side.
- Missing values are **blank**, not `--` or `N/A`.
- Gray `SGLang` / `Vs SGLang` means SGLang unsupported per live **#403**.

**t203u conflict note:** rule text asks that when a scene's SGLang and Vs SGLang cells are grayed as unsupported, filled vLLM-Omni metric value cells be marked green. The delivered `vLLM-Omni性能日报-2026-12-11.html` applies green on some unsupported rows (for example several Hunyuan cells) but **not** on MiniCPM ICL unsupported rows (vLLM values stay uncolored). Prefer matching the live generator's current behavior; do not invent a new green rule that the delivered report does not implement consistently. Call out the conflict if asked. For duplexEval value cells covered by the 2026-12-14 duplex red marking, that red rule wins over this green note. Do not paint those one-sided duplex values green under t203u.

## Headers and fonts

Headers:

- No timezone/location labels.
- Do not show measurement clock times in headers or inside the table.
- **最新 vLLM-Omni 测量**: GPU `vllm-omni` and NPU `vllm-omni-npu-ci` Buildkite links plus each build's git commit.
- **最新 SGLang 测量**: SGLang Buildkite build link, SGLang version(s), and `sglang-omni` commit. If both speech/LLM package version and diffusion `server_revision` exist, list both. Never treat `1.0.0` as the sglang-omni SHA.
- Do **not** show 「对比数据同步 commit」.

Fonts:

| Element | Size |
|---------|------|
| Body | 17px |
| Title | 24px |
| Section heading | 20px |
| Table | 15px |
| Table timestamp cells | 13px |
| Secondary | 14px |

Cell padding: `8px 10px`.

## 问题总结 (2026-12-14)

On 2026-12-14 the user asked to add a 问题总结 at the start of the report, after the header and before 配置对照表, in both the standalone HTML and the email body.

Revised text used for that report:

1. lingbot world/qwen3-tts用例未更新
2. vllm-omni和sglang两侧全双工性能指标对应不上
3. 其他无数据为用例运行失败：vllm-omni侧对应问题为#12224 #12223

This is the summary used for the 2026-12-14 report. Do not copy it unchanged onto every future day unless the user later says so. If the 2026-12-14 report is regenerated, keep this summary.

## Remarks and model-specific rules

See [references/remarks-and-model-rules.md](references/remarks-and-model-rules.md). Critical highlights:

- vLLM-Omni mismatch notes start with 「vLLM-Omni …」, never 「看板」. SGLang notes say 「SGLang …」.
- Card/stage mismatch states YAML/JSON-confirmed 几卡几stage; never 「看板未记录卡数」.
- Map official #403 wording without rewriting it. Do **not** apply #403 remarks to MiniMax H3 T2VA (`MV-T1` / `N-MV-T1`).
- **t243u:** do **not** write 「SG-LANG不支持playback.ack」 on duplexEval rows. Do not gray duplexEval solely because it is duplex. Qwen3-Omni NPU still keeps 「sglang npu无官方部署提供」 and that gray.
- MiniCPM ICL 备注 must be exactly 「SG-LANG：未开async chunk，不支持icl计算」. ICL from `mean_audio_icl_ms` (including `0.0`); blank only if missing. Never `stage_icl_ms` / `mean_itl_ms`. The 2026-12-14 empty-data rule does not replace this gray sentence.
- Empty-data remarks (2026-12-14). This newer rule wins over older mismatch 备注 text on rows whose data is empty, including 「vLLM-Omni …」 / 「SGLang …」 difference notes, 「几卡几stage」 notes, and writing the concrete traffic / concurrency / resolution difference into `备注`. Except for remark text that explicitly marks SGLang unsupported and is shown gray, and except for qwen3-tts and lingbot-world, those remarks are 「用例运行失败，无性能结果」. Keep the explicit gray unsupported portions, including 「SG-LANG：未开async chunk，不支持icl计算」 and 「sglang npu无官方部署提供」. If a mixed remark also has other mismatch text, replace the non-kept part with 「用例运行失败，无性能结果」 and keep the gray unsupported sentence.
- duplexEval both sides have values (2026-12-14): the remark is 「两侧指标不一致」. This overrides 「用例运行失败，无性能结果」 for those rows. On 2026-12-14 that applied to MiniCPM GPU concurrency 1 and MiniCPM NPU concurrency 1. Duplex rows where only one side has a value keep the empty-data remark rule.
- Speculation defaults **on** when undetermined. Explicit speculation-off must not fill a 投机 row, except when #192 「SG-LANG场景」 itself says SGLang 没开启投机 (MiniCPM NPU).
- MiniCPM NPU SGLang card count follows 「SG-LANG场景」 (official `minicpm_o_npu.yaml` = 1卡), not vLLM 部署 2卡.
- MiniCPM GPU seed-tts chunk+投机 vLLM source: `test_minicpmo_4_5_cuda_async_seed_tts`. MiniCPM NPU seed-tts chunk+投机: `test_minicpmo_4_5_a3_2card`.
- As of 2026-12-10, main uses Turn deploy `minicpmo_4_5_2device_turn.yaml`; when merging Turn YAML with the base platform, patch stages by `stage_id` instead of replacing the stage list. When 部署 names that Turn YAML and speculation/ngram is on, do not reject vLLM for prefix caching under chunk + 投机.
- MiniMax-H3-Image: backfill missing width/height/steps from the artifact filename when formal records have nulls. Do not invent 4-card or NPU SGLang fills when FC only has 1-card H100.
- MiniMax-H3-Image missing cells (2026-12-14): when the user points to a specific Buildkite build and asks to fill missing MiniMax-H3-Image data from it, take the corresponding artifacts from that build and fill the missing cells, even if the archived nightly match is from an earlier data day. On 2026-12-14 the missing GPU H100 1-card random T2I vLLM-Omni cells (MM1-T1 and MM1-T16) were filled from `vllm/vllm-omni` build 22446. Do not replace already-filled edit rows unless the user asks. A later archived copy of the same day's report can still be the morning version, so check the latest generated HTML rather than the 08:31 archive when judging whether those cells are filled.

## Duplex metrics (current #192 prose)

- **MiniCPM:** 「C1 对比：unit_lag_s.p90、unit_miss_rate，附完成/预期 unit 数；busy RTF 保留作 vLLM-Omni 诊断」
- **Qwen3-Omni:** 「C1 对比：real_time_factor.p90，附有效 reply 数；busy RTF 保留作 vLLM-Omni 诊断」

If live #192 metric prose is unmapped, generation can fail — read the live issue and map new metric wording rather than silently dropping scenes. Do not change the generator unless the user asks.

## Email

Details: [references/email-and-archive.md](references/email-and-archive.md)

- Connected Gmail only; recipient **only** `wangyu382@huawei.com`.
- Subject names the report and that day's data dates.
- HTML body with inline styles / `bgcolor`; plain-text part = short intro. Preserve duplex worse styling (`class="worse"`) along with the ±5% red/green deltas.
- When the report has a 问题总结, put it in the email HTML body in the same place as the standalone HTML: after the header and before 配置对照表. The 2026-12-14 wording is recorded above; keep it if that day's report is regenerated. Do not copy that wording onto later days unless the user says so.
- Standing daily send means **actually send**, not draft-for-review.
- Never attach the HTML file.

## Archive

After a successful send (or when archive is still required after reporting a send failure — still attempt archive unless the user stopped the run):

1. Fast-forward local `omni-reviewbot` `main`.
2. Copy only `vLLM-Omni性能日报-YYYY-MM-DD.html` into `kanban/data/vllm_omni/sglang_comparison_report/`.
3. Commit that file alone; push to `origin/main`.
4. Report archive path + commit SHA. Do not push other kanban data.

## Troubleshooting blank cells

When a row looks empty but a nightly result JSON exists, do not conclude the file was ignored. See [references/troubleshooting-blank-metrics.md](references/troubleshooting-blank-metrics.md) (worked example: MiniCPM H100 duplexEval concurrency 8).

## Do not

- Do not merge this skill into the `skills` branch yourself unless asked; keep updates on the feature PR branch.
- Do not edit GitHub issues as part of this workflow.
- Do not regenerate/resend/re-archive when the user only asked to document the skill.
- Do not invent numbers, reuse yesterday's HTML, or fill from the wrong source tree.
- Do not CC or send to `zengchuang3@huawei.com`.
- Do not attach HTML to email or send via draft review card.
- Do not show 「对比数据同步 commit」 or measurement clock times in the table/headers.
