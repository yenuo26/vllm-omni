# Email and archive

## Email

| Rule | Value |
|------|--------|
| Transport | Connected Gmail connector / send path |
| To | `wangyu382@huawei.com` only |
| Never | `zengchuang3@huawei.com`, HTML attachment, draft-review card send |
| Body | Styled HTML with inline styles and Outlook-safe `bgcolor`; preserve merged cells, gray unsupported cells, red/green deltas |
| Plain-text part | Short intro (item counts, measurement links, source one-liners) |
| Subject | Names `vLLM-Omni性能日报` and that day's data dates |

Standing daily send means **actually send**. Do not stop at a draft for human review unless the user explicitly changed that standing order.

If send fails, report the failure clearly. Still attempt archive of the standalone HTML unless the run was aborted.

## Archive

Target repo: `JiusiServe/omni-reviewbot`  
Branch: `main`  
Path: `kanban/data/vllm_omni/sglang_comparison_report/vLLM-Omni性能日报-YYYY-MM-DD.html`

Steps:

1. `git fetch` + fast-forward local `main`.
2. Copy **only** that day's standalone HTML into the path above.
3. Commit that file alone.
4. Push to `origin/main`.
5. Report path + commit SHA in the chat status.

Do **not** push:

- Other kanban data trees
- Temporary Hunyuan / issue #21905 scratch files
- Email body / plain-text sidecar files

If push fails, say so; do not claim archival completed.

## Chat delivery status

Always include:

- Report date and data dates used
- Filled vs blank counts, with breakdown **两边都有 / 仅 vLLM-Omni / 仅 SGLang**
- Whether email was sent (and to whom)
- Archive path and commit (or failure)
- Attach / link the standalone HTML in chat
