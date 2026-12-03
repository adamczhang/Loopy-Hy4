# M4 v2 swap candidates

This is an unfrozen candidate list. Run the 158-item v1 probe first. If the reweighted m350 baseline is above 75%, use the per-family results to confirm the PM's scope. Prioritize families above 95% and inspect cap and format failures before treating any family as saturated.

| Current family | Deterministic replacement available now |
|---|---|
| Boolean expressions | Twelve conditional modular updates |
| Navigate | Fifteen heading-dependent turns and moves |
| Object counting | Count weight triples meeting both a range and divisibility rule |
| Penguins in a table | Recover positions from shuffled precedence constraints |
| Colored objects | Track tokens through eighteen swaps |
| Temporal sequences | Complete a deeply nested mixed-bracket prefix |

Additional curated candidates can replace some held-out slots one for one. For numeric math, shortlist November 2026 HMMT individual or tiebreaker items with official single numeric solutions and verify each gold independently. Use AIME 2026 only as a recency improvement over MATH 2021. Verify release dates before making claims about pretraining exposure. [HMMT problem archive](https://www.hmmt.org/www/archive/problems), [MAA 2026 contests](https://maa.org/news/2026-usamo-and-usajmo-invitations-determined/).

For harder code, shortlist late 2026 Codeforces or ICPC contests with unique stdout, runnable reference Python and at least four independent edge and stress cases. Skip interactive, construction and float tasks unless a verified checker is available. Use the official judge and source date to vet input limits. [Codeforces official contest index](https://codeforces.com/contests), [November 2026 ICPC regional editorial](https://codeforces.com/gym/106840/attachments/download/40941/2026-bbrc-regional-en-tutorial.pdf).

The replacement script is available now and has no default action. Each `--family` is an explicit selection. It keeps probe and held-out sizes, builds half A, records dropped IDs, rechecks tokenizer eligibility and rebuilds the prompt pool against both generations of evaluation data. It publishes the new directory only when the build succeeds.

```bash
# Use the variables from RUNBOOK.md and list only the families the PM approves.
"$PY" -m loop_data.refreeze --original "$OUT" --output "$OUT/../m4-prep-v2" \
  --family boolean_expressions --family reasoning_about_colored_objects \
  --pool-cache .cache/data/sources --tokenizer-dir "$TOK" \
  --exclude "$OUT/../m2-runner/probes.jsonl" --exclude "$OUT/betterbench-exclusions.jsonl"
(cd "$OUT/../m4-prep-v2" && sha256sum -c SHA256SUMS)
```

Optional `--recent-items vetted.jsonl` accepts rows with `id`, `stem`, `bucket`, `difficulty`, `source` (repo, revision, path, license and URL when applicable), and `check`. Math requires `{"kind":"math","answer":"<numeric>"}`. Code requires `{"kind":"code","cases":[["stdin","stdout"], ...]}` and a `reference` Python string that passes the sandboxed cases. Supply only independently vetted material. Source URLs and hashes should attest to release dates. Fresh procedural prompts have known golds but share templates. Measure headroom on the v2 probe and keep the nominal power caveat about within-family correlation.
