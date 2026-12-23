# Qwen4 tiered-QSA baseline manifest (PR-00)

## Scope

`tools/test_qsa_baseline.py` is the PR-00 baseline validator and manifest builder for `basalt-bench -o json`.
It is a Python evidence tool: no engine, runtime, kernel or default path changes, and no measurements or
performance claims are included here.

## What the builder accepts

One `BaselineRow` represents one attempt. It is constructed through `BaselineRow.observe(spec, observation)`
or `ManifestBuilder.add(spec, observation)` from:

- a successful `basalt-bench -o json` report on stdout with exit code 0, the captured perf args and explicit
  fixture SHA256 captures;
- a refused preflight with a reason from the finite `BASELINE_REFUSAL_ALLOWLIST` and empty output. The refusal
  may exit 0 or nonzero;
- a failed attempt with a nonzero exit code and a captured diagnostic log. The log may contain only stderr
  output, for CLI parse, startup or request failures.

The report schema follows `src/program/bench_report.cpp`. The builder requires:

- `seed` as the JSON string `"5070"`, `repetitions` equal to `1`, decode results for `conv`, `struct`, `prose`
  and prefill results for `16384` and `65536`, in exact producer order: results are
  `tg conv`, `tg struct`, `tg prose`, then `pp16384`, `pp65536`; summary rows are
  `pp16384`, `pp65536`, then the decode rows in that order. A reversed `-p` order is rejected before
  serialization instead of being sorted into the documented order;
- explicit `fixture_sha256_before` and `fixture_sha256_after` maps on a successful `Observation`, each covering
  exactly `conv`, `struct`, `prose` and `prefill`, with lowercase SHA256s equal to the pinned digests of the
  four selected `.ids` inputs (`tools/test_qsa_baseline.py: BASELINE_FIXTURE_SHA256`). A success without both
  captures is rejected; failures and refusals need no fixture capture;
- bench report `commit` and child engine `engine_info.commit` equal to the first ten characters of `sha`. A
  dirty engine commit with `-dirty` is rejected;
- child engine `engine_info.context` equal to `ctx`, `engine_info.kv` equal to `format`, and
  `engine_info.logit_bias` above the pinned fixture maximum token id;
- child engine `engine_info.gpus` as one valid PCI bus id: one active card. The top-level `gpus` array is the
  start snapshot of visible cards and is not treated as proof of the active set;
- child engine `engine_info.pool_workers` as a positive decimal integer equal to the captured `--pool-workers N`,
  which is required on the baseline profile. `engine_info.spec` is the observed final single-slot decode width,
  an integer from `1` to `32` and no larger than the captured sizing width;
- the captured `--spec N`, when present, normalizes through the producer's window rule (default suffix lookup
  adds up to two rows, capped at 32); when absent the pinned pack's drafter default is `8`. That sizing width,
  not the final `engine_info.spec`, sets the KV streamed floor `max(20480, sizing_width * 514 * 4)` cells for
  this pack. Automatic expert-cache sizing may legally narrow the final observed width below the sizing width;
- child engine `engine_info.kv_resident` equal to the effective streamed cell count from the sizing width, `ctx`
  and `resident`: the rounded value is `ceil(max(resident, floor) / 4) * 4` in 4-cell pages, and the result is
  `0` when the whole cache is resident. Disk backing requires the captured `--kv-resident` itself to be at
  least the CLI minimum floor for the sizing width, plus a positive streamed effective value below `ctx`.
  Rounded-up or fully resident disk claims are rejected;
- child engine `engine_info.expert_slots` as a non-negative decimal integer. Fixed placement requires it to equal
  the positive `--expert-cache N` value in the captured args;
- prefill `prompt_tokens` equal to the pinned fixture counts `16676` for `pp16384` and `66617` for `pp65536`,
  and `reused_tokens` equal to `0`. Configured `ctx`, nominal `depth_tokens`, total `prompt_tokens` and fresh
  prefill tokens are checked as separate values;
- decode `tokens` within each fixture budget (`conv` 1200, `struct` 8192, `prose` 1200),
  `mean_t` and `tokens_per_window` both at least `1`, `mean_t` no larger than observed `spec`, positive
  `verify_ms_by_t` and `window_share_by_t` width keys from `1` to observed `spec` (at most `32`), and
  `mix_verify_ms` equal to the share-weighted sum of `verify_ms_by_t`;
- summary rows that agree with the result rows, and derived timing and acceptance values that agree with the
  reported counts;
- `power_limit` as `unknown` or a positive integer watts label `<N> W`; arbitrary `--power-label` text is
  rejected. The serialized environment identity is likewise constrained: numeric versions (`unknown` allowed),
  CMake build type (`Release`, `Debug`, `RelWithDebInfo`, `MinSizeRel` or `unknown`) and a bounded GPU name;
- captured perf args are a closed list of exact `--flag value` pairs. Required flags are `--model`, `--draft-log`,
  `--max-context` equal to `ctx`, `--kv` equal to `format`, `--kv-resident` equal to `resident`, and the exact
  baseline profile values `--gpu 0`, `--ple-io direct`, `--max-running 1`, `--pool-workers 8`,
  `--vram-reserve-mib 700`, `--ram-reserve-mib 4096`, `--conversation-cache-mib 0` and
  `--conversation-cache-disk-mib 0`. Allowed optional flags are `--kv-disk DIR` exactly when
  `backing == "disk"`, `--spec N` (`0..32`), `--suffix-draft N`, `--mtp-max-t N`, and placement flags.
  Unknown flags, duplicates, unpaired flags, attached `--flag=value` tokens and stray positional tokens are
  rejected. This excludes test or injection flags such as `--spec-corrupt`, alternate placement modes such as
  `--resident-experts`, `--mmap-experts`, `--resident-cpu-experts`, `--resident-budget-gib`, `--peer-exclusive`,
  `--shared-expert-arena`, `--gpu-mode`, `--gpu-share` and `--expert-profile`, and options outside the profile
  such as `--kv-pool` or `--no-pool`;
- `placement` equal to `fixed` or `auto`. `fixed` requires `--expert-cache N` with a positive integer and
  `--adapt-swaps 0`; `--adapt-every N` is optional and non-negative. `auto` rejects a pinned positive
  `--expert-cache N` (only `auto` or `0` are allowed), rejects `--adapt-swaps 0`, and rejects `--adapt-every 0`
  (or any non-positive value). Leaving both adaptive flags unset leaves the one-card serve defaults positive; the
  checker does not claim adaptation is active from argv alone, since usage counting also depends on expert
  residency.

Path arguments (`--model`, `--draft-log`, `--kv-disk`) reject embedded option tokens in any
whitespace-separated word, while ordinary paths with spaces are accepted without splitting. The report
`engine_args` is the exact space-joined captured perf args passed to the engine, including the model path and
the bench-generated `--draft-log` token. The builder joins the captured vector with single spaces and compares
it with `engine_args`. That equality is only a consistency check on the supplied text: `engine_args` is not an
argv encoding, so the builder cannot reconstruct argument boundaries or prove that the report and argv came
from the same process. Provenance requires a local trusted capture of the report and the complete argv from
that attempt.

`RunSpec` permits `format` in `nvfp4`/`int8`, `backing` in `ram`/`disk`, and rejects disk backing for a
format other than `int8`. Missing seed, wrong context, format, resident, placement, backing or observed spec,
empty output, non-finite JSON, duplicate JSON keys, planner/preflight JSON treated as a success, human Markdown
tables, out-of-order or incomplete fixture coverage, and out-of-budget decode results are rejected.

## Refusal, failure and success

The three outcomes stay distinct in rows and serialized rows:

- **success**: exit code 0, validated report, captured perf args and fixture SHA256 captures, `metrics`
  populated and `fixture_sha256` populated, `refusal` null;
- **refusal**: allowlisted refusal reason, empty output, `metrics` null, refusal reason set. Exit code 0 stays a
  refusal and is never a benchmark success;
- **failure**: nonzero exit code without a refusal reason, non-empty captured log, `metrics` null.

`BaselineRow.outcome` derives the outcome from those fields. A non-zero exit code is never converted into a
success, even if stdout happens to contain valid benchmark JSON. A nonzero exit with only stderr diagnostics is
recorded as a failure from the captured log. Empty output and empty logs are rejected so an ignored error code
cannot become a silent success. Refusal reasons are not free text: they must be one of the finite strings in
`BASELINE_REFUSAL_ALLOWLIST`, which covers the existing memory-plan refusal, unsupported disk flag and RAM
reserve refusal, plus documented safe resource codes (`insufficient VRAM above reserve`,
`insufficient disk space above reserve`, `no valid preflight plan`). Paths, line separators, surrounding
whitespace and arbitrary caller or planner text are rejected.

## What is stored

Rows can be constructed only through `BaselineRow.observe` or `ManifestBuilder.add`, and
`ManifestBuilder.to_json` and `ManifestBuilder.as_dict` are the only manifest serializers. Each row serializes
only:

`sha`, `pack_id`, `ctx`, `format`, `resident`, `placement`, `exit`, `seed`, `backing`, `refusal`,
`fixture_sha256`, `metrics`

`fixture_sha256` holds the four verified input digests (empty on failures and refusals); no fixture or bench
paths are stored. `metrics` carries the validated report environment fields (`engine_version`, `build_type`,
`cuda_toolkit`, `power_limit`, `driver`, `cuda_driver`), GPU facts, prefill samples and decode samples.
The model path, captured perf args, engine arguments string, engine info map, peer tier line, raw request and
prompt data, generated draft log path and disk directory path are validated but never copied into a row.
`pack_id` is an opaque caller-supplied identifier, not a path. Refusal reasons are limited to the finite
allowlist above.

## Using the builder

Run the unit tests from the worktree root:

```sh
python3 -B -m unittest tools.test_bench_fixtures tools.test_qsa_baseline
git diff --check
```

The unit tests load the checked-in fixtures through `tools.test_bench_fixtures` and check the pinned prefill
counts, decode lengths, maximum token id and four fixture SHA256s against the file contents. They also feed
generated malformed inputs, generated negative controls for the profile and evidence requirements, and raw
prompt arrays through the real builder.

For a live attempt, keep raw JSON, logs and captured digests outside the repository in an explicit isolated
capture folder, and record the process exit code separately. Put the four selected `.ids` inputs in their own
folder and pass that folder through the bench CLI: `--fixtures "$CAPTURE/fixtures" --logs "$CAPTURE/work"`.
Hash all four files before and after the run with `sha256sum`; both checks must pass and match the pinned
digests in `BASELINE_FIXTURE_SHA256`. This Bash recipe creates a private folder under `${TMPDIR:-/tmp}` with
`umask 077`, runs under `set -euo pipefail`, preserves stderr, and writes `$CAPTURE/exit` even when the
benchmark fails. `PACK` and `--logs` must be absolute paths:

```bash
set -euo pipefail
umask 077
CAPTURE=$(mktemp -d "${TMPDIR:-/tmp}/qsa-capture-XXXXXXXX")
PACK=${PACK:-/path/to/pack.basalt}
opts=(
  --gpu 0 --ple-io direct --max-running 1 --pool-workers 8
  --vram-reserve-mib 700 --ram-reserve-mib 4096
  --conversation-cache-mib 0 --conversation-cache-disk-mib 0
  --kv nvfp4 --kv-resident 32768 --max-context 262144
  --expert-cache 96 --adapt-swaps 0
)
mkdir "$CAPTURE/fixtures"
cp data/bench/conv.ids data/bench/struct.ids data/bench/prose.ids data/bench/prefill.ids "$CAPTURE/fixtures/"
(cd "$CAPTURE/fixtures" && sha256sum conv.ids struct.ids prose.ids prefill.ids > ../fixtures.before.sha256)
status=0
basalt-bench --fixtures "$CAPTURE/fixtures" --logs "$CAPTURE/work" \
  --model "$PACK" -p 16384,65536 -t conv,struct,prose -r 1 --seed 5070 -o json -- "${opts[@]}" \
  > "$CAPTURE/report.json" 2> "$CAPTURE/bench.stderr" || status=$?
printf '%s\n' "$status" > "$CAPTURE/exit"
(cd "$CAPTURE/fixtures" && sha256sum -c ../fixtures.before.sha256 && sha256sum conv.ids struct.ids prose.ids prefill.ids > ../fixtures.after.sha256)
cmp "$CAPTURE/fixtures.before.sha256" "$CAPTURE/fixtures.after.sha256"
if [ "$status" -ne 0 ]; then echo "basalt-bench failed with status $status; inspect $CAPTURE/bench.stderr"; fi
```

With an absolute `PACK`, `--gpu 0`, no other bench overrides, and absolute `--logs "$CAPTURE/work"`,
`basalt-bench` builds the perf vector as `--model`, the absolute pack path, the ordered `opts` words, then
`--draft-log` and `$CAPTURE/work/draft.log`. Pass that actual captured argv vector to the builder, not a vector
split from the joined `engine_args` string. The builder joins the vector with single spaces and requires
equality with `engine_args`. Keep the report JSON, exit code, before/after digests and the captured vector
together as a local trusted capture; the builder cannot prove provenance from the joined diagnostic string
alone. Use the fixed or auto `opts` placement flags from the profile; for the auto arm omit `--expert-cache 96
--adapt-swaps 0`, or pass `--expert-cache auto`. A nonzero `$CAPTURE/exit` is a failed attempt, never a success.
For a failed attempt, pass the captured diagnostic log, including stderr when stdout is empty. A refusal reason
must be chosen from `BASELINE_REFUSAL_ALLOWLIST` based on structured preflight data. Do not scrape human table
output.

Use this helper with the `RunSpec`, the original report JSON string (not a parsed object), the captured perf argv vector, and the two digest
maps read from the capture:

```python
from tools.test_qsa_baseline import Observation


def add_success(builder, spec, report_json, captured_argv, before_digests, after_digests):
    builder.add(
        spec,
        Observation(
            exit=0,
            output=report_json,
            argv=tuple(captured_argv),
            fixture_sha256_before=before_digests,
            fixture_sha256_after=after_digests,
        ),
    )
```

For the `auto` arm, omit `--expert-cache` and `--adapt-swaps`, or pass `--expert-cache auto`.
Refusals in Python use the same `BASELINE_REFUSAL_ALLOWLIST` codes as the shell capture.

Use the fixed schedule and explicit fixtures folder shown above, with the exact required baseline profile flags
and optional `--kv-disk DIR` only for a disk row. Do not pass `--no-windows`, change the fixture set, enable
lossy flags, park conversations, use multiple slots or multiple cards for a baseline row. A disk row must
stream: `--kv-resident` at least the CLI minimum floor for the sizing width and below `ctx`, never a fully
resident cache claimed as disk.

## Limits

- This module is a validator and serializer, not a runner. It does not invoke the engine, touch a GPU, make
  network calls, collect raw measurements, or check hardware safety, memory reserves, swap, disk headroom or
  thermal limits.
- A row proves that a supplied attempt matches the expected schema, engine identity, fixture digests, observed
  and sizing widths, producer order, flags, captured perf args, effective engine resident/slot facts, seed and
  fixture coverage. It does not prove provenance, that the run was fast, reproducible, lossless or safe, and it
  is not a substitute for the plan's S/P/M/E checks, ABBA ordering, quality suite or review. Keep a local trusted
  capture of the report, complete argv and before/after fixture hashes for provenance.
- Only the fixed baseline shape is accepted: seed `5070`, `nvfp4`/`int8` RAM, `int8` disk, prefill depths
  `16384` and `65536`, and decode fixtures `conv`, `struct`, `prose`. Other schedules, repetitions, lossy
  flags, planner JSON, FP16 or other KV formats are rejected so evidence rows stay comparable.
- Fixture counts, maximum token id and four checked-in fixture SHA256s are pinned constants. The builder does
  not inspect model packs or `.ids` files; a success must supply matching before/after captures, and the tests
  verify the pinned digests and counts against `data/bench`. Raw JSON, raw prompts, logs, cache directories and
  personal paths stay outside the manifest and out of the repository.
- No measurements, manifests or performance claims are added by this change.
