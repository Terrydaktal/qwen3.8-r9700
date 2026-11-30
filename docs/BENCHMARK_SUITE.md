# Shared benchmark captures

Use `benchmark_pi_coding_contexts.py --suite` when refreshing the workload tables,
context comparison, latency histogram and compiled stage timings together.
The standalone commands remain available for focused measurements.

For each of 0K, 60K and 200K, the suite runs the existing coding task in this order:

1. Warmup.
2. Unprofiled `control_before`.
3. Kernel trace with the existing matched-stage profiler.
4. Unprofiled `control_after`.

`control_after` is selected before any results are available. Its single capture
feeds the coding row, context-length table and histogram. At 60K, that exact
generated continuation is immediately extended with prose about code, JSON,
thinking/prose and compaction, using the same cache identity. The suite then moves
to 200K. It does not regenerate the 60K code for the chained table.

Running the three previous entry points separately required 16 coding generations
(including warmups and traces), plus four subsequent tasks. The combined run uses
12 coding generations plus those four tasks: four redundant generations removed.
These are shared observations, not independent benchmark repetitions.

## Run

Use an isolated `speed_matched_stage_worker.SpeedMatchedStageWorker` server with
the current frozen numerical release, compiled FULL target graphs and Global-512.
It records the target GEMM binary, drafter attention implementation and graph
capture identities. Its analyzer requires one target graph per retained M8
round. The historical PIECEWISE baseline used
`matched_stage_profile_worker.MatchedStageWorker` and required 65 graphs per
round. These profiling workers are not installed into the normal Pi server.
The command validates the live head selection and compiled mode; it does not
start, stop or change a backend. A busy backend is rejected by the request helper.

The output directory and round feed must be accessible to the runner and worker
at the same absolute paths. Use a fresh private directory outside Git checkouts;
it must be mode 0700. Private fixture token IDs are never decoded or printed.

```bash
UV_CACHE_DIR=/data/.cache/uv uv run --locked python \
  experiments/radiance-public/benchmark_pi_coding_contexts.py --suite \
  --output ~/.local/state/vllm-coherence/benchmarks/run-YYYYMMDD \
  --fixture-60k PATH_TO_60K_FIXTURE \
  --fixture-200k PATH_TO_200K_FIXTURE \
  --tokenizer-json PATH_TO_TOKENIZER \
  --runtime-manifest PATH_TO_MEASURED_DEPLOYMENT_MANIFEST \
  --abi SNAPSHOT_DATA_ABI \
  --base-url http://127.0.0.1:8081 \
  --round-log /dev/shm/qwen-stage-timing-rounds.jsonl \
  --head global512 --temperature 1 --top-p 0.95 --top-k 40 --seed 0
```

`--abi` is the storage data ABI accepted by the chat snapshot request guard,
not the separately recorded deployment/runtime namespace ABI. Keep both
identities in the capture; substituting one for the other rejects admission.

EOS remains enabled. The coding prompt targets about 5–6K output tokens, with a
10K safety ceiling. Short natural completions and incomplete round feeds remain
visible validation failures; they are not padded or retried to improve results.

## Outputs and resume

| Path under the private run directory | Purpose |
| --- | --- |
| `checkpoint.json` | Run identity, settings, artifact hashes and completed work |
| `runs/<context>/report.json` | All four arms and their numeric telemetry |
| `runs/<context>/<context>-<arm>/` | Existing worker round boundaries and trace chunks |
| `runs/<context>/<context>-<arm>/diagnostics/` | Private raw round/cache-job/API feeds, recorder health and archive manifest, retained after each arm, including failed arms |
| `diagnostics/chain/<stage>-<attempt>/` | The same diagnostic snapshot after each chained task, including failed requests |
| `continuations/` | Private generated token IDs for resuming the 60K chain, mode 0600 |
| `public/pi-coding-contexts.json` | Context rows and every captured round, including outliers |
| `public/pi-round-histogram.json` | Histogram view of those same selected coding controls, with shared capture identity; no additional requests |
| `public/pi-coding-json-compaction.json` | Chained workload rows; coding has the same capture ID as the context row |
| `analysis.json` | Existing matched-stage reducer's stage timings and paired-control residual |
| `abandoned/` | Preserved partial groups from interrupted attempts |

Repeating the command resumes completed context groups and chain stages. Reuse
requires identical fixture, tokenizer/template, sampling, limits, measurement
source, release manifest and observed worker/configuration identities. A worker
restart requires a new run directory: it changes the cache/warmup conditions.
Missing or changed evidence is an error, not permission to regenerate it silently.
An interrupted profiling group gets a fresh warmup and complete before/trace/after
sequence; its partial evidence is preserved. An active unfinished worker arm must
be closed before resuming. Only one coordinator may own a run directory.

The runner invokes `analyze_matched_stage_timings.py` after capture. A schedule,
output or trace-validation failure stops stage analysis while preserving the
captures. Repeating offline analysis does not require another GPU run. Existing
`package_matched_stage_timings.py` handles publication with the deployment's
`production-inspect.json` and runtime-binding evidence, as before. Publish only
reviewed numeric reports; never publish `checkpoint.json`, continuations or raw
private capture directories.

Publish the coding and histogram views together. Each suite refresh replaces the
histogram view, including while its status is `running`, so a previous focused
histogram-only rerun cannot silently remain beside newer workload measurements.
The renderer distinguishes a shared-suite histogram from a separate focused run.

The packager authenticates the declared source commit against every recorded
measurement and host-runtime source hash. When packaging from an exported tree,
pass `--source-repository PATH_TO_GIT_CHECKOUT` so it can read that commit's Git
objects. Only a complete match produces `source_artifact_commit`; unavailable or
different files remain an explicitly unverified source binding. The measured
source commit is distinct from the later commit that publishes the reports.

## Measurement boundaries

The histogram includes every timed round in the selected coding response. The
stage residual uses **both controls at exactly the retained M8 indices** from the
trace, after output, acceptance and scheduled-shape equality checks. It subtracts
the GPU interval union from those matched control intervals; it does not subtract
stages from the whole-response coding mean. Traced t/s never feeds a workload row.

Controls retain ordinary production telemetry and one host boundary clock/record
per decode round. They have no stage probes or added synchronization. Profiling
can still perturb individual kernel timings; the paired controls expose observer
effects, not a proof that those effects are zero.

The matched timing workers now reclaim completed profiler cycles at each excluded
trace-teardown boundary. After stopping and exporting a trace, the benchmark-only
observer clears its profiler reference and performs cyclic garbage collection.
This prevents unreachable PyTorch profiler objects and their native trace results
from surviving into an unprofiled control. Cleanup duration and collected-object
counts appear in each chunk's `observation.profile_cleanup`; they are not included
in retained stage or control intervals. Collection is never added to control
rounds, and the live worker and its GC settings are unchanged. A stop or export
failure still aborts the arm rather than permitting a control to run after a
failed teardown.

Diagnostic snapshots copy the recorder's existing bounded files while the
container is still available, outside timed requests. Raw request/round identities
and monotonic fields remain available for correlation in the private archive;
they are not added to public reports. The manifest records file hashes, recorder
health and explicit gaps for missing feeds, malformed or incomplete records,
recorder loss, exhausted bounds or unresolved rotation. It is a bounded snapshot,
not a claim that all lifetime records survived. Copies are limited to 32 files,
128 MiB total and 16 MiB per file, with three attempts to resolve rotation.

The first October 9 capture predates these safeguards. Its 591.203 ms 0K and
751.876 ms 60K intervals remain measured outliers with an unproved cause because
their detailed temporary feeds were not archived. A CPU-only PyTorch check
confirmed the profiler lifetime hazard; the histogram-only GPU rerun after the
cleanup captured all 1,091 / 1,383 / 1,714 timed rounds at 0K / 60K / 200K with
maxima of 42.639 / 43.133 / 52.475 ms and none at least 90 ms. This bounded result
does not establish the cause of the earlier pauses or guarantee no future stall.
Its [dedicated numeric artifact](../benchmarks/results/pi-round-histogram.json)
identifies the captured source as base `a16fa00` plus benchmark changes by exact
file hashes. The diagnostic filename-prefix repair was added after this source
was frozen. Existing coding, chained workload and stage timing measurements are
unchanged. The 0K natural
completion remains below the requested 5,000-token minimum. Original per-arm
diagnostic prefix gaps remain explicit; later bounded supplemental copies retain
the correct feeds and match CPU/HIP records to all 4,188 selected timed rounds,
with no missing or invalid selected records. One generic dropped-record count
remains separate from that verified round coverage. All 26 profiler cleanup
operations took 103.33–168.97 ms at excluded boundaries, outside the controls.
Neither the bounded copies nor those joins claim full lifetime diagnostic coverage.

CPU tests cover shared provenance, exact continuation, complete histograms,
interruption recovery, invalidation and privacy boundaries. The September 25
GPU run completed all three contexts and the chained tasks using the speed
candidate plus the FULL-graph cache-preparation hook repair. Its 0K and 200K
coding responses stopped naturally below the 5K target; those length checks
remain explicit failures. All three before/profile/after groups reproduced
their output and accepted-token schedules, allowing matched stage analysis.
The public reports share capture ID `6ec96682eeba444b9c1cddaa0cdb5cc2` and bind
the exact measured source hashes. This benchmark does not itself deploy the
candidate or establish universal numerical equivalence.

## October 9 refresh

The completed shared capture used frozen source
[`99d5fcf`](https://github.com/Terrydaktal/vllm-coherence/commit/99d5fcfd1bcd0fe6f70445d154e63b7092b02f24),
compiled FULL target graphs and Global-512. Its capture ID is
`7210aa09111946adb3d80462bdcfbce4`.
This refresh measures speed. The earlier 320-token arithmetic, independent
operator and cache-state correctness studies retain their original source
identities and dates; they were not rerun for this refresh.

| Starting context | Natural output tokens per coding arm | Timed rounds in the selected clean control | Retained M8 cycles for stage attribution |
| --- | ---: | ---: | ---: |
| 0K | 4,912 | 1,091 | 1,003 |
| 60K | 5,675 | 1,383 | 1,134 |
| 200K | 7,948 | 1,714 | 1,134 |

Every context also retains its first untimed scheduler event. Before/profile/after
outputs and accepted-token schedules matched. The trace budget is 1,152 decode
calls after 64 warmup calls, in 128-call chunks. Only complete M8 cycles enter
the stage means; closing boundaries and the first two trace-activation cycles
per chunk are excluded. The complete control feeds remain the histogram source,
including stalls outside the retained profile indices.

Only the 0K coding completion failed the 5K minimum-length check; its natural
4,912-token stop remains an explicit validation failure. The 60K and 200K arms
passed. All four chained tasks completed, and the 4,730-token checkpoint passed
its section and completion-marker checks. This checks checkpoint generation
and requested cache-tail flushing, not a complete Pi transcript commit.

[Context results](../benchmarks/results/pi-coding-contexts.json),
[chained results](../benchmarks/results/pi-coding-json-compaction.json), and the
[matched stage capture](../benchmarks/results/compiled-global512-stage-profile-20261009.json)
retain numeric records and source identities. Generated text, raw token arrays
and private fixtures remain outside the repository.

## Offline timing and numerical regression checks

Use `--defer-stage-analysis` on a memory-constrained benchmark host to keep the
raw traces and mark the checkpoint `inference_complete_stage_analysis_pending`.
Copy `runs/` to a workstation and run
`python tools/analyze_matched_stage_timings.py --root runs --head global512 --output analysis.json`.
Add `--allow-incomplete-chunks` to recover usable intervals from an interrupted
HIP activity capture. Review the excluded chunk hashes, exclusion reasons and
matched interval counts before interpreting partial results.

Use `benchmark_prefill_speed.py --installed` to time the worker's installed
prefill routes. It keeps the selected dispatch in place and omits the
counterfactual timing lanes.

`qualify_numerical_gates.py run` reuses the existing probes to compare
prefill chunk boundaries, capture actual FULL-graph output and cache state,
and test cold, restored and forced continuations. Run it against a local
diagnostic server with `sampled_cache_probe.SampledCacheProbe` and a
matching shared 60K coding control. Use its `--help` for the synthetic
fixture and capture inputs. `qualify_numerical_gates.py verify --root DIR`
recomputes the 17 gates from the numeric reports without the GPU. The
320-position stage report includes the first local stage mismatch when
a difference is present. Keep raw tensors and token IDs in the private
capture directory.

## Reproducing the November R9700 candidate

The [November report](../benchmarks/results/retained-20261126/REPORT.md)
links the measured manifest, numeric captures and operator receipts. Use the
pinned ROCm image and the authenticated extended-context release on a dedicated
benchmark cache. Compile the candidate without GPU devices.

Set `stock` to the release's `diagnostics/attention-precision-v1/build`
directory, which contains the sealed shared-attention source, headers and build
receipt. Run the following from the repository root.

```bash
repo=$(pwd -P)
work=$(mktemp -d)
podman run --rm --network=none --pull=never \
  -v "$repo:/source:ro" -v "$work:/build:rw" -v "$stock:/stock:ro" \
  -e PYTHONPATH=/source/src --entrypoint /bin/sh \
  docker.io/magiccodingman/vllm-radiance@sha256:83a9dc02a8f8e75aabe81366d36ebaa2e35fcbe181cacf8e8e0a4cef4ebccbcc -ec '
src=/source/experiments/radiance-public
receipts=/source/benchmarks/results/retained-20261126
python=/opt/vllm/bin/python
"$python" "$src/build_retained_worker.py" --output /build/base
"$python" "$src/build_stock_fp8_epilogue.py" --max-norm-rows 4096 --output /build/wide-norm
"$python" "$src/attention_runtime_splits.py" --variant shifts --stock /stock --output /build/attention-splits
"$python" "$src/amend_retained_numerics.py" \
  --parent /build/base --output /build/candidate \
  --wide-norm /build/wide-norm --attention-splits /build/attention-splits \
  --qk-norm-receipt "$receipts/qk-norm-qualification.json" \
  --draft-context-receipt "$receipts/draft-context-qualification.json"
'
```

The builder records the exact selected sources, generated kernels and binary
hashes. Save the rebuilt manifest with new captures. The published manifest
binds the original measurements. The rebuild differs in the GDN source's
unused tuning code and the normalization receipt's local build paths. All
four numerical correction identities matched the original capture.

Use `python tools/retained_suite_launch.py` with a saved `podman inspect` of
the authenticated extended-context release, `--overlay "$work/candidate"`,
`--private-cache`, a fresh `--output-directory` and `--argv launch.json`.
Supply the release's cache compatibility manifest in the dedicated cache and
copy its compiler caches if desired. The launcher carries over the image,
weights, FP8 DFlash2 depth 7, Global-512, context limit, KV reserve and graph
configuration. Its read-only source and overlay mounts use a distinct loopback
port and private IPC. Keep the inspect record and the generated mode-0600 argv
private. Run the argv with Python's `subprocess.run` after the benchmark GPU is
available.

Use the existing shared Pi benchmark suite against that endpoint. Launch a
separate `--probe prefill` instance for installed prefill timing and the 17
numerical gates. Run those clients inside the diagnostic container, with a fresh
output path under `/prefill-diagnosis/refresh` and the matching shared-control
archive mounted read-only. Use `--probe response-end` for stop/replay cache
qualification.

For the [existing 320-position confirmations](CURRENT_CONFIRMATIONS.md#repeating-the-checks),
use one disposable process per arm with `--speed-candidate --retained-workers`.
Mount the amended overlay at `/retained` and supply the retained initializer
from that overlay alongside the `retained_confirmation_worker.py` and
`retained_tape_dispatch.py` adapters in the container's site-packages.
The bootstrap puts the amended overlay and its indexed GDN kernel on the
worker's Python path. Each arm records the same authenticated manifest and the full-BF16
diagnostic head. Keep the 320 fixture and per-position evidence private.

### Serving FP8 attention with two-fragment prefetch

The November 29 serving update uses sweep 17 of
`probe_attention_memory_tuning.py` against the pinned shared attention build.
It changes the depth of FP8 KV prefetch from four fragments to two in the FULL
target graph. The BF16 KV path keeps its original launch options, and the
snapshot data ABI stays compatible with existing disk caches.

Build and probe on the R9700 in the same ROCm environment as the qualified
shared attention build. Set `parent` to that build and `build` to a fresh
`target-attention-fp8-pf2` directory in the isolated release payload.

```bash
python experiments/radiance-public/probe_attention_memory_tuning.py build \
  --sweep 17 --source "$parent" --build "$build"
python experiments/radiance-public/probe_attention_memory_tuning.py probe \
  --sweep 17 --source "$parent" --build "$build" --output "$build/probe-001"
```

The serving manifest binds the build receipt, generated source, compiled
binary and probe results. The probe checks contexts of 1,024, 60,000 and
200,000 tokens, for 960 exact operator rows in the deployed qualification.
Install `attention_prefetch_qualification.py` and `target_replay.py` on the
worker's import path in an isolated container. Use the `run` and `compare`
subcommands of `benchmark_attention_prefetch.py` for the whole-model checks.
The deployment receipt records 320 exact M1 positions and 320 exact M8
positions at 60K, 64 exact M8 positions at 200K, and six passing stop/replay
cases. Paired decode throughput was flat at 60K and 0.81% higher at 200K. See the
[deployment receipt](../benchmarks/results/attention-prefetch-two-deployment-20261129.json)
for the exact scope and serving identities.

### Two-fragment FP8 attention prefetch

The selected follow-up candidate uses `--variant shifts --fp8-prefetch 2` on
`attention_runtime_splits.py`. Assemble it with `amend_retained_numerics.py`
using the same base, wide-norm build and operator receipts as above. The
published November control uses four-fragment prefetch.

| Context in tokens | Four fragments, ms per layer | Two fragments, ms per layer |
| ---: | ---: | ---: |
| 60,000 | 0.29693 | 0.28751 |
| 200,000 | 0.95039 | 0.92269 |
| 327,384 | 1.56180 | 1.51555 |

The R9700 operator sweep matched all BF16 output bytes and FP32 split partials
on 1,600 sampled rows. The prefetch-two runtime contains the same FP8 device
functions as the measured operator. Its sealed worker differs from the measured
November worker only in the attention adapter, binary and build receipt.
Use the isolated 320-position confirmations and stop/replay checks above for
whole-model qualification, followed by paired coding controls on the same
fixtures. These timings measure the attention operator.

### DFlash2 draft acceptance

Use `dflash_acceptance_worker.Worker` on a disposable retained worker with
sampled DFlash2 and a loopback benchmark endpoint. The qualified scheduler
reserves two state slots and the benchmark sends one request at a time. Copy
`dflash_acceptance_worker.py`, `dflash_acceptance_diagnostics.py` and
`dflash_draft_head_controls.py` into the disposable container's Python package
directory before invoking the retained bootstrap. Start one process per
`QWEN_BENCH_DRAFT_HEAD` value (`r80`, `r128`, `r256` or `bf16`). `shadow`
runs the R80 head with the other three candidate lists scored on the same
hidden rows. Use regular head modes for timing.

```bash
python experiments/radiance-public/benchmark_dflash_acceptance.py \
  --head r80 --diagnostic-samples 128 --output acceptance.jsonl
python experiments/radiance-public/fit_dflash_acceptance.py acceptance.jsonl
python experiments/radiance-public/replay_dflash_branch_budget.py acceptance.jsonl
```

The benchmark records per-position target mass on the shortlist and overlap
with the conditional draft distribution. It records neural and exact lookup
proposals separately. The optional bounded capture includes shortlist-ordered
scores and probabilities from public fixtures. It omits token IDs and text.
The temperature fitter holds out whole fixtures. The branch replay estimates
the effect of spending the seventh draft row on one first-position alternate.
Measure sampled throughput with the capture disabled, using `--fixtures 2`
and a fresh output file. Use `--prefix-tokens`, `--cache-repeat`, and the
isolated worker's `--cache-abi` to compare a fresh synthetic chat and its
immediate repeat. Confirm that the cache hit counts differ before comparing
acceptance.

### Sampled native selector fine-tuning

Use `dflash_selector_worker.Worker` on the isolated acceptance worker with an
owner-only writable directory mounted at `/acceptance-state`. Load the usual
R80 head with `QWEN_BENCH_DRAFT_HEAD=r80`. Install the selector worker and
capture modules alongside the acceptance worker before startup. The capture
matches the native intermediate scores to the verifier's actual proposal
distribution before saving a reached row and its post-filter target
probabilities.

```bash
python experiments/radiance-public/benchmark_dflash_selector.py capture \
  --output /path/to/mounted-directory/captures.json
python experiments/radiance-public/train_dflash_selector_projection.py \
  /path/to/mounted-directory/captures.json \
  --output /path/to/mounted-directory/selector-projection.safetensors \
  --report /path/to/mounted-directory/training.json
python experiments/radiance-public/benchmark_dflash_selector.py evaluate \
  --artifact /path/to/mounted-directory/selector-projection.safetensors \
  --output /path/to/mounted-directory/heldout.jsonl
```

The trainer updates the native hidden projection while freezing the selector's
codebooks and the draft backbone. Supply `--w4-checkpoint` with the pinned draft
checkpoint when serving packs the projection to W4. The worker requires that
repacking the baseline reproduces the loaded buffers byte for byte. Training
emulates the same W4 quantization and verifies the emulation against the
captured baseline scores. Separate validation fixtures select the parameter
subset, objective, learning rate and epoch.

The held-out A/B checks that in-place weight changes reach the compiled sampler
and that restoring the original projection reproduces scores and output. Use
`evaluate --long --cache-abi ABI` for long-context and same-arm cache-repeat
checks. Keep shards and model artifacts in the benchmark directory. The numeric
reports are sufficient for comparison.

Add `--include-long --cache-abi ABI` when collecting the public source fixtures
for the full selector trial. On the trainer, use `--full-selector` along with
`--w4-checkpoint`. This mode learns the projection and the rows of both
codebooks encountered in training. Its artifact stores the tuned projection
and only BF16 codebook rows whose values changed. Before applying an artifact,
the worker checks the original live rows against its recorded digests. It
restores the original rows and packed projection before running the control.

Long evaluation contains six held-out tasks at each of 60K and 200K. Run paired
seeds through both arms and alternate their order. The optional
`--shared-long-prefix` lets the isolated backend reuse the deterministic
background across prompts at the same depth. Each result includes the cached
prefix token count reported by the API and times decode after the first token.

### DFlash2 backbone distillation pilot

Use `dflash_backbone_worker.Worker` with the pinned five-layer FP8 DFlash2,
sampled D7, R80 and its shared BF16 target head. Keep the owner-only writable
`/acceptance-state` mount. Set `QWEN_BENCH_BACKBONE_CAPTURE=1` for the public
fixture capture. The worker binds the final MLP activations and residual to
the same reached draft positions as the target verifier's probabilities.
It bypasses the cached compiler output for the inner drafter during capture
so the observation hooks can record the actual normalization inputs.

```bash
python experiments/radiance-public/benchmark_dflash_selector.py --backbone capture \
  --output /path/to/mounted-directory/captures.json
python experiments/radiance-public/train_dflash_backbone.py \
  /path/to/mounted-directory/captures.json \
  --output /path/to/mounted-directory/backbone.safetensors \
  --report /path/to/mounted-directory/backbone-training.json
```

The CPU fit needs PyTorch and safetensors. It updates the final drafter layer's
BF16 post-MLP convolution taps using a fixed-shortlist replay anchored to the
captured logits. It writes a candidate only when the serialized weights improve
target probability overlap on independent validation fixtures.

Restart the isolated worker with `QWEN_BENCH_BACKBONE_CAPTURE=0` for timing. Run
`benchmark_dflash_selector.py --backbone evaluate --artifact PATH --output PATH`
on held-out fixtures, and repeat with `--long --cache-abi ABI
--shared-long-prefix` for the paired 60K and 200K runs. The live drafter selects
its own candidates. The switch check verifies the first target verifier row and
reproduction of the baseline scores and output after restoring the original
taps. Require reproducible decode throughput gains and target correctness
before considering deployment at the full serving context.

### Matched DFlash2 and DSpine comparison

The isolated DSpine worker uses Tencent's BF16 checkpoint at
`260a6c23070ca873ff1a5f33b7119ac3f6a245ee` and the same MXFP4 target, BF16
shared output head, D7 verification and proposal temperature as the DFlash2
control. Install `patch_dspine_benchmark.py` into a disposable pinned vLLM
package for the DSpine arm and use `dspine_benchmark_bindings.Worker` in both
arms. Keep the per-arm cache roots separate. The BF16 draft requires more VRAM
than the FP8 DFlash2 control, so both arms use the same reduced KV budget.

`benchmark_dspine.py run` records sampled acceptance, decode throughput and
a short greedy parity check. Each arm records its loaded model, head sharing
and verification width. `benchmark_dspine.py summary` pairs the fixture and
seed measurements and reports whether the greedy token hashes match. Use
`--depths 0 60000 200000` and `--cache-abi` to include long-context runs.

Launch the DSpine worker with `num_speculative_tokens: 15` and use `run
--arm dspine --steps 15` to measure the full trained draft block. The D15
worker disables the seven-proposal prompt-lookup kernel. Set
`QWEN_BENCH_PROMPT_LOOKUP=0` on D7 arms when comparing without this heuristic.
The summary includes acceptance at each position and the additional accepted
tokens per round from positions 8 through 15.

Use `dspine_target_verify.Worker` to capture the FULL target graph and record
device timings for target execution, target-head and rejection sampling, and
drafting. Use graph capture sizes `[1,2,4,8]` at D7 and `[1,2,4,16]`
at D15. On the R9700 a 210,000-token D15 lane needs a 9.5 GiB KV budget
and a larger isolated snapshot tail limit. The timing comparison used 32
tail blocks for both DSpine workers. M16 uses the stock corrected GDN kernels
with expanded width guards and the pinned native R4D attention route.

```bash
python experiments/radiance-public/benchmark_dspine_target.py timing \
  --endpoint URL --cache-abi ABI --width 16 --scope-id dspine --output timing.json
python experiments/radiance-public/benchmark_dspine_target.py replay \
  --endpoint URL --cache-abi ABI --width 16 --scope-id dspine --output replay-m16.json
python experiments/radiance-public/benchmark_dspine_target.py compare-replays \
  replay-m8.json replay-m16.json
```

Collect the M8 reference with `replay --width 8`. The replays force identical
token histories and compare full-vocabulary target logits at both depths.
