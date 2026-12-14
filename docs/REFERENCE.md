# Benchmark reference

Everything the README leaves out.

## Features

- Concurrent load generation with configurable request and worker counts.
- Optional open-loop constant-rate pacing for measured submissions, with
  client-side submission-lag statistics kept separate from completion throughput.
- Same-host coordination for independent benchmark CLI processes, with common
  start timing, complete-client/configuration validation, start-skew and overlap
  gates, and privacy-safe aggregate request/retry/window artifacts.
- Authenticated remote-agent coordination with explicit opt-in credentials,
  an optional TLS 1.2+ listener and explicit CA verification, NTP-style clock
  sampling, conservative skew/overlap/throughput bounds, replay conflict
  rejection, in-memory recovery after ambiguous response loss, optional
  SQLite-backed recovery across agent restart, and no agent URLs or authorization
  data in aggregate artifacts.
- Optional phase-separated warmup requests with their own outcomes, latency,
  throughput, JSON, and Prometheus records; headline and cost metrics remain
  scoped to the measured phase.
- Retry-aware request execution with measured client-attempt amplification,
  recovery/exhaustion accounting, client-observed recovered-request latency,
  an optional fixed between-attempt delay, and a fail gate.
- Opt-in ingress/backend/success counter accounting that can scrape independent
  telemetry endpoints concurrently and reconcile measured client attempts with
  privacy-safe aggregate serving-path evidence.
- Opt-in service-restart counter accounting with minimum/maximum gates, stable
  series validation, and no raw metric identities or endpoint URLs in artifacts.
- Latency metrics: average, p50, p95, p99, min, max, plus throughput and success rate.
- JSON output and Prometheus text export for trend tracking.
- Baseline-versus-candidate comparison with p95 and success-rate gates.
- A saved trend-report CLI that compares ordered JSON runs, adds throughput and
  retry-amplification gates, and emits privacy-safe JSON and Markdown without
  copying endpoints, prompts, configuration, or trace identifiers.
- Paired before/after Triton counter windows with fail-closed server failure-rate
  and queue-fraction gates plus hashed series-membership validation; raw scrapes,
  labels, and operator paths stay out of artifacts.
- Opt-in HTTP(S) Prometheus capture that scrapes after warmup and immediately
  around the measured request phase without sending ambient credentials.
- Optional repeated DCGM gauge sampling across that bracketed window, reporting
  scrape/value coverage plus sample average, p50, p95, min, and max without
  calling the result a time-weighted measurement; target churn rejects the window.
- Named workload profiles for interactive, long-context, and throughput traffic;
  each records context, output, batch, TTFT, decode, and KV-cache assumptions.
- Dependency-free mock backend for CI, an optional Triton HTTP mode, and an
  OpenAI-compatible streaming mode for vLLM/SGLang-style endpoints.
- Measured streaming TTFT, inter-chunk latency, output bytes, and server-reported
  output-token throughput without treating transport chunks as tokens.
- Validates server-reported completion-token usage as non-negative integers,
  rejects booleans and malformed values, and separates invalid from missing
  usage coverage. Server-reported token throughput is omitted unless every
  successful streaming request has valid usage.
- Opt-in W3C `traceparent` propagation for live Triton and OpenAI-compatible
  requests, with fresh identifiers per HTTP attempt and no identifiers in artifacts.
- Isolated-versus-concurrent output gates with exact fingerprints by default and
  opt-in run-scoped numeric tolerances; output values stay in process memory.
- Controlled local lifecycle qualification that starts an explicit service
  command without a shell, waits for a loopback HTTP-200 health response, then
  runs the existing benchmark and writes privacy-safe startup evidence.

## Quick Start

Run a mock benchmark without GPU dependencies:

```bash
python benchmark.py --mode mock --num-requests 100 --concurrency 8
```

Write JSON plus Prometheus text-format artifacts:

```bash
python benchmark.py --mode mock --num-requests 500 --concurrency 32 --prometheus
```

Run a workload-shaped qualification with explicit LLM serving assumptions:

```bash
python benchmark.py \
  --mode mock \
  --workload-profile long-context \
  --num-requests 200 \
  --concurrency 16 \
  --prometheus
```

The named profiles are `interactive`, `long-context`, and `throughput`. They
are transparent starting points for repeatable comparisons, not universal SLOs
or measurements of a particular model. Explicit token and latency flags can
override profile values when an operator has measured workload data.

Precondition the serving path before the measured request window:

```bash
python benchmark.py \
  --mode mock \
  --warmup-requests 20 \
  --num-requests 200 \
  --concurrency 16 \
  --prometheus
```

Warmup requests use the same client, concurrency, and retry policy, but their
outcomes and latency distribution are reported under a separate `warmup`
record. They do not contribute to headline latency, throughput, streaming-token,
regression, or cost calculations. This phase preconditions a serving path; it
does not prove a process, model, or accelerator cold start.

Measure a controlled local process launch through readiness before benchmarking:

```bash
python lifecycle_qualification.py \
  --service-command 'python service.py --port {port}' \
  --health-url http://127.0.0.1:{port}/healthz \
  --output-dir lifecycle_report \
  --benchmark \
  --mode openai \
  --server-url http://127.0.0.1:{port}/v1 \
  --model-name local-model \
  --num-requests 200 \
  --concurrency 16
```

The service command is parsed into arguments and executed with `shell=False`.
The wrapper selects one ephemeral loopback port, requires an explicit loopback
health URL, and passes only the benchmark arguments after `--benchmark`. The
JSON and Markdown reports retain the measured process-launch-to-health-200
latency, probe count, termination status, and the existing safe benchmark
projection. They hash but do not write the command or health URL. This is
controlled local lifecycle evidence, not model-weight load time, accelerator
initialization, service MTTR, remote-host timing, or a production SLO.

On SIGINT or SIGTERM during readiness or benchmarking, the wrapper stops and
reaps its benchmark child, terminates the controlled service process group, and
returns `128 + signal` without writing a successful lifecycle report.
Deterministic fixtures interrupt a held-open local request with SIGINT and
SIGTERM to verify this local cleanup; they do not establish service recovery.

Pace only the measured phase at an explicit offered request rate:

```bash
python benchmark.py \
  --mode mock \
  --warmup-requests 20 \
  --num-requests 200 \
  --concurrency 32 \
  --request-rate-rps 50 \
  --prometheus
```

`--request-rate-rps` uses client-monotonic constant-rate deadlines. The JSON and
Prometheus artifacts keep configured/observed submission rate, submission lag,
executor queue delay, and request-start lag separate from successful-completion
throughput. Concurrency remains the worker cap; requests can queue in the client
executor if service time exceeds that capacity. This is single-process
scheduling evidence, not proof of exact server arrival times, isolated server
queues, synchronized clocks, or distributed load.

Coordinate multiple independent benchmark processes against the same endpoint:

```bash
python coordinated_benchmark.py \
  --clients 4 \
  --output-dir coordinated_results \
  --max-start-skew-ms 100 \
  -- \
  --mode openai \
  --server-url http://localhost:8000/v1 \
  --model-name local-model \
  --num-requests 100 \
  --concurrency 8 \
  --request-rate-rps 25 \
  --propagate-trace-context \
  --fail-on-trace-context-gap \
  --prometheus
```

The coordinator launches separate `benchmark.py` processes and gives them one
future host-wall-clock start. Every child stores only SHA-256 fingerprints for
the run ID and benchmark configuration, plus its numeric client index and
measured window. The aggregate fails unless indexes are unique and complete,
fingerprints and planned starts agree, actual starts stay within the configured
skew, and the measured windows overlap. Aggregate completion throughput uses
the union of the same-host child windows; configured open-loop rates are summed.

Child percentile summaries cannot be merged exactly, so the aggregate does not
average or relabel them as a global latency percentile. It also omits child
paths, endpoint URLs, prompts, outputs, and trace identifiers. Shared server-
counter windows are intentionally rejected by this coordinator because they
cannot be attributed to an individual child. The checked fixture proves local
multi-process coordination against a synthetic SSE server—not multi-node load,
cross-host clock synchronization, a real model/GPU, or production isolation.

### Coordinate authenticated agents

Start the same checked-in agent on each authorized load-generator host. The
agent can terminate TLS itself when an operator supplies a certificate and key;
otherwise put it behind an equivalent TLS-terminating service for every
non-loopback deployment. The client rejects cleartext non-loopback agent URLs.
The bearer key is read only from the environment variable explicitly named on
both sides.

```bash
export BENCHMARK_AGENT_KEY="replace-with-an-operator-managed-secret"
export BENCHMARK_COORDINATOR_RESUME_TOKEN="use-a-separate-operator-managed-secret"

python remote_agent.py \
  --listen-host 0.0.0.0 \
  --port 8081 \
  --agent-id loadgen-a \
  --api-key-env BENCHMARK_AGENT_KEY \
  --tls-cert-file /etc/triton-benchmark/agent.crt \
  --tls-key-file /etc/triton-benchmark/agent.key \
  --state-db /var/lib/triton-benchmark-agent/run-state.sqlite3
```

The built-in TLS listener requires the certificate and key as a pair, accepts
TLS 1.2 or newer, and fails startup if either file is missing, a symbolic link,
or invalid certificate material. Keep the private key owner-controlled. For a
private certificate authority, pass its explicit trust bundle to the
coordinator with `--agent-ca-file`; without that option, HTTPS uses the
platform's normal certificate verifier. Verification is never disabled and the
CA path and certificate contents are not written to artifacts.

`--state-db` is optional. Without it, completed-result recovery remains bounded
and process-local. With it, the agent creates or opens an owner-only SQLite
file and commits each accepted identity before child launch. Keep the file on
operator-managed local storage and reuse both the file and `--agent-id` when the
service restarts.

Repeat `--agent-url` once per client when launching the coordinator:

```bash
python coordinated_benchmark.py \
  --clients 2 \
  --agent-url https://loadgen-a.example.internal \
  --agent-url https://loadgen-b.example.internal \
  --agent-api-key-env BENCHMARK_AGENT_KEY \
  --coordinator-state-file /var/lib/triton-benchmark-coordinator/run-state.json \
  --coordinator-resume-token-env BENCHMARK_COORDINATOR_RESUME_TOKEN \
  --clock-samples 5 \
  --max-clock-uncertainty-ms 25 \
  --max-start-skew-ms 100 \
  --output-dir coordinated_results \
  -- \
  --mode openai \
  --server-url https://inference.example.internal/v1 \
  --model-name local-model \
  --num-requests 100 \
  --concurrency 8 \
  --request-rate-rps 25 \
  --propagate-trace-context \
  --fail-on-trace-context-gap \
  --prometheus
```

Before workload launch, the coordinator sends multiple authenticated clock
challenges and chooses each agent's minimum-network-delay sample. It estimates
agent-minus-coordinator offset and an uncertainty bound, translates planned and
measured windows into the coordinator clock domain, and fails before launch if
clock uncertainty exceeds the configured limit. The final gate uses the sum of
two worst-case clock uncertainties to report a start-skew upper bound and an
overlap lower bound. It reports normalized observed throughput separately from
a conservative lower bound based on the union-duration upper bound.

In authenticated remote-agent mode, SIGINT and SIGTERM make the coordinator send
an authenticated `/v1/run-cancel` request for each exact active shard identity.
The agent keeps its single-job limit while serving this control request,
terminates and reaps the matching benchmark child, and marks the interrupted
run cancelled so it cannot be replayed or published as a successful result. The
coordinator reports how many agents confirmed cancellation and exits with
`128 + signal`; it writes no aggregate success artifact. The SIGINT/SIGTERM
fixtures exercise two loopback agents and a delayed synthetic target through the
real coordinator CLI. They do not prove delivery over arbitrary production
networks, durable continuation of interrupted work, multi-host operation, or
production recovery/SLO behavior. If an agent is unreachable, cancellation is
not confirmed and remote work may continue until that agent's own timeout or
operator intervention.

The agent accepts a bounded JSON protocol, invokes only this repository's
`benchmark.py`, rejects coordinator-owned/shared-counter options, and remembers
a bounded set of hashed run/client identities. For each accepted job it retains
only a canonical request fingerprint and, after completion, a coordinator-only
projection containing only fields required for shard reconciliation. The
projection excludes child configuration, target/model data, latency details,
prompt hashes, output data, and filesystem paths. The default cache is in memory.
When `--state-db` is selected, SQLite stores only the hashed identity, canonical
request fingerprint, state, ordering metadata, and that same projection. It uses
full synchronous transactions, an owner-only file mode, and a hashed binding to
the configured agent identity. A completed result is committed before HTTP
success is written, so an identical request can retrieve it without another child
after an agent restart. An identity accepted before an
interrupted child remains fail-closed; it is not automatically re-executed. The
same identity with different arguments or an expired result is also rejected.
The coordinator retries only ambiguous transport/response failures, up to
`--agent-run-recovery-attempts` (default 1, maximum 3); explicit HTTP rejections
are not retried. Aggregate JSON and Prometheus output separate transport retries,
fresh executions, memory-cached responses, durable responses, and completed
results recovered after a transport failure.

One explicitly selected bearer key is sent to every configured agent, so combine
only agents authorized to receive that credential. Authenticated requests do not
follow redirects, keeping the bearer key pinned to the selected agent origin.
Benchmark children receive only `PATH`, `PYTHONIOENCODING`, and values named by
an agent-side `--allow-child-env`; the agent's own API-key variable cannot be
allowed. A live target credential therefore requires opt-in by both the agent
operator and the benchmark CLI. `--allow-child-env` also requires at least one
`--allowed-server-url`, and the agent refuses a run naming any other target, so
a coordinator cannot send a forwarded credential to a host of its choosing.
Raw keys, challenges, agent IDs, URLs, child paths, endpoints, prompts, outputs,
and trace IDs are absent from the aggregate. Hashed agent identities establish
protocol-level distinctness, not proof of separate physical machines.

Coordinator restart recovery is opt-in and completed-work-only. Before first
dispatch, `--coordinator-state-file` publishes a bounded owner-only manifest
authenticated by the separate environment-selected resume token. It records the
original clock plan, agent identity hashes, a random workflow nonce, and a
configuration fingerprint, but not the token, derived run ID, benchmark
arguments, agent/target URLs, prompts, result bodies, paths, or trace IDs. On a
later invocation with the same state file, agent order, and arguments, the
coordinator re-derives the exact run ID, probes current agent identities, and
uses authenticated `/v1/run-status` requests. It retrieves results only after
every exact shard is still completed and available. A missing, accepted,
expired, conflicting, or reconfigured shard fails closed before any `/v1/run`
request, so stale planned starts cannot launch partial replacement work. Keep
the manifest outside the output directory, preserve its `0600` permissions, and
reuse neither the agent bearer key nor its environment variable as the resume
token. Delete or archive the manifest under operator policy after the result no
longer needs restart retrieval.

CI exercises two agent services, two real benchmark child processes, one
synthetic SSE target, and a proxy that discards one completed run response on a
single host. The coordinator retrieves that result from agent memory; the target
still receives exactly eight requests, not twelve. The fixture proves
authentication, conflicting-replay rejection, bounded completed-result recovery,
CLI wiring, clock accounting, trace uniqueness, and artifact redaction over
loopback. A separate agent-restart fixture sends two traced requests, discards the
completed response, stops the agent, starts a second process on the same SQLite
file, and retrieves the durable result without a third target request. It checks
database integrity, owner-only permissions, conflict rejection, and exclusion of
the key, raw agent/run IDs, target URL, prompt, state path, and trace IDs from the
stored rows. The coordinator-restart fixture withholds both completed responses,
terminates the first coordinator, starts a second process, verifies both exact
completed statuses, and retrieves the two cached shard projections while the
synthetic target count remains eight. It also checks manifest authentication,
owner-only permissions, CLI wiring, and serialized privacy boundaries. The TLS
fixture generates an ephemeral localhost certificate, runs both agents over
verified HTTPS with an explicit CA bundle, and proves invalid bearer-key and
untrusted-CA rejection before target work. Agent stores retain at most eight
completed results / 64 MiB and 1,024 accepted identities. These fixtures do not
prove partial-workflow continuation, recovery of an interrupted child, arbitrary
network faults, multi-host storage or behavior, hardware clock synchronization,
a model/GPU, traffic isolation, production certificate management, mutual TLS,
or fleet scale.

Gate the extra client work used to recover failed logical requests:

```bash
python benchmark.py \
  --mode openai \
  --server-url http://localhost:8000/v1 \
  --model-name local-model \
  --num-requests 200 \
  --concurrency 16 \
  --retries 2 \
  --retry-backoff-seconds 0.25 \
  --max-client-attempt-amplification 1.05 \
  --fail-on-retry-gate \
  --prometheus
```

The factor is the number of measured calls to `InferenceClient.infer` divided
by measured logical requests. JSON and Prometheus also separate retried,
recovered, and exhausted requests plus the end-to-end latency distribution for
logical requests recovered by retry. Warmup has its own attempt accounting and is
excluded from the measured gate. A client call can fail before endpoint receipt,
so this is harness-attempt evidence rather than a server request count or proof
of retry traffic reaching a router, model server, or accelerator. Recovered-
request latency is client-observed and includes failed attempts; it is not
service MTTR or proof that a process recovered.

`--retry-backoff-seconds` adds the configured fixed delay only after a failed
attempt when another attempt remains. It is a client policy input recorded with
the run, not measured recovery time, adaptive backoff, or proof that the service
was ready before the next attempt.

Reconcile client attempts with counters from an isolated serving path:

```bash
python benchmark.py \
  --mode openai \
  --server-url http://localhost:8000/v1 \
  --model-name local-model \
  --num-requests 200 \
  --concurrency 16 \
  --retries 2 \
  --telemetry-url http://gateway.local:8000/metrics \
  --telemetry-url http://model-server.local:8001/metrics \
  --request-path-ingress-metric gateway_requests_received_total \
  --request-path-backend-metric model_server_requests_received_total \
  --request-path-success-metric model_server_requests_succeeded_total \
  --fail-on-request-path-gap \
  --prometheus
```

Repeat `--telemetry-url` to capture separate metric sources concurrently at each
boundary; if any source fails, the qualification aborts. All three selected
metric families must be cumulative counters with integer values and stable series
membership across the paired scrapes. The report keeps the endpoint count,
ingress/backend/success deltas, and adjacent-stage ratios, but stores neither the
URLs nor raw scrapes and uses only SHA-256 fingerprints for metric names and label
membership. The opt-in exact gate requires ingress receipts to equal measured
client attempts, stage counts to be non-increasing, and success receipts to equal
successful logical requests.

Use that gate only when the selected series are isolated to this run. Aggregate
counter agreement does not establish per-request causality, correct metric
instrumentation, process identity, traffic isolation, or synchronized clocks.
The same accounting can consume explicitly paired snapshot files, but their
timing is labeled operator-supplied and unverified.

Gate a lifecycle counter alongside the request path when a controller or
orchestrator exposes completed restarts:

```bash
python benchmark.py \
  --mode openai \
  --server-url http://localhost:8000/v1 \
  --model-name local-model \
  --num-requests 200 \
  --concurrency 16 \
  --retries 2 \
  --retry-backoff-seconds 0.25 \
  --telemetry-url http://gateway.local:8000/metrics \
  --telemetry-url http://model-server.local:8001/metrics \
  --telemetry-url http://supervisor.local:8002/metrics \
  --request-path-ingress-metric gateway_requests_received_total \
  --request-path-backend-metric model_server_requests_received_total \
  --request-path-success-metric model_server_requests_succeeded_total \
  --fail-on-request-path-gap \
  --service-restart-metric model_server_completed_restarts_total \
  --min-service-restarts 1 \
  --max-service-restarts 1 \
  --fail-on-service-lifecycle-gap \
  --prometheus
```

Use a maximum of zero for a no-restart reliability gate, or equal minimum and
maximum values for a controlled fault-injection run. The selected family must be
a cumulative integer counter with stable series membership; a missing counter,
reset, duplicate series, or label churn invalidates the gate. The report stores
only the aggregate delta and SHA-256 identity/membership fingerprints. Counter
agreement does not prove process identity, health readiness, per-request
causality, autonomous remediation, traffic isolation, or restart duration.

Compare a candidate run against a saved baseline and fail on regression:

```bash
python benchmark.py \
  --mode mock \
  --num-requests 500 \
  --concurrency 32 \
  --baseline sample_results/mock_run.json \
  --max-p95-regression-pct 10 \
  --max-success-rate-drop 0.01 \
  --fail-on-regression
```

Build a report across saved runs in the order supplied:

```bash
python benchmark_report.py \
  --input benchmark_results/baseline/benchmark_20260923-090000.json \
  --input benchmark_results/candidate/benchmark_20260923-091000.json \
  --output-dir benchmark_trend_reports \
  --max-p95-regression-pct 10 \
  --max-success-rate-drop 0.01 \
  --max-throughput-drop-pct 10 \
  --max-attempt-amplification-increase 0.05 \
  --fail-on-regression
```

The command writes `benchmark_trend.json` and `benchmark_trend.md`. It compares
adjacent saved runs; it does not merge percentile distributions or infer a
universal SLO. The report keeps only measured headline fields and client-observed
retry accounting. It omits source paths, endpoints, prompts, configuration,
credentials, raw telemetry, and trace identifiers. Workload, model, serving
configuration, and measurement conditions must be kept comparable by the operator.

For a repeated-run gate, supply at least seven baseline artifacts first and the
same number of candidate artifacts second. Matching positions form pairs. Use
`--paired-baseline-runs N` and, optionally, `--paired-significance-level ALPHA`.
The report tests whether more than half the paired per-run summaries exceed a
configured practical threshold, using a one-sided exact binomial test and Holm
correction across four metrics. The operator is responsible for matching the
workload and collecting independent runs. This is not a request-level test. Add
`--fail-on-statistical-regression` to gate on the adjusted paired results.

## Create a content-addressed qualification manifest

Bind a saved trend report to the exact ordered JSON artifacts used to derive it:

```bash
python qualification_manifest.py create \
  --report benchmark_trend_reports/benchmark_trend.json \
  --input benchmark_results/baseline/benchmark.json \
  --input benchmark_results/candidate/benchmark.json \
  --output benchmark_trend_reports/qualification-manifest.json \
  --require-pass
```

The command re-derives the trend report before writing the manifest. The manifest
stores only SHA-256 digests, byte counts, run indexes, bounded schema metadata,
and the regression-gate status. It does not store source paths, report contents,
endpoints, prompts, credentials, outputs, or raw telemetry. `--require-pass`
rejects a report that failed its configured adjacent-comparison
gate. For a paired report, `--require-statistical-pass` rejects an adjusted
statistical regression. Version 1 reports and manifests remain verifiable.

Verify the manifest later against the same ordered artifacts:

```bash
python qualification_manifest.py verify \
  --manifest benchmark_trend_reports/qualification-manifest.json \
  --report benchmark_trend_reports/benchmark_trend.json \
  --input benchmark_results/baseline/benchmark.json \
  --input benchmark_results/candidate/benchmark.json
```

This proves byte identity and safe re-derivation of the saved report. It does not
verify server identity, model or accelerator identity, physical-host separation,
or production operation.

Gate on server counters from two operator-supplied Prometheus snapshots:

```bash
python benchmark.py \
  --mode mock \
  --num-requests 20 \
  --concurrency 4 \
  --telemetry-baseline-prometheus sample_results/mock_telemetry_before.prom \
  --telemetry-prometheus sample_results/mock_telemetry.prom \
  --max-server-failure-rate 0.02 \
  --max-server-queue-fraction 0.10 \
  --fail-on-telemetry-gate \
  --prometheus
```

The committed snapshots are deterministic synthetic fixtures, not observations
from the mock benchmark, a model, or a GPU. In an authorized environment, an
operator or sidecar must capture the first snapshot before and the second after
the intended observation window. The harness computes Triton counter deltas but
cannot prove that supplied files bracket its own invocation. It fails a
configured check when a required counter is missing, resets, or has a zero
denominator, and fails configured counter gates if the selected series membership
changes. DCGM utilization and memory remain post-snapshot gauges rather than
window averages.

Capture the same counter window directly from an authorized Prometheus endpoint:

```bash
export TELEMETRY_TOKEN="..."
python benchmark.py \
  --mode triton \
  --server-url localhost:8000 \
  --model-name resnet50_trt_fp16 \
  --warmup-requests 20 \
  --num-requests 200 \
  --concurrency 16 \
  --telemetry-url http://prometheus.monitoring.svc:9090/federate \
  --telemetry-api-key-env TELEMETRY_TOKEN \
  --telemetry-sample-interval-seconds 1 \
  --max-server-failure-rate 0.02 \
  --max-server-queue-fraction 0.10 \
  --fail-on-telemetry-gate \
  --prometheus
```

The first HTTP scrape runs after warmup and immediately before measured work is
submitted. The second runs immediately after all measured requests finish.
Authentication is opt-in: omit `--telemetry-api-key-env` for unauthenticated
endpoints, and no ambient API key is sent. The bearer token, endpoint URLs, raw
scrapes, and authorization headers are not written to JSON or Prometheus
artifacts. Endpoints must use absolute HTTP(S) URLs without embedded credentials;
the combined snapshot has a shared 10 MiB response budget. When multiple
URLs are configured, one explicitly selected bearer token is sent to every listed
endpoint, so combine only endpoints authorized to receive that credential.

`harness_bracketed_measured_phase` describes process ordering, not server
isolation. Counter deltas can still include unrelated traffic. The harness hashes
logical metric names and sorted labels, persists only the SHA-256 fingerprint and
series count, and invalidates a paired counter window if membership changes. With
no sampling interval, DCGM values remain post-run point gauges. With an explicit
positive interval, a sampler starts after measured requests are submitted and
adds GPU utilization, memory-copy utilization, and memory-use samples until
measured work completes. The artifact combines those values with the two boundary
scrapes and labels the distribution as sampled rather than time-weighted. A
membership change rejects that sampled window. Matching hashes do not prove
physical target identity, target health, isolation from unrelated activity, or
clock synchronization.

## Gate batch-dependent numeric drift

Compare fixed synthetic Triton inputs in isolation and while mixed with
concurrent noise traffic:

```bash
python benchmark.py \
  --mode triton \
  --server-url localhost:8000 \
  --model-name resnet50_trt_fp16 \
  --num-requests 200 \
  --concurrency 8 \
  --batch-invariance-probes 16 \
  --batch-output-atol 0.0001 \
  --batch-output-rtol 0.001 \
  --fail-on-batch-variance \
  --prometheus
```

Zero tolerances preserve exact SHA-256 fingerprint comparison. With either
tolerance set, a numerically different element passes only when
`absolute_error <= atol + rtol * abs(isolated_value)`. Output names, dtypes,
shapes, and element counts must still match exactly; non-numeric and non-finite
differences fail closed. JSON and Prometheus report the run-scoped policy,
exact and tolerance match counts, mismatch classes, and finite aggregate worst
errors. Tensor values, bytes, and fingerprints are not serialized.

Tolerance is not a model-quality claim. The operator must choose it for the
specific model, backend, dtype, and acceptance boundary. This single-client
probe does not prove semantic equivalence, production correctness, traffic
isolation, deterministic kernels, or cross-accelerator parity.

## Sample output (mock backend)

The mock backend generates synthetic latencies so the harness can run in CI
without a server. The numbers below are illustrative mock output, not a
measurement of any real model or hardware. The committed fixture is
[sample_results/mock_run.json](../sample_results/mock_run.json).

```json
{
  "mode": "mock",
  "num_requests": 100,
  "concurrency": 8,
  "successful_requests": 100,
  "failed_requests": 0,
  "success_rate": 1.0,
  "throughput_rps": 305.42,
  "latency_ms": {
    "avg": 21.38,
    "p50": 21.74,
    "p95": 33.11,
    "p99": 34.67
  }
}
```

## Run against an OpenAI-compatible LLM endpoint

The streaming mode works with authorized vLLM, SGLang, or other compatible
`/v1/completions` servers. Pass a server root, `/v1` URL, or full completions
URL; the client normalizes all three forms. Bearer authentication is opt-in:
the benchmark sends no `Authorization` header unless `--openai-api-key-env`
explicitly names an environment variable.

```bash
export OPENAI_API_KEY="..."
python benchmark.py \
  --mode openai \
  --server-url http://localhost:8000/v1 \
  --model-name local-model \
  --workload-profile interactive \
  --num-requests 100 \
  --concurrency 8 \
  --openai-max-tokens 128 \
  --openai-api-key-env OPENAI_API_KEY \
  --propagate-trace-context \
  --prometheus
```

For an unauthenticated local server, omit both the export and
`--openai-api-key-env`.

The JSON and Prometheus outputs keep observed transport chunks separate from
server-reported output tokens. They report end-to-end latency, measured TTFT,
measured inter-chunk latency, output bytes, and token throughput only when every
successful streamed response supplies usage data. With complete usage coverage,
server-reported output tokens also replace configured estimates in the cost and
logical LLM summaries. This prevents profile assumptions from being presented as
measured throughput.

The default prompt is synthetic; do not put production prompts, outputs,
endpoint credentials, or private URLs in committed artifacts.

For a deterministic workload, supply a local UTF-8 reference to compare the
concatenated streamed text against it:

```bash
python benchmark.py \
  --mode openai \
  --server-url http://localhost:8000/v1 \
  --model-name local-model \
  --openai-expected-output-file expected.txt \
  --fail-on-output-mismatch
```

The benchmark hashes the reference file before the run and compares each
completed response in memory. The reference must be valid UTF-8 and no larger
than 10 MiB; trailing newlines are significant. JSON and Prometheus retain the
reference byte count, response counts, and pass/fail result, but not the
reference path, its digest, prompt text, or response text. The gate exits with
status 9 if any measured response is missing or differs byte-for-byte. This is
exact fixture comparison, not semantic quality evaluation; use it only when
exact output is expected.

`--propagate-trace-context` adds a fresh sampled W3C `traceparent` to every
physical HTTP attempt, including retries, in `openai` and `triton` modes. The
flag is off by default and is rejected in mock mode. The generated trace ID,
parent ID, and full header are never written to JSON or Prometheus output. This
allows a trace-enabled server to continue request context.

In OpenAI-compatible mode, the benchmark also classifies each successful
response `traceparent` as matched, missing, invalid, or mismatched. A match means
the response header is valid version-`00` context with the request trace ID and a
different span ID. Artifacts retain only counts and match coverage; identifiers
remain in memory. Add `--fail-on-trace-context-gap` to exit with status 5 unless
every measured response matches. This gate does not prove server span creation
or export, collector delivery, sampling, clock synchronization, or accelerator
attribution.

```bash
python benchmark.py \
  --mode openai \
  --server-url http://localhost:8000 \
  --model-name my-model \
  --propagate-trace-context \
  --fail-on-trace-context-gap \
  --prometheus
```

## Run against a real endpoint

Point the harness at a live Triton HTTP server to measure real latency:

```bash
pip install -r requirements.txt
python benchmark.py \
  --mode triton \
  --server-url localhost:8000 \
  --model-name resnet50_trt_fp16 \
  --input-name input \
  --input-shape 1,3,224,224 \
  --num-requests 500 \
  --concurrency 32 \
  --prometheus
```

In this mode every latency, throughput, and success-rate value comes from the
server under test rather than the mock generator.

## Test

```bash
python -m unittest discover -s tests
python tests/run_coordinated_client_fixture.py
python tests/run_remote_agent_fixture.py
python tests/run_tls_remote_agent_fixture.py
python tests/run_remote_agent_cancellation_fixture.py SIGINT
python tests/run_remote_agent_cancellation_fixture.py SIGTERM
python tests/run_agent_restart_fixture.py
python tests/run_coordinator_restart_fixture.py
python tests/run_lifecycle_qualification_fixture.py
```

## More

- `DESIGN.md` covers the benchmark model and production extensions.
- `docs/OPERATIONS.md` covers regression triage and Prometheus export usage.
- `deploy/kubernetes/benchmark-job.yaml` shows a cluster-run shape.

## Roadmap

- Exercise authenticated agents on separate authorized hosts behind TLS, then
  qualify bounded clock drift, shared-store ownership, and broader controlled
  network faults without weakening the conservative time bounds.
- Extend restart handling beyond completed-shard reconciliation only after an
  explicit lease/cancellation design can prevent duplicate in-flight work.
- Exercise the multi-source path gate in a real orchestrated router/model-server
  deployment; the committed qualification remains a synthetic single-host fixture.
