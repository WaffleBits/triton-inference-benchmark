import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from benchmark import (
    BenchmarkConfig,
    CostModelConfig,
    InferenceResult,
    LlmMetricsConfig,
    OpenAICompatibleStreamingClient,
    StreamingInferenceObservation,
    build_client,
    build_cost_model,
    build_llm_metrics,
    execute_with_retries,
    format_prometheus_metrics,
    normalize_openai_completions_url,
    parse_args,
    summarize_results,
)


class OpenAIStreamingClientTest(unittest.TestCase):
    def test_normalizes_server_root_and_v1_urls(self) -> None:
        self.assertEqual(
            normalize_openai_completions_url("http://localhost:8000"),
            "http://localhost:8000/v1/completions",
        )
        self.assertEqual(
            normalize_openai_completions_url("http://localhost:8000/v1/"),
            "http://localhost:8000/v1/completions",
        )
        self.assertEqual(
            normalize_openai_completions_url(
                "http://localhost:8000/v1/completions"
            ),
            "http://localhost:8000/v1/completions",
        )

    def test_builds_openai_client_from_environment_key(self) -> None:
        config = BenchmarkConfig(
            mode="openai",
            server_url="http://localhost:8000/v1",
            model_name="review-model",
            openai_prompt="synthetic prompt",
            openai_max_tokens=32,
            openai_timeout_seconds=9.0,
            openai_api_key_env="TEST_LLM_KEY",
        )

        with patch.dict(os.environ, {"TEST_LLM_KEY": "test-secret"}, clear=False):
            client = build_client(config)

        self.assertIsInstance(client, OpenAICompatibleStreamingClient)
        self.assertEqual(client.endpoint_url, "http://localhost:8000/v1/completions")
        self.assertEqual(client.prompt, "synthetic prompt")
        self.assertEqual(client.max_tokens, 32)
        self.assertEqual(client.timeout_seconds, 9.0)
        self.assertEqual(client.api_key, "test-secret")
        self.assertFalse(client.propagate_trace_context)

    def test_does_not_send_ambient_api_key_without_explicit_opt_in(self) -> None:
        config = BenchmarkConfig(
            mode="openai",
            server_url="https://third-party.example/v1",
            model_name="test-model",
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "must-not-send"}):
            client = build_client(config)

        self.assertIsNone(client.api_key)

    def test_parses_openai_streaming_cli_configuration(self) -> None:
        argv = [
            "benchmark.py",
            "--mode",
            "openai",
            "--server-url",
            "http://localhost:8000/v1",
            "--model-name",
            "review-model",
            "--openai-prompt",
            "synthetic prompt",
            "--openai-max-tokens",
            "32",
            "--openai-timeout-seconds",
            "9",
            "--openai-api-key-env",
            "TEST_LLM_KEY",
        ]

        with patch("sys.argv", argv):
            options = parse_args()

        self.assertEqual(options.config.mode, "openai")
        self.assertEqual(options.config.openai_prompt, "synthetic prompt")
        self.assertEqual(options.config.openai_max_tokens, 32)
        self.assertEqual(options.config.openai_timeout_seconds, 9.0)
        self.assertEqual(options.config.openai_api_key_env, "TEST_LLM_KEY")

    def test_expected_output_file_is_hashed_without_retaining_its_path(self) -> None:
        expected = b"private expected response"
        with tempfile.TemporaryDirectory() as directory:
            expected_path = Path(directory) / "private-reference.txt"
            expected_path.write_bytes(expected)
            argv = [
                "benchmark.py",
                "--mode",
                "openai",
                "--openai-expected-output-file",
                str(expected_path),
                "--fail-on-output-mismatch",
            ]
            with patch("sys.argv", argv):
                options = parse_args()

        self.assertEqual(
            options.config.openai_expected_output_sha256,
            hashlib.sha256(expected).hexdigest(),
        )
        self.assertEqual(options.config.openai_expected_output_bytes, len(expected))
        self.assertTrue(options.fail_on_output_mismatch)
        self.assertNotIn(str(expected_path), repr(options.config))

    def test_expected_output_file_rejects_invalid_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            expected_path = Path(directory) / "invalid-reference.txt"
            expected_path.write_bytes(b"\xff")
            argv = [
                "benchmark.py",
                "--mode",
                "openai",
                "--openai-expected-output-file",
                str(expected_path),
            ]
            with patch("sys.argv", argv):
                with self.assertRaises(SystemExit) as raised:
                    parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_output_mismatch_gate_requires_an_expected_output_file(self) -> None:
        with patch("sys.argv", ["benchmark.py", "--fail-on-output-mismatch"]):
            with self.assertRaises(SystemExit) as raised:
                parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_expected_output_file_requires_openai_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            expected_path = Path(directory) / "reference.txt"
            expected_path.write_bytes(b"expected")
            argv = [
                "benchmark.py",
                "--openai-expected-output-file",
                str(expected_path),
            ]
            with patch("sys.argv", argv):
                with self.assertRaises(SystemExit) as raised:
                    parse_args()
        self.assertEqual(raised.exception.code, 2)

    def test_streaming_client_compares_concatenated_response_bytes(self) -> None:
        expected = b"known answer"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                length = int(self.headers["Content-Length"])
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"text":"known "}]}\n\n')
                self.wfile.write(b'data: {"choices":[{"text":"answer"}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = OpenAICompatibleStreamingClient(
                server_url=f"http://127.0.0.1:{server.server_port}",
                model_name="review-model",
                prompt="synthetic prompt",
                max_tokens=8,
                timeout_seconds=5.0,
                expected_output_sha256=hashlib.sha256(expected).hexdigest(),
            )
            observation = client.infer()
            unvalidated_client = OpenAICompatibleStreamingClient(
                server_url=f"http://127.0.0.1:{server.server_port}",
                model_name="review-model",
                prompt="synthetic prompt",
                max_tokens=8,
                timeout_seconds=5.0,
            )
            unvalidated_observation = unvalidated_client.infer()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertTrue(observation.expected_output_matches)
        self.assertIsNone(unvalidated_observation.expected_output_matches)
        self.assertNotIn(expected.decode(), repr(observation))

    def test_summary_reports_only_output_validation_counts(self) -> None:
        expected = "private expected response"
        expected_digest = hashlib.sha256(expected.encode()).hexdigest()
        metrics = summarize_results(
            [
                InferenceResult(
                    ok=True,
                    latency_ms=1.0,
                    streaming=StreamingInferenceObservation(
                        1.0, 0.0, 1, 1, len(expected), expected_output_matches=True
                    ),
                ),
                InferenceResult(
                    ok=True,
                    latency_ms=2.0,
                    streaming=StreamingInferenceObservation(
                        2.0, 0.0, 1, 1, 8, expected_output_matches=False
                    ),
                ),
                InferenceResult(ok=False, latency_ms=3.0, error="fixture failure"),
            ],
            duration_seconds=1.0,
            config=BenchmarkConfig(
                mode="openai",
                openai_prompt="private prompt material",
                openai_expected_output_sha256=expected_digest,
                openai_expected_output_bytes=len(expected.encode()),
            ),
        )

        validation = metrics["output_validation"]
        self.assertEqual(validation["expected_output_bytes"], len(expected.encode()))
        self.assertEqual(validation["compared_responses"], 2)
        self.assertEqual(validation["matching_responses"], 1)
        self.assertEqual(validation["mismatching_responses"], 1)
        self.assertEqual(validation["missing_responses"], 1)
        self.assertFalse(validation["passed"])
        prometheus = format_prometheus_metrics(metrics)
        serialized = json.dumps(metrics) + prometheus
        self.assertIn(
            "# TYPE triton_benchmark_output_validation_request_count gauge",
            prometheus,
        )
        self.assertIn(
            "triton_benchmark_output_validation_mismatching_response_count{",
            prometheus,
        )
        self.assertNotIn(
            "triton_benchmark_output_validation_mismatches_total",
            prometheus,
        )
        self.assertNotIn(expected, serialized)
        self.assertNotIn(expected_digest, serialized)
        self.assertNotIn("private prompt material", serialized)
        self.assertNotIn("openai_expected_output_sha256", serialized)

    def test_retry_layer_preserves_streaming_observation(self) -> None:
        expected = StreamingInferenceObservation(
            time_to_first_token_ms=12.0,
            inter_chunk_latency_ms=4.0,
            observed_output_chunks=3,
            reported_output_tokens=5,
            output_bytes=17,
        )

        class Client:
            def infer(self) -> StreamingInferenceObservation:
                return expected

        result = execute_with_retries(Client(), retries=0)

        self.assertTrue(result.ok)
        self.assertEqual(result.streaming, expected)

    def test_retry_summary_reports_recovered_request_latency(self) -> None:
        metrics = summarize_results(
            [
                InferenceResult(ok=True, latency_ms=30.0, attempt_count=2),
                InferenceResult(ok=True, latency_ms=10.0, attempt_count=1),
                InferenceResult(
                    ok=False,
                    latency_ms=20.0,
                    error="exhausted",
                    attempt_count=3,
                ),
            ],
            duration_seconds=1.0,
            config=BenchmarkConfig(num_requests=3, concurrency=1, retries=2),
        )

        recovery_latency = metrics["retry"]["recovered_request_latency_ms"]
        self.assertEqual(recovery_latency["request_count"], 1)
        self.assertEqual(recovery_latency["avg"], 30.0)
        self.assertEqual(recovery_latency["p95"], 30.0)
        self.assertEqual(
            recovery_latency["scope"],
            "client-observed end-to-end latency for measured logical requests that succeeded after retry",
        )
        prometheus = format_prometheus_metrics(metrics)
        self.assertIn("triton_benchmark_recovered_request_latency_ms", prometheus)

    def test_summarizes_measured_streaming_metrics(self) -> None:
        results = [
            InferenceResult(
                ok=True,
                latency_ms=30.0,
                streaming=StreamingInferenceObservation(10.0, 2.0, 3, 4, 10),
            ),
            InferenceResult(
                ok=True,
                latency_ms=50.0,
                streaming=StreamingInferenceObservation(20.0, 4.0, 5, 6, 20),
            ),
            InferenceResult(ok=False, latency_ms=7.0, error="boom"),
        ]

        metrics = summarize_results(
            results,
            duration_seconds=2.0,
            config=BenchmarkConfig(
                mode="openai",
                server_url="http://localhost:8000/v1",
                model_name="review-model",
                num_requests=3,
                concurrency=2,
            ),
        )

        streaming = metrics["streaming"]
        self.assertEqual(streaming["request_count"], 2)
        self.assertEqual(streaming["reported_output_tokens"], 10)
        self.assertEqual(streaming["observed_output_chunks"], 8)
        self.assertEqual(streaming["output_bytes"], 30)
        self.assertEqual(streaming["output_tokens_per_second"], 5.0)
        self.assertEqual(streaming["time_to_first_token_ms"]["p95"], 20.0)
        self.assertEqual(streaming["inter_chunk_latency_ms"]["p95"], 4.0)
        self.assertEqual(metrics["server_url"], "http://localhost:8000/v1")

    def test_summary_does_not_store_openai_prompt_content(self) -> None:
        metrics = summarize_results(
            [InferenceResult(ok=True, latency_ms=1.0)],
            1.0,
            BenchmarkConfig(
                mode="openai",
                server_url="http://localhost:8000/v1",
                openai_prompt="private benchmark prompt",
            ),
        )

        self.assertNotIn("openai_prompt", metrics["config"])
        self.assertEqual(metrics["config"]["openai_prompt_bytes"], 24)
        self.assertEqual(len(metrics["config"]["openai_prompt_sha256"]), 64)

    def test_summary_redacts_url_credentials_query_and_fragment(self) -> None:
        metrics = summarize_results(
            [InferenceResult(ok=True, latency_ms=1.0)],
            1.0,
            BenchmarkConfig(
                mode="openai",
                server_url=(
                    "https://user:secret@example.test:8443/v1"
                    "?api_key=must-not-persist#private"
                ),
            ),
        )

        serialized = json.dumps(metrics)
        self.assertEqual(metrics["server_url"], "https://example.test:8443/v1")
        self.assertEqual(
            metrics["config"]["server_url"],
            "https://example.test:8443/v1",
        )
        self.assertNotIn("secret", serialized)
        self.assertNotIn("must-not-persist", serialized)

    def test_cost_model_prefers_complete_streaming_usage(self) -> None:
        metrics = {
            "successful_requests": 2,
            "duration_seconds": 1.0,
            "streaming": {
                "request_count": 2,
                "reported_token_request_count": 2,
                "reported_output_tokens": 6,
            },
        }

        cost_model = build_cost_model(
            metrics,
            CostModelConfig(
                input_tokens_per_request=512,
                output_tokens_per_request=128,
            ),
        )

        self.assertEqual(cost_model["workload"]["successful_output_tokens"], 6)
        self.assertEqual(cost_model["workload"]["output_tokens_per_request"], 3.0)
        self.assertEqual(
            cost_model["workload"]["output_tokens_source"],
            "server-reported streaming usage",
        )

    def test_llm_metrics_prefers_measured_streaming_values(self) -> None:
        metrics = {
            "successful_requests": 2,
            "duration_seconds": 1.0,
            "streaming": {
                "request_count": 2,
                "reported_token_request_count": 2,
                "reported_output_tokens": 6,
                "time_to_first_token_ms": {"avg": 12.0},
                "inter_chunk_latency_ms": {"avg": 4.0},
            },
        }

        llm_metrics = build_llm_metrics(
            metrics,
            LlmMetricsConfig(
                context_tokens_per_request=512,
                time_to_first_token_ms=80.0,
                inter_token_latency_ms=25.0,
            ),
            CostModelConfig(output_tokens_per_request=128),
        )

        self.assertEqual(llm_metrics["latency_ms"]["time_to_first_token"], 12.0)
        self.assertEqual(llm_metrics["latency_ms"]["inter_token"], 25.0)
        self.assertEqual(llm_metrics["latency_ms"]["inter_chunk"], 4.0)
        self.assertEqual(llm_metrics["throughput"]["output_tokens_per_second"], 6.0)
        self.assertEqual(
            llm_metrics["claim_scope"]["latency_source"],
            "measured TTFT and inter-chunk; caller-provided inter-token latency",
        )

    def test_prometheus_export_includes_measured_streaming_metrics(self) -> None:
        metrics = summarize_results(
            [
                InferenceResult(
                    ok=True,
                    latency_ms=30.0,
                    streaming=StreamingInferenceObservation(10.0, 2.0, 3, 4, 10),
                )
            ],
            duration_seconds=2.0,
            config=BenchmarkConfig(mode="openai", model_name="review-model"),
        )

        output = format_prometheus_metrics(metrics)

        self.assertIn("triton_benchmark_streaming_ttft_ms", output)
        self.assertIn("triton_benchmark_streaming_inter_chunk_latency_ms", output)
        self.assertIn("triton_benchmark_streaming_reported_output_tokens_total", output)
        self.assertIn("triton_benchmark_streaming_observed_output_chunks_total", output)
        self.assertIn("triton_benchmark_streaming_output_tokens_per_second", output)
        self.assertIn('mode="openai"', output)

    def test_rejects_invalid_server_reported_completion_token_counts(self) -> None:
        cases = (
            (True, None, True),
            (-1, None, True),
            (1.5, None, True),
            ("2", None, True),
            (0, 0, False),
            (None, None, False),
        )
        for usage_value, expected_tokens, expected_invalid in cases:
            with self.subTest(usage_value=usage_value):
                class Handler(BaseHTTPRequestHandler):
                    def log_message(self, format: str, *args: object) -> None:
                        return

                    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                        length = int(self.headers["Content-Length"])
                        self.rfile.read(length)
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        events = [
                            {"choices": [{"text": "ok"}]},
                            {"choices": [], "usage": {"completion_tokens": usage_value}},
                        ]
                        for event in events:
                            self.wfile.write(
                                f"data: {json.dumps(event)}\n\n".encode("utf-8")
                            )
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()

                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    client = OpenAICompatibleStreamingClient(
                        server_url=f"http://127.0.0.1:{server.server_port}",
                        model_name="review-model",
                        prompt="synthetic prompt",
                        max_tokens=8,
                        timeout_seconds=5.0,
                    )
                    observation = client.infer()
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)

                self.assertEqual(observation.reported_output_tokens, expected_tokens)
                self.assertEqual(
                    observation.invalid_reported_output_tokens,
                    expected_invalid,
                )

    def test_incomplete_or_invalid_usage_cannot_drive_token_rates_or_cost(self) -> None:
        results = [
            InferenceResult(
                ok=True,
                latency_ms=10.0,
                streaming=StreamingInferenceObservation(2.0, 0.0, 1, 5, 2),
            ),
            InferenceResult(
                ok=True,
                latency_ms=10.0,
                streaming=StreamingInferenceObservation(2.0, 0.0, 1, None, 2),
            ),
            InferenceResult(
                ok=True,
                latency_ms=10.0,
                streaming=StreamingInferenceObservation(
                    2.0,
                    0.0,
                    1,
                    None,
                    2,
                    invalid_reported_output_tokens=True,
                ),
            ),
        ]
        metrics = summarize_results(
            results,
            duration_seconds=2.0,
            config=BenchmarkConfig(mode="openai", num_requests=3, concurrency=1),
        )

        streaming = metrics["streaming"]
        self.assertEqual(streaming["reported_token_request_count"], 1)
        self.assertEqual(streaming["missing_token_usage_requests"], 1)
        self.assertEqual(streaming["invalid_token_usage_requests"], 1)
        self.assertIsNone(streaming["output_tokens_per_second"])
        prometheus = format_prometheus_metrics(metrics)
        self.assertIn(
            "triton_benchmark_streaming_missing_token_usage_requests", prometheus
        )
        self.assertIn(
            "triton_benchmark_streaming_invalid_token_usage_requests", prometheus
        )
        self.assertNotIn(
            "triton_benchmark_streaming_output_tokens_per_second{", prometheus
        )
        cost = build_cost_model(
            metrics,
            CostModelConfig(output_tokens_per_request=128),
        )
        self.assertEqual(cost["workload"]["output_tokens_source"], "configured estimate")
        self.assertEqual(cost["workload"]["successful_output_tokens"], 384)

    def test_measures_streaming_completion_events(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            payload = None
            traceparent = None

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                length = int(self.headers["Content-Length"])
                Handler.payload = json.loads(self.rfile.read(length))
                Handler.traceparent = self.headers.get("traceparent")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                request_parts = Handler.traceparent.split("-")
                response_span_id = (
                    "2222222222222222"
                    if request_parts[2] == "1111111111111111"
                    else "1111111111111111"
                )
                self.send_header(
                    "traceparent",
                    f"00-{request_parts[1]}-{response_span_id}-01",
                )
                self.end_headers()
                events = [
                    {"choices": [{"text": "hello"}]},
                    {"choices": [{"text": " world"}]},
                    {"choices": [], "usage": {"completion_tokens": 2}},
                ]
                for event in events:
                    self.wfile.write(
                        f"data: {json.dumps(event)}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()
                    time.sleep(0.005)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = OpenAICompatibleStreamingClient(
                server_url=f"http://127.0.0.1:{server.server_port}",
                model_name="review-model",
                prompt="synthetic benchmark prompt",
                max_tokens=8,
                timeout_seconds=5.0,
                propagate_trace_context=True,
            )
            observation = client.infer()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(observation.observed_output_chunks, 2)
        self.assertEqual(observation.reported_output_tokens, 2)
        self.assertEqual(observation.output_bytes, len("hello world".encode("utf-8")))
        self.assertEqual(observation.response_trace_context, "matched")
        self.assertGreaterEqual(observation.time_to_first_token_ms, 0.0)
        self.assertGreaterEqual(observation.inter_chunk_latency_ms, 0.0)
        self.assertEqual(Handler.payload["model"], "review-model")
        self.assertEqual(Handler.payload["max_tokens"], 8)
        self.assertTrue(Handler.payload["stream"])
        self.assertEqual(Handler.payload["stream_options"], {"include_usage": True})
        self.assertEqual(Handler.payload["temperature"], 0)
        self.assertIsNotNone(Handler.traceparent)
        self.assertRegex(
            Handler.traceparent,
            r"^00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-01$",
        )

    def test_openai_trace_context_is_disabled_by_default(self) -> None:
        client = OpenAICompatibleStreamingClient(
            server_url="http://127.0.0.1:8000",
            model_name="review-model",
            prompt="synthetic prompt",
            max_tokens=8,
            timeout_seconds=5.0,
        )

        self.assertFalse(client.propagate_trace_context)

    def test_does_not_classify_response_context_when_propagation_is_disabled(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                length = int(self.headers["Content-Length"])
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header(
                    "traceparent",
                    "00-4bf92f3577b34da6a3ce929d0e0e4736-1111111111111111-01",
                )
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"text":"ok"}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = OpenAICompatibleStreamingClient(
                server_url=f"http://127.0.0.1:{server.server_port}",
                model_name="review-model",
                prompt="synthetic prompt",
                max_tokens=8,
                timeout_seconds=5.0,
            )
            observation = client.infer()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertIsNone(observation.response_trace_context)

    def test_retry_uses_a_fresh_trace_context_for_each_http_attempt(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            traceparents: list[str] = []

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
                length = int(self.headers["Content-Length"])
                self.rfile.read(length)
                Handler.traceparents.append(self.headers["traceparent"])
                if len(Handler.traceparents) == 1:
                    self.send_response(503)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"text":"ok"}]}\n\n')
                self.wfile.write(
                    b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = OpenAICompatibleStreamingClient(
                server_url=f"http://127.0.0.1:{server.server_port}",
                model_name="review-model",
                prompt="synthetic prompt",
                max_tokens=8,
                timeout_seconds=5.0,
                propagate_trace_context=True,
            )
            result = execute_with_retries(client, retries=1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertTrue(result.ok)
        self.assertEqual(result.attempt_count, 2)
        self.assertEqual(len(Handler.traceparents), 2)
        self.assertEqual(len(set(Handler.traceparents)), 2)
        for traceparent in Handler.traceparents:
            self.assertRegex(
                traceparent,
                r"^00-(?!0{32})[0-9a-f]{32}-(?!0{16})[0-9a-f]{16}-01$",
            )


if __name__ == "__main__":
    unittest.main()
