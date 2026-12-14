"""Exercise streaming output acceptance and fail-closed behavior through the CLI."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RESPONSE = b"fixture response"
PRIVATE_PROMPT = "private output-validation fixture prompt"


def run_benchmark(
    *,
    port: str,
    expected_path: Path,
    output_dir: Path,
    num_requests: int,
    warmup_requests: int,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "benchmark.py",
            "--mode",
            "openai",
            "--server-url",
            f"http://127.0.0.1:{port}/v1",
            "--model-name",
            "fixture-model",
            "--openai-prompt",
            PRIVATE_PROMPT,
            "--openai-expected-output-file",
            str(expected_path),
            "--fail-on-output-mismatch",
            "--warmup-requests",
            str(warmup_requests),
            "--num-requests",
            str(num_requests),
            "--concurrency",
            "2",
            "--retries",
            "0",
            "--propagate-trace-context",
            "--prometheus",
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )


def read_artifact(output_dir: Path) -> tuple[dict[str, object], str]:
    artifacts = list(output_dir.glob("benchmark_*.json"))
    assert len(artifacts) == 1, artifacts
    json_text = artifacts[0].read_text(encoding="utf-8")
    prometheus_path = artifacts[0].with_suffix(".prom")
    assert prometheus_path.is_file(), prometheus_path
    serialized = json_text + prometheus_path.read_text(encoding="utf-8")
    return json.loads(json_text), serialized


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="openai-output-validation-") as temp_dir:
        root = Path(temp_dir)
        port_file = root / "port"
        trace_file = root / "traces"
        server = subprocess.Popen(
            [
                sys.executable,
                "tests/openai_fixture_server.py",
                "--port-file",
                str(port_file),
                "--trace-file",
                str(trace_file),
            ],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 10
            while not port_file.exists() and time.monotonic() < deadline:
                if server.poll() is not None:
                    stderr = server.stderr.read() if server.stderr else ""
                    raise AssertionError(f"SSE fixture exited early: {stderr}")
                time.sleep(0.05)
            assert port_file.exists(), "SSE fixture did not become ready"
            port = port_file.read_text(encoding="utf-8").strip()

            matching_reference = root / "private-matching-reference.txt"
            matching_reference.write_bytes(EXPECTED_RESPONSE)
            matching_dir = root / "matching-results"
            matching = run_benchmark(
                port=port,
                expected_path=matching_reference,
                output_dir=matching_dir,
                num_requests=3,
                warmup_requests=1,
            )
            assert matching.returncode == 0, (matching.stdout, matching.stderr)
            metrics, serialized = read_artifact(matching_dir)
            validation = metrics["output_validation"]
            assert validation["comparison"] == "sha256_exact_utf8_response"
            assert validation["request_count"] == 3, validation
            assert validation["compared_responses"] == 3, validation
            assert validation["matching_responses"] == 3, validation
            assert validation["mismatching_responses"] == 0, validation
            assert validation["missing_responses"] == 0, validation
            assert validation["passed"] is True, validation
            assert validation["expected_output_bytes"] == len(EXPECTED_RESPONSE)
            assert validation["response_content_persisted"] is False
            assert validation["digests_persisted"] is False
            assert "triton_benchmark_output_validation_passed" in serialized

            mismatch_reference = root / "private-mismatching-reference.txt"
            mismatch_bytes = b"operator private reference"
            mismatch_reference.write_bytes(mismatch_bytes)
            mismatch_dir = root / "mismatch-results"
            mismatch = run_benchmark(
                port=port,
                expected_path=mismatch_reference,
                output_dir=mismatch_dir,
                num_requests=2,
                warmup_requests=0,
            )
            assert mismatch.returncode == 9, (mismatch.returncode, mismatch.stdout, mismatch.stderr)
            failed_metrics, failed_serialized = read_artifact(mismatch_dir)
            failed_validation = failed_metrics["output_validation"]
            assert failed_validation["request_count"] == 2, failed_validation
            assert failed_validation["compared_responses"] == 2, failed_validation
            assert failed_validation["matching_responses"] == 0, failed_validation
            assert failed_validation["mismatching_responses"] == 2, failed_validation
            assert failed_validation["missing_responses"] == 0, failed_validation
            assert failed_validation["passed"] is False, failed_validation

            digest = hashlib.sha256(mismatch_bytes).hexdigest()
            private_values = (
                str(matching_reference),
                str(mismatch_reference),
                EXPECTED_RESPONSE.decode("utf-8"),
                mismatch_bytes.decode("utf-8"),
                digest,
                PRIVATE_PROMPT,
                "Authorization",
            )
            for private_value in private_values:
                assert private_value not in serialized, private_value
                assert private_value not in failed_serialized, private_value
            print("OpenAI output-validation CLI fixture passed")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


if __name__ == "__main__":
    main()
