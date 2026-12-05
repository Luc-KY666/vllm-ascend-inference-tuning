from __future__ import annotations

import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD = ROOT / "pypto-profile" / "scripts" / "run_standalone_workload.py"
BUILDER = ROOT / "pypto-profile" / "scripts" / "build_standalone_request_file.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StandaloneWorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workload = load_module("run_standalone_workload", WORKLOAD)
        cls.builder = load_module("build_standalone_request_file", BUILDER)

    def test_request_file_accepts_schema_object_and_jsonl(self) -> None:
        requests = [
            {"prompt": [1] * 8, "max_tokens": 2},
            {"prompt": [2] * 16, "max_tokens": 4},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            document = root / "requests.json"
            document.write_text(
                json.dumps({"schema_version": 1, "requests": requests}), encoding="ascii"
            )
            jsonl = root / "requests.jsonl"
            jsonl.write_text(
                "".join(json.dumps(request) + "\n" for request in requests), encoding="ascii"
            )
            self.assertEqual(self.workload._load_request_file(document), requests)
            self.assertEqual(self.workload._load_request_file(jsonl), requests)

    def test_measurement_reset_discovers_timewarp_socket_from_control(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            control = Path(temporary) / "control.json"
            control.write_text(
                json.dumps({"schema_version": 1, "socket_path": "/tmp/timewarp.sock"}),
                encoding="ascii",
            )
            client = mock.MagicMock()
            client.__enter__.return_value = client
            client.makefile.return_value.readline.return_value = b'{"ok":true}\n'
            with (
                mock.patch.dict(self.workload.os.environ, {}, clear=True),
                mock.patch.object(self.workload.socket, "socket", return_value=client),
            ):
                self.assertTrue(
                    self.workload._begin_measurement_if_timewarp(control)
                )
            client.connect.assert_called_once_with("/tmp/timewarp.sock")

    def test_device_process_parser_uses_npu_table_pid_without_host_filter(self) -> None:
        completed = mock.Mock(
            returncode=0,
            stdout="Process id:987654321 Process name: Process memory(MB):123\n",
            stderr="",
        )
        with mock.patch.object(self.workload.subprocess, "run", return_value=completed):
            self.assertEqual(self.workload._npu_processes(6), [987654321])

    def test_empty_device_preflight_restarts_stability_after_occupancy(self) -> None:
        samples = iter(([99], [], []))
        clocks = iter((0.0, 1.0, 3.1))
        with mock.patch.object(
            self.workload, "_npu_processes", side_effect=lambda _device: next(samples)
        ), mock.patch.object(
            self.workload.time, "monotonic", side_effect=lambda: next(clocks)
        ), mock.patch.object(self.workload.time, "sleep"):
            result = self.workload._wait_for_empty_devices([6], 2.0)
        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["checks"], 3)

    def test_empty_device_preflight_timeout_fails_closed(self) -> None:
        clocks = iter((0.0, 5.0))
        with mock.patch.object(
            self.workload, "_npu_processes", return_value=[99]
        ), mock.patch.object(
            self.workload.time, "monotonic", side_effect=lambda: next(clocks)
        ):
            with self.assertRaisesRegex(RuntimeError, "occupied=\\{6: \\[99\\]\\}"):
                self.workload._wait_for_empty_devices([6], 60.0, 5.0)

    def test_workload_contract_binds_materialized_request_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = root / "contract.json"
            contract.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "kind": "pypto_workload_contract",
                        "workload_contract_sha256": "a" * 64,
                        "manifest_sha256": "b" * 64,
                    }
                ),
                encoding="ascii",
            )
            requests = root / "requests.json"
            requests.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "workload_contract_sha256": "a" * 64,
                        "manifest_sha256": "b" * 64,
                        "requests": [{"prompt": [1], "max_tokens": 2}],
                    }
                ),
                encoding="ascii",
            )
            binding = self.workload._load_workload_contract(
                contract, [requests], [], False
            )
            self.assertEqual(binding["workload_contract_sha256"], "a" * 64)
            document = json.loads(requests.read_text(encoding="ascii"))
            document["workload_contract_sha256"] = "c" * 64
            requests.write_text(json.dumps(document), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.workload._load_workload_contract(contract, [requests], [], False)

    def test_timewarp_control_is_the_only_allowed_preexisting_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "workload"
            output.mkdir()
            control = output / "timewarp-control.json"
            control.write_text("{}\n", encoding="ascii")
            with mock.patch.dict(
                "os.environ",
                {"PYPTO_STANDALONE_TIMEWARP_CONTROL": str(control)},
                clear=True,
            ):
                self.assertEqual(self.workload._unexpected_output_entries(output), [])
                extra = output / "unexpected.json"
                extra.write_text("{}\n", encoding="ascii")
                self.assertEqual(
                    self.workload._unexpected_output_entries(output), [extra]
                )
            with mock.patch.dict("os.environ", {}, clear=True):
                self.assertCountEqual(
                    self.workload._unexpected_output_entries(output), [control, extra]
                )

    def test_exact_completion_validation_checks_prompt_output_and_finish(self) -> None:
        payload = {"prompt": [7] * 8, "max_tokens": 4}
        response = {
            "usage": {"prompt_tokens": 8, "completion_tokens": 4},
            "choices": [{"finish_reason": "length"}],
        }
        self.workload._validate_exact_completion(payload, response)
        response["usage"]["completion_tokens"] = 3
        with self.assertRaisesRegex(RuntimeError, "completion token mismatch"):
            self.workload._validate_exact_completion(payload, response)

    def test_concurrent_wave_records_real_http_overlap(self) -> None:
        payloads = [{"prompt": [index + 1], "max_tokens": 2} for index in range(4)]

        def request(*_args, payload, **_kwargs):
            time.sleep(0.03)
            return {
                "usage": {"prompt_tokens": len(payload["prompt"]), "completion_tokens": 2},
                "choices": [{"finish_reason": "length"}],
            }

        with mock.patch.object(self.workload, "_request", side_effect=request):
            records, evidence = self.workload._run_payloads(
                "http://127.0.0.1:1", payloads, 1.0, 4, "measure", True
            )
        self.assertEqual([record["index"] for record in records], [1, 2, 3, 4])
        self.assertEqual(evidence["requested_concurrency"], 4)
        self.assertEqual(evidence["peak_http_overlap"], 4)
        self.assertEqual(evidence["waves"], 1)

    def test_concurrent_wave_reports_all_request_failures(self) -> None:
        payloads = [{"prompt": [1]}, {"prompt": [2]}]

        def request(*_args, payload, **_kwargs):
            raise RuntimeError(f"failure-{payload['prompt'][0]}")

        with mock.patch.object(self.workload, "_request", side_effect=request):
            with self.assertRaisesRegex(RuntimeError, "failure-1.*failure-2"):
                self.workload._run_payloads(
                    "http://127.0.0.1:1", payloads, 1.0, 2, "warmup", False
                )

    def test_scheduled_offsets_create_dynamic_client_queue_without_waves(self) -> None:
        payloads = [{"prompt": [index + 1], "max_tokens": 2} for index in range(4)]

        def request(*_args, payload, **_kwargs):
            time.sleep(0.03)
            return {
                "usage": {"prompt_tokens": len(payload["prompt"]), "completion_tokens": 2},
                "choices": [{"finish_reason": "length"}],
            }

        with mock.patch.object(self.workload, "_request", side_effect=request):
            records, evidence = self.workload._run_payloads(
                "http://127.0.0.1:1",
                payloads,
                1.0,
                2,
                "measure",
                True,
                [0.0, 0.0, 0.0, 0.0],
            )
        self.assertEqual(evidence["arrival_mode"], "scheduled_offsets")
        self.assertIsNone(evidence["waves"])
        self.assertEqual(evidence["peak_http_overlap"], 2)
        self.assertGreater(max(record["client_queue_ms"] for record in records), 20.0)
        self.assertTrue(all(record["scheduled_offset_ms"] == 0.0 for record in records))

    def test_repeat_admission_allows_complete_warmup_and_measured_waves(self) -> None:
        args = SimpleNamespace(
            admission_target=16,
            admission_repeat=True,
            request_concurrency=16,
            warmup_concurrency=16,
        )
        warmup = [{"prompt": [1]}] * 16
        measured = [{"prompt": [1]}] * 80
        self.assertIsNone(
            self.workload._admission_validation_error(args, warmup, measured)
        )
        args.warmup_concurrency = 8
        self.assertIn(
            "warmup concurrency",
            self.workload._admission_validation_error(args, warmup, measured),
        )
        args.warmup_concurrency = 16
        self.assertIn(
            "complete measured waves",
            self.workload._admission_validation_error(args, warmup, measured[:-1]),
        )

    def test_hook_bootstrap_chains_existing_sitecustomize_before_local_hooks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            upstream = root / "upstream"
            upstream.mkdir()
            marker = root / "order.txt"
            (upstream / "sitecustomize.py").write_text(
                f"open({str(marker)!r}, 'a', encoding='ascii').write('upstream\\n')\n",
                encoding="ascii",
            )
            hook = root / "hook.py"
            hook.write_text(
                f"def install():\n    open({str(marker)!r}, 'a', encoding='ascii').write('local\\n')\n",
                encoding="ascii",
            )
            source = self.workload._hook_bootstrap_source(
                [("local_test_hook", hook)], str(upstream)
            )
            exec(compile(source, "sitecustomize.py", "exec"), {})
            self.assertEqual(marker.read_text(encoding="ascii"), "upstream\nlocal\n")

    def test_request_builder_is_deterministic_and_exact_length(self) -> None:
        first = self.builder.build_requests(16, (8, 32), (2, 8), [11, 12], "model", 42)
        second = self.builder.build_requests(16, (8, 32), (2, 8), [11, 12], "model", 42)
        self.assertEqual(first, second)
        requests, shapes = first
        self.assertEqual(len(requests), 16)
        self.assertTrue(all(len(request["prompt"]) == shape["input_tokens"] for request, shape in zip(requests, shapes)))
        self.assertTrue(all(request["max_tokens"] == shape["output_tokens"] for request, shape in zip(requests, shapes)))
        self.assertGreater(len({(shape["input_tokens"], shape["output_tokens"]) for shape in shapes}), 1)


if __name__ == "__main__":
    unittest.main()
