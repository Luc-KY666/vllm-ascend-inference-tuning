from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "pypto-emulate" / "scripts" / "install_sleep_hook.py"


class SleepHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("install_sleep_hook", HOOK)
        assert spec is not None and spec.loader is not None
        cls.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hook)

    def test_device_stub_is_the_sleep_replacement(self) -> None:
        source = self.hook._stub_source(
            {
                "duration_us": 10.0,
                "control_outputs": [
                    {
                        "strategy": "constant_token",
                        "arg_index": 1,
                        "token_id": 2813,
                        "padding_value": 0,
                    }
                ],
            },
            zero_duration=False,
        )
        self.assertIn("get_sys_cnt()", source)
        self.assertIn("= 2813;", source)
        self.assertIn("pipe_barrier(PIPE_ALL)", source)
        self.assertNotIn("sleep_until", source)

    def test_timewarp_uses_same_device_stub_without_delay(self) -> None:
        source = self.hook._stub_source(
            {"duration_us": 10.0, "control_outputs": []},
            zero_duration=True,
        )
        self.assertNotIn("get_sys_cnt()", source)
        self.assertIn('__asm__ volatile("nop" ::: "memory")', source)

    def test_sleep_maps_public_environment_to_a2a3_impl(self) -> None:
        plan = Path(tempfile.mkstemp(prefix="sleep-plan-", suffix=".json")[1])
        try:
            plan.write_text(
                '{"schema_version":1,"execution_mode":"sleep","backend":"a2a3"}',
                encoding="ascii",
            )
            implementation = self.hook._load_impl()
            with mock.patch.object(implementation, "install") as install:
                with mock.patch.dict(
                    os.environ,
                    {
                        "PYPTO_SLEEP_PLAN": str(plan),
                        "PYPTO_SLEEP_AUDIT": "/tmp/sleep-audit.jsonl",
                        "PYPTO_SLEEP_ZERO_DURATION": "1",
                    },
                    clear=True,
                ):
                    self.hook.install()
                    self.assertEqual(os.environ["PYPTO_NATIVE_DELAY_PLAN"], str(plan))
                    self.assertEqual(os.environ["PYPTO_NATIVE_DELAY_AUDIT"], "/tmp/sleep-audit.jsonl")
                    self.assertEqual(os.environ["PYPTO_NATIVE_DELAY_ZERO"], "1")
            install.assert_called_once()

        finally:
            plan.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
