"""Independent CPU contract checks for the serial panel's vLLM timing API."""
from __future__ import annotations

import unittest

from enterprise_router import paired_serial_latency as serial


class SerialLatencyContractTests(unittest.TestCase):
    def test_offline_vllm_stats_are_enabled_for_request_ttft(self):
        # vLLM 0.30.0's offline LLM constructor defaults
        # disable_log_stats=True; RequestOutput.metrics is None in that mode.
        self.assertIs(serial._llm_options("/model")["disable_log_stats"], False)
        self.assertIs(serial.specification(
            serial.ROOT / "data/candidate-router-v1/public-screen-v1"
        )["engine"]["disable_log_stats"], False)


if __name__ == "__main__":
    unittest.main()
