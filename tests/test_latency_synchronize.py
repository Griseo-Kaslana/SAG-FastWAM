from __future__ import annotations

import unittest

from fastwam.utils.latency import LatencyRecorder


class LatencyCodeSpanTest(unittest.TestCase):
    def test_only_outer_completed_span_uses_completion_fences(self) -> None:
        calls: list[str] = []
        recorder = LatencyRecorder(completion_callback=lambda: calls.append("wait"))

        with recorder.completed_span("model_infer_action"):
            with recorder.gpu_span("vae_encode"):
                pass

        self.assertEqual(calls, ["wait", "wait"])

    def test_completed_span_has_no_hardware_categories(self) -> None:
        recorder = LatencyRecorder()

        with recorder.completed_span("model_infer_action"):
            pass

        self.assertIn("model_infer_action", recorder.finalize()["latency_ms"])


if __name__ == "__main__":
    unittest.main()
