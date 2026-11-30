from __future__ import annotations

import unittest

from fastwam.utils.sag_coupling_timing import SAGCouplingExecutionTiming


class _FakeCudaEvent:
    def __init__(self, elapsed_ms: float, calls: list[str], name: str) -> None:
        self.elapsed_ms = elapsed_ms
        self.calls = calls
        self.name = name

    def record(self) -> None:
        self.calls.append(f"record:{self.name}")

    def synchronize(self) -> None:
        self.calls.append(f"synchronize:{self.name}")

    def elapsed_time(self, end_event: "_FakeCudaEvent") -> float:
        self.calls.append(f"elapsed:{self.name}->{end_event.name}")
        return self.elapsed_ms


class SAGCouplingExecutionTimingTest(unittest.TestCase):
    def test_cpu_only_span_has_no_cuda_measurement(self) -> None:
        timing = SAGCouplingExecutionTiming(clock=iter([1.0, 1.001]).__next__)

        with timing.cpu_span("process_noise_cpu"):
            pass

        report = timing.summarize_after_synchronize()

        sample = report["samples"][0]
        summary = report["by_name_and_batch_size"][0]
        self.assertEqual(sample["name"], "process_noise_cpu")
        self.assertIsNone(sample["batch_size"])
        self.assertAlmostEqual(sample["cpu_elapsed_ms"], 1.0)
        self.assertIsNone(sample["cuda_event_ms"])
        self.assertEqual(summary["count"], 1)
        self.assertAlmostEqual(summary["cpu_elapsed_ms"]["mean"], 1.0)
        self.assertIsNone(summary["cuda_event_ms"])

    def test_cuda_span_records_event_and_never_synchronizes(self) -> None:
        calls: list[str] = []
        events = iter(
            [
                _FakeCudaEvent(2.5, calls, "start"),
                _FakeCudaEvent(0.0, calls, "end"),
            ]
        )
        timing = SAGCouplingExecutionTiming(
            event_factory=lambda: next(events),
            clock=iter([1.0, 1.004]).__next__,
        )

        with timing.cuda_span("action_dit_forward", batch_size=4):
            calls.append("body")

        report = timing.summarize_after_synchronize()

        self.assertEqual(
            calls,
            ["record:start", "body", "record:end", "elapsed:start->end"],
        )
        sample = report["samples"][0]
        self.assertEqual(sample["name"], "action_dit_forward")
        self.assertEqual(sample["batch_size"], 4)
        self.assertAlmostEqual(sample["cpu_elapsed_ms"], 4.0)
        self.assertEqual(sample["cuda_event_ms"], 2.5)


if __name__ == "__main__":
    unittest.main()
