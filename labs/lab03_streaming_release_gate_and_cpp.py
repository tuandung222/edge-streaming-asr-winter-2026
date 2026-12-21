"""Lab 03 (Track C): Fail-closed Release Gate + C++20 edge_asr_cli execution."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from edge_asr.paths import get_native_dir
from edge_asr.release_gate import run_release_gate


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        manifest = run_release_gate(
            run_date="2026-12-21",
            output_dir=td / "gate",
            report_md=td / "report.qmd",
            force=True,
        )
        print(
            f"=== Release Gate ===\n  gate_passed={manifest.gate_passed} "
            f"| android_audit={manifest.android_audit_passed} "
            f"| rtf={manifest.streaming_bench.rtf:.5f} "
            f"| p95={manifest.streaming_bench.chunk_p95_ms:.3f} ms "
            f"| fbank_diff={manifest.fbank_stream_max_diff:.2e}"
        )
        assert manifest.gate_passed

        if shutil.which("cmake"):
            build_dir = td / "build-native"
            subprocess.run(
                [
                    "cmake",
                    "-B",
                    str(build_dir),
                    "-S",
                    str(get_native_dir()),
                    "-DCMAKE_BUILD_TYPE=Release",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["cmake", "--build", str(build_dir), "-j"],
                check=True,
                capture_output=True,
                text=True,
            )
            out = subprocess.run(
                [str(build_dir / "edge_asr_cli")],
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"=== C++20 Native Core ===\n  {out.stdout.strip()}")
            assert "status=PASS" in out.stdout
    print("\nLab 03 PASSED.")


if __name__ == "__main__":
    main()
