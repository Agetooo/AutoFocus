"""Run with the path to a built af_runtime executable."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    executable = Path(sys.argv[1]).resolve()
    studio = Path(__file__).resolve().parents[1] / "af-studio" / "studio.py"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        binary = root / "demo.afcfg"
        trace = root / "trace.csv"
        profile_path = root / "profile.json"

        def export(*args):
            subprocess.run([sys.executable, str(studio), "--export", str(binary), *args],
                           check=True)

        def run(*args):
            return subprocess.run([str(executable), "--simulate", str(binary), *args],
                                  capture_output=True, text=True)

        export()
        original = binary.read_bytes()
        result = run(str(trace))
        assert result.returncode == 0 and "SIMULATED LOCK position=50" in result.stdout, result
        with trace.open(newline="") as source:
            samples = list(csv.DictReader(source))
        assert len(samples) > 6 and all(row["source"] == "simulated" for row in samples)
        profile = json.loads(binary.with_suffix(".debug.json").read_text(encoding="utf-8"))
        assert all(lane["paxel_weights"] for lane in profile["lanes"])
        assert any(0 < weight["area_fraction"] < 1 for lane in profile["lanes"]
                   for weight in lane["paxel_weights"])
        print("[PASS] trapezoid export, coarse/fine, outlier filtering and lock")

        profile["strategy"] = "weighted"
        profile["lanes"][0]["vertices"][0][0] += 4
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        export("--profile", str(profile_path))
        assert binary.read_bytes() != original and run().returncode == 0
        print("[PASS] edited ROI and weighted strategy")

        binary.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        result = run()
        assert result.returncode == 2 and "CRC mismatch" in result.stderr, result
        print("[PASS] corrupt configuration rejected")

        for lane in profile["lanes"]:
            lane["floor"] = 0.98
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        export("--profile", str(profile_path))
        result = run()
        assert result.returncode == 1 and "INSUFFICIENT_FOCUS fallback=50" in result.stdout, result
        print("[PASS] no lock below lane floors")

        profile["search"]["timeout_ms"] = 32
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        export("--profile", str(profile_path))
        result = run()
        assert result.returncode == 1 and "TIMEOUT fallback=50" in result.stdout, result
        print("[PASS] timeout and fallback")


if __name__ == "__main__":
    main()
