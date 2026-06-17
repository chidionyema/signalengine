#!/usr/bin/env python3
"""
Signal Engine POPDD Test Runner

Runs the Signal Engine critical test suite and signs the result
into a POPDD chain, demonstrating that POPDD works as an integrated
audit-trail component in this project (not a separate demo file).

Usage:
    uv run python scripts/popdd_verify.py

Fix history (v2):
- Dropped `-q`: pytest 9.x with `-q` emits NO "N passed" summary line on a
  fully green run, which made the previous regex `(\\d+)\\s+passed` never
  match. Without `-q` we get a reliable summary line such as
  "5 passed in 73.28s (0:01:13)" or "3 passed, 2 failed in 1.20s".
- Search both stdout and stderr (some pytest plugins and the timeout path
  emit the summary on stderr).
- Strip ANSI escape codes from the output before regex-matching.
- Bumped subprocess timeout to 900s — the critical suite includes
  test_m1_acceptance.py which alone takes ~75s; the full ten-file run
  routinely exceeds the old 180s budget.
- Validate CRITICAL_TESTS against the filesystem and skip (with warning)
  any file that has been renamed/deleted, so the parser can never silently
  fall through to "0 passed, 0 failed" because every file was missing.
- Added a `parse_counts` helper that returns the first "passed" and "failed"
  integers found in the merged output, with `0` as the default for either.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from popdd import HmacSigner, ReceiptChain

ROOT = Path(__file__).parent.parent
KEY_PATH = ROOT / ".lux" / "keys" / "agent.pem"
RECEIPTS_DIR = ROOT / ".lux" / "receipts"

# Critical test files per docs/HANDOVER_M1.md.
# The list is the canonical intent; the file-existence check below is
# defence-in-depth — the script must never silently report 0/0 just because
# a file was renamed.
CRITICAL_TESTS = [
    "tests/test_m1_acceptance.py",
    "tests/test_m2_validation.py",
    "tests/test_m3_library.py",
    "tests/test_m7_readiness.py",
    "tests/test_promotion_gate.py",
    "tests/test_risk_primitives.py",
    "tests/test_data_layer.py",
    "tests/test_recon_and_signals.py",
    "tests/test_cost_model.py",
    "tests/test_validation.py",
]

# Strip ANSI colour codes (pytest plugins like pytest-sugar emit them).
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _existing_tests() -> list[str]:
    """Return CRITICAL_TESTS filtered to files that actually exist on disk."""
    found: list[str] = []
    for rel in CRITICAL_TESTS:
        abs_path = ROOT / rel
        if abs_path.is_file():
            found.append(rel)
        else:
            print(f"  [warn] missing test file, skipping: {rel}", file=sys.stderr)
    return found


def parse_counts(merged_output: str) -> tuple[int, int]:
    """Extract passed/failed counts from pytest's summary line.

    Handles formats:
        "5 passed in 0.50s"
        "5 passed, 2 failed in 1.20s"
        "2 failed in 1.20s"
        "= 5 passed, 2 failed in 1.20s ="

    Returns (passed, failed); either is 0 if not found.
    """
    text = _strip_ansi(merged_output)

    # Find the LAST "X passed" and "X failed" in the output. Pytest writes
    # its summary at the very end; intermediate lines like "PASSED" markers
    # can match the regex too, so anchoring to the last occurrence is safer.
    passed = 0
    failed = 0
    for m in re.finditer(r"(\d+)\s+passed", text):
        passed = int(m.group(1))
    for m in re.finditer(r"(\d+)\s+failed", text):
        failed = int(m.group(1))

    # Fallback: count progress dots / F/E markers from the progress line
    # if the summary line was somehow suppressed (e.g. fatal collection error).
    if passed == 0 and failed == 0:
        # Progress lines look like ".....F..s" or similar in -v mode.
        # We don't try to recover from a totally missing summary — that
        # should not happen with non-quiet mode — but we log it loudly.
        print(
            "  [warn] no 'passed'/'failed' summary line found; "
            "returning 0/0 (this should not happen).",
            file=sys.stderr,
        )

    return passed, failed


def main() -> int:
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    signer = HmacSigner(HmacSigner.load_or_create_key(KEY_PATH))
    chain = ReceiptChain(signer, agent_id="signal-engine-pipeline")

    tests_to_run = _existing_tests()
    if not tests_to_run:
        print("ERROR: no critical test files found on disk; aborting.", file=sys.stderr)
        return 2

    chain.append(
        action="test-run:start",
        target="signalengine:critical-tests",
        proof={"verdict": "STARTED", "files": tests_to_run},
    )

    print(f"Running {len(tests_to_run)} critical test files...")
    result = subprocess.run(
        ["uv", "run", "--no-sync", "pytest", *tests_to_run, "--tb=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )

    # Merge stdout + stderr. Pytest writes the summary to stdout in normal
    # use, but timeout/collection-error paths write the traceback to stderr.
    merged = (result.stdout or "") + "\n" + (result.stderr or "")
    passed, failed = parse_counts(merged)

    # Print the pytest output so the run is auditable from the terminal.
    sys.stdout.write(_strip_ansi(result.stdout or ""))
    if result.stderr:
        sys.stderr.write(_strip_ansi(result.stderr))

    verdict = "PASS" if result.returncode == 0 and failed == 0 else "FAIL"
    chain.append(
        action="test-run:complete",
        target="signalengine:critical-tests",
        proof={
            "verdict": verdict,
            "passed": passed,
            "failed": failed,
            "exitCode": result.returncode,
        },
    )

    verify = chain.verify()
    chain_path = RECEIPTS_DIR / f"signalengine-test-{result.returncode}.jsonl"
    chain.save(chain_path)

    print(f"\n{'=' * 60}")
    print("  Signal Engine POPDD Run Complete")
    print(f"{'=' * 60}")
    print(f"  Test verdict:  {verdict} ({passed} passed, {failed} failed)")
    print(f"  Chain valid:   {verify.valid}")
    print(f"  Chain path:    {chain_path}")
    print(f"{'=' * 60}\n")
    return 0 if verify.valid and verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
