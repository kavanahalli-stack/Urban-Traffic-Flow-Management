"""
FINAL MASTER PIPELINE
Urban Traffic Flow Management System

Runs Objectives 1, 2, 3 and 4 in sequence,
then runs the automated test suite to verify
the complete project.
"""

import os
import sys
import subprocess
from pathlib import Path


# =========================================================
# PROJECT ROOT
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

# Make project root available for backend imports
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


print("\n" + "=" * 70)
print("       URBAN TRAFFIC FLOW MANAGEMENT SYSTEM")
print("              FINAL MASTER PIPELINE")
print("=" * 70)

print(f"\nProject root: {ROOT}")


# =========================================================
# HELPER FUNCTION
# =========================================================

def run_script(script_path, name):
    """Run a Python script and report PASS/FAIL."""

    print("\n" + "-" * 70)
    print(f"RUNNING {name}")
    print("-" * 70)

    full_path = ROOT / script_path

    if not full_path.exists():
        print(f"[FAIL] File not found: {full_path}")
        return False

    print(f"Script: {full_path}")

    try:
        result = subprocess.run(
            [sys.executable, str(full_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True
        )

        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print("\n--- STDERR ---")
            print(result.stderr)

        if result.returncode == 0:
            print(f"[PASS] {name}")
            return True

        print(f"[FAIL] {name}")
        print(f"Return code: {result.returncode}")
        return False

    except Exception as e:
        print(f"[FAIL] {name}")
        print(f"Error: {e}")
        return False


# =========================================================
# OBJECTIVE 1
# DYNAMIC KNOWLEDGE GRAPH
# =========================================================

print("\n" + "=" * 70)
print("OBJECTIVE 1 - DYNAMIC KNOWLEDGE GRAPH")
print("=" * 70)

objective1 = run_script(
    "backend/app/knowledge_graph/run_objective1.py",
    "Objective 1 - Dynamic Knowledge Graph"
)


# =========================================================
# OBJECTIVE 2
# UNCERTAINTY-AWARE LSTM
# =========================================================

print("\n" + "=" * 70)
print("OBJECTIVE 2 - UNCERTAINTY-AWARE LSTM")
print("=" * 70)

objective2 = run_script(
    "backend/app/prediction/run_objective2.py",
    "Objective 2 - Uncertainty-Aware LSTM"
)


# =========================================================
# OBJECTIVE 3
# MULTI-OBJECTIVE ROUTE OPTIMIZATION
# =========================================================

print("\n" + "=" * 70)
print("OBJECTIVE 3 - MULTI-OBJECTIVE ROUTE OPTIMIZATION")
print("=" * 70)

objective3 = run_script(
    "backend/app/optimization/run_objective3.py",
    "Objective 3 - Multi-Objective Route Optimization"
)


# =========================================================
# OBJECTIVE 4
# EXPLAINABLE ROUTE RECOMMENDATION
# =========================================================

print("\n" + "=" * 70)
print("OBJECTIVE 4 - EXPLAINABLE ROUTE RECOMMENDATION")
print("=" * 70)

objective4 = run_script(
    "backend/app/explainability/run_objective4.py",
    "Objective 4 - Explainable Route Recommendation"
)


# =========================================================
# AUTOMATED TESTS
# =========================================================

print("\n" + "=" * 70)
print("RUNNING AUTOMATED TEST SUITE")
print("=" * 70)

try:
    test_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "backend/tests",
            "-p",
            "test_*.py",
            "-v"
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True
    )

    if test_result.stdout:
        print(test_result.stdout)

    if test_result.stderr:
        print("\n--- TEST STDERR ---")
        print(test_result.stderr)

    tests_passed = test_result.returncode == 0

except Exception as e:
    print(f"[FAIL] Could not run tests: {e}")
    tests_passed = False


# =========================================================
# VERIFY IMPORTANT OUTPUT DIRECTORIES
# =========================================================

print("\n" + "=" * 70)
print("VERIFYING PROJECT OUTPUTS")
print("=" * 70)

expected_directories = [
    ROOT / "results",
    ROOT / "results" / "graphs",
]

outputs_ok = True

for directory in expected_directories:
    if directory.exists():
        print(f"[OK] {directory}")
    else:
        print(f"[WARNING] Missing: {directory}")
        outputs_ok = False


# =========================================================
# FINAL STATUS
# =========================================================

print("\n" + "=" * 70)
print("                FINAL PROJECT STATUS")
print("=" * 70)

print(
    "PASS   | Objective 1 - Dynamic Knowledge Graph"
    if objective1
    else
    "FAIL   | Objective 1 - Dynamic Knowledge Graph"
)

print(
    "PASS   | Objective 2 - Uncertainty-Aware LSTM"
    if objective2
    else
    "FAIL   | Objective 2 - Uncertainty-Aware LSTM"
)

print(
    "PASS   | Objective 3 - Multi-Objective Route Optimization"
    if objective3
    else
    "FAIL   | Objective 3 - Multi-Objective Route Optimization"
)

print(
    "PASS   | Objective 4 - Explainable Route Recommendation"
    if objective4
    else
    "FAIL   | Objective 4 - Explainable Route Recommendation"
)

print(
    "PASS   | Automated Test Suite"
    if tests_passed
    else
    "FAIL   | Automated Test Suite"
)


# =========================================================
# OVERALL RESULT
# =========================================================

all_passed = (
    objective1
    and objective2
    and objective3
    and objective4
    and tests_passed
)

print("\n" + "=" * 70)

if all_passed:
    print("       FINAL MASTER PIPELINE COMPLETED SUCCESSFULLY")
    print("       ALL FOUR OBJECTIVES ARE AVAILABLE")
    print("       AUTOMATED TESTS PASSED")
else:
    print("       FINAL MASTER PIPELINE COMPLETED WITH ERRORS")
    print("       CHECK THE FAILED OBJECTIVE ABOVE")

print("=" * 70)

print("\nPipeline execution finished.")