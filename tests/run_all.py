#!/usr/bin/env python3
"""Run all test suites and report results."""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

TEST_MODULES = [
    "tests.test_constants",
    "tests.test_geometry",
    "tests.test_controllers",
    "tests.test_partition",
    "tests.test_rl",
]


def run_one(module_name: str) -> tuple:
    """Run all test_* functions in *module_name*.  Returns (passed, failed)."""
    import importlib
    try:
        mod = importlib.import_module(module_name)
    except ImportError as e:
        print(f"  SKIP {module_name}: import error ({e})")
        return 0, 0

    passed = 0
    failed = 0
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            try:
                getattr(mod, name)()
                print(f"  PASS  {name}")
                passed += 1
            except Exception as e:
                print(f"  FAIL  {name}: {e}")
                failed += 1
    return passed, failed


def main():
    total_passed = 0
    total_failed = 0
    total_skipped = 0

    for mod_name in TEST_MODULES:
        print(f"\n{'='*60}")
        print(f"  {mod_name}")
        print(f"{'='*60}")
        p, f = run_one(mod_name)
        if p == 0 and f == 0:
            total_skipped += 1
        total_passed += p
        total_failed += f
        print(f"  → {p} passed, {f} failed")

    print(f"\n{'='*60}")
    print(f"  TOTAL: {total_passed} passed, {total_failed} failed, "
          f"{total_skipped} skipped")
    print(f"{'='*60}")

    return total_failed == 0


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
