"""Run every test file without needing pytest.

    python tests/run_all.py

Imports each tests/test_*.py (script-style checks run on import) and calls every
test_* function in it. Exits non-zero if anything fails. Works with pytest too
(`python -m pytest tests`) if you install it.
"""
import importlib.util, os, sys, traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

failed, passed = [], 0
for name in sorted(os.listdir(os.path.join(ROOT, "tests"))):
    if not (name.startswith("test_") and name.endswith(".py")):
        continue
    print(f"\n===== {name}")
    try:
        spec = importlib.util.spec_from_file_location(name[:-3], os.path.join(ROOT, "tests", name))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fns = [getattr(mod, f) for f in dir(mod) if f.startswith("test_") and callable(getattr(mod, f))]
        for fn in fns:
            fn()
            print(f"  PASS {fn.__name__}")
        passed += max(len(fns), 1)
    except Exception:
        traceback.print_exc()
        failed.append(name)

print("\n" + ("ALL TESTS PASSED" if not failed else f"FAILED: {', '.join(failed)}")
      + f"  ({passed} checks passed)")
sys.exit(1 if failed else 0)
