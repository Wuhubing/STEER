"""Packaging invariants: the core package needs NumPy only, and `import steer` never imports the GPU stack."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_import_steer_does_not_import_gpu_stack():
    code = ("import sys, steer, steer.tables, steer.audit_replay, steer.stats; "
            "bad = [m for m in ('torch', 'triton', 'transformers', 'steer.gpu') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_core_modules_import_only_stdlib_and_numpy():
    import ast
    allowed = {"numpy", "steer"} | set(sys.stdlib_module_names)
    for p in (ROOT / "steer").glob("*.py"):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module.split(".")[0]]
            else:
                continue
            assert set(names) <= allowed, (p.name, names)


def test_audit_replay_is_stdlib_only():
    import ast
    tree = ast.parse((ROOT / "steer/audit_replay.py").read_text())
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= set(sys.stdlib_module_names), mods


def test_public_api():
    import steer
    assert steer.EVIDENCE_COMMIT.startswith("e70636c")
    assert steer.STEER_DEFAULT == dict(name="ema", signal="z", mode="all")
    assert {"lru", "belady", "ema", "random", "sieve", "s3fifo", "arc", "lfu", "fifo", "lru2", "infllm_eq1",
            "arkvale", "powerlaw", "score"} <= set(steer.POLICIES)
    for removed in ("rank", "hybrid", "linear", "holt", "holt_std", "lazy", "co2", "s3fifo_v2orig"):
        assert removed not in steer.POLICIES
    assert not hasattr(steer.pool, "online_run")
