import subprocess
import sys


def test_train_script_smoke():
    # run a tiny step count to ensure script imports and runs
    cmd = [sys.executable, "-m", "model.train_distill", "--steps", "1", "--batch-size", "1", "--seq-len", "8", "--amp", "none", "--no-kd"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode == 0, proc.stderr


