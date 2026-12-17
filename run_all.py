"""Run in a fresh working directory; derived data are written next to these scripts."""
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for script in ("test_qca.py", "simulation_qq.py", "vqc_demo.py", "order_agent.py", "figures.py"):
        subprocess.run([sys.executable, "-B", str(root / script)], cwd=root, check=True)
    print("Completed:", root / "outputs")
