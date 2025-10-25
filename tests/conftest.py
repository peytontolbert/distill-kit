import sys
from pathlib import Path


def pytest_sessionstart(session):
    # Ensure project root is importable so `import model` resolves to our package
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))

