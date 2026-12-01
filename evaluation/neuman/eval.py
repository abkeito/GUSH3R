import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import run
from interpolation import single_human

if __name__ == "__main__":
    run(__file__, single_human)
