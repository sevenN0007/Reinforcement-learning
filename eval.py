#оцінка агента
import ale_py  
import subprocess
import sys
from pathlib import Path

ENV_ID = "SpaceInvadersNoFrameskip-v4"
ALGO = "dqn"

def main():
    root = Path(__file__).resolve().parent
    logs_dir = root / "logs"

    cmd = [
        sys.executable,
        "-m", "rl_zoo3.enjoy",
        "--algo", ALGO,
        "--env", ENV_ID,
        "--folder", str(logs_dir),
    ]

    subprocess.run(cmd)

if __name__ == "__main__":
    main()

