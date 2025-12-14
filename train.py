import subprocess
import sys
from pathlib import Path

ENV_ID = "SpaceInvadersNoFrameskip-v4"
ALGO = "dqn"

def main():
    root = Path(__file__).resolve().parent
    logs_dir = root / "logs"
    cfg_path = root / "dqn.yml"
    logs_dir.mkdir(exist_ok=True)

    if not cfg_path.exists():
        raise FileNotFoundError(f"Не знайдено {cfg_path}")

    cmd = [
        sys.executable, "-m", "rl_zoo3.train",
        "--algo", ALGO,
        "--env", ENV_ID,
        "-f", str(logs_dir),
        "-c", str(cfg_path),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
