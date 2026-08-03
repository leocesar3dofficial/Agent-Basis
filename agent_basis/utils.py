import os
from pathlib import Path


class Utils:
    
    @staticmethod
    def load_dotenv(path: Path | None = None) -> None:
        dotenv_path = path or Path(__file__).resolve().parents[1] / ".env"
        print(f"Loading environment variables from: {dotenv_path}")
        if not dotenv_path.exists():
            print(f"File not found: {dotenv_path}")
            return

        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if "=" in line:
                key, value = line.split("=", 1)
            elif ":" in line:
                key, value = line.split(":", 1)
            else:
                continue

            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
            print(f"Loaded environment variable: {key.strip()}")
