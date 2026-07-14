from pathlib import Path


# Define the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define mGBA-related directories
MGBA_DIR = PROJECT_ROOT / "mgba"
MGBA_ROMS_DIR = MGBA_DIR / "roms"
MGBA_SAVESTATES_DIR = MGBA_DIR / "roms"
MGBA_SAVES_DIR = MGBA_DIR / "roms"
MGBA_SCRIPTS_DIR = MGBA_DIR / "scripts"

# Define the notebooks directory
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Define runtime directories and state file path
RUNTIME_DIR = PROJECT_ROOT / "runtime"
STATE_DIR = RUNTIME_DIR / "state"
STATE_PATH = STATE_DIR / "state.json"

# Define run output directories
RUNS_DIR = PROJECT_ROOT / "runs"
PPO_RUNS_DIR = RUNS_DIR / "ppo"
DQN_RUNS_DIR = RUNS_DIR / "dqn"


# Create important project directories if they do not exist
def ensure_project_dirs() -> None:
    for path in (
        STATE_DIR,
        PPO_RUNS_DIR,
        DQN_RUNS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


# Ensure required directories exist at import time
ensure_project_dirs()