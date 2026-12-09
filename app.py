"""Root Streamlit entry point; delegate to the maintained app in bc_app/."""
from pathlib import Path
import runpy
import sys

APP_DIR = Path(__file__).resolve().parent / "bc_app"
APP_FILE = APP_DIR / "app.py"

if not APP_FILE.exists():
    raise FileNotFoundError(f"Streamlit application file not found: {APP_FILE}")

# Make the app's adjacent training module importable when Cloud runs this root file.
sys.path.insert(0, str(APP_DIR))

# Execute the maintained application, which includes the UCTH and Korle Bu integrations.
runpy.run_path(str(APP_FILE), run_name="__main__")
