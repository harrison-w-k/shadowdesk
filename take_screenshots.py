"""Take screenshots of every page and the projector."""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT_DIR = Path("screenshots")
OUT_DIR.mkdir(exist_ok=True)

server_cmd = [
    sys.executable,
    "-m",
    "shadowdesk",
    "--port",
    "8000",
    "--dry-run",
    "--data",
    "data",
]
print("Starting server:", " ".join(server_cmd))
server_proc = subprocess.Popen(
    server_cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)

try:
    ready = False
    for i in range(40):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=1) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.2)

    if not ready:
        raise RuntimeError("Server did not start in time.")

    print("Server is up and ready.")

    PAGES = [
        ("setup.png", "http://127.0.0.1:8000/setup", "1280,820"),
        ("calibrate.png", "http://127.0.0.1:8000/calibrate", "1280,820"),
        ("shadow.png", "http://127.0.0.1:8000/shadow", "1280,820"),
        ("elements.png", "http://127.0.0.1:8000/elements#select=play-pause", "1280,820"),
        ("projector.png", "http://127.0.0.1:8000/projector", "1280,720"),
    ]

    for name, url, window_size in PAGES:
        out_file = OUT_DIR / name
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--window-size={window_size}",
            "--run-all-compositor-stages-before-draw",
            f"--screenshot={out_file.resolve()}",
            url,
        ]
        print(f"Capturing {name} from {url}...")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if res.returncode != 0:
            print(f"Warning: chrome exited with {res.returncode}: {res.stderr}")
        else:
            print(f"Saved {out_file} ({out_file.stat().st_size} bytes)")

    print("All screenshots taken successfully.")
finally:
    print("Stopping server...")
    server_proc.terminate()
    try:
        server_proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        server_proc.kill()
