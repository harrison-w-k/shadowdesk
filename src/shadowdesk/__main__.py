"""CLI entry: starts the server and prints the window URLs."""

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from shadowdesk.calibration import CalibrationError
from shadowdesk.camera import CameraManager, VideoFileSource
from shadowdesk.settings import SettingsError
from shadowdesk.zones import ZoneError
from shadowdesk.server import DEFAULT_DATA_DIR, DEFAULT_PROJECTOR_SIZE, LOCAL_HOSTS, create_app



def allowed_hosts(bind: str) -> tuple[str, ...]:
    """Local names, plus the address the server was told to listen on."""
    if bind in ("0.0.0.0", "::", ""):
        return LOCAL_HOSTS  # listening everywhere: still only answer to local names
    extra = f"[{bind}]" if ":" in bind else bind
    return LOCAL_HOSTS if extra in LOCAL_HOSTS else LOCAL_HOSTS + (extra,)


def main() -> None:
    parser = argparse.ArgumentParser(prog="shadowdesk", description="Run the ShadowDesk server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--width", type=int, default=DEFAULT_PROJECTOR_SIZE[0],
                        help="projector width in pixels (use its native resolution)")
    parser.add_argument("--height", type=int, default=DEFAULT_PROJECTOR_SIZE[1],
                        help="projector height in pixels")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR,
                        help="folder for calibration.json and other per-machine files")
    parser.add_argument("--dry-run", action="store_true",
                        help="log what desk elements would do instead of pressing keys")
    parser.add_argument("--clip", type=Path,
                        help="play this recorded video (looped) instead of a live camera, for testing")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    camera = None
    if args.clip:
        if not args.clip.exists():
            sys.exit(f"ShadowDesk can't start: clip {args.clip} not found")
        # Every camera index plays the clip; resolution requests are ignored.
        camera = CameraManager(lambda index, width, height: VideoFileSource(str(args.clip)))
    try:
        app = create_app((args.width, args.height), camera=camera, data_dir=args.data, dry_run=args.dry_run,
                         allowed_hosts=allowed_hosts(args.host))
    except (CalibrationError, ZoneError, SettingsError) as exc:  # a broken data file
        sys.exit(f"ShadowDesk can't start: {exc}")

    base = f"http://{args.host}:{args.port}"
    print(f"ShadowDesk running. Projector size {args.width}x{args.height}.")
    if args.clip:
        print(f"  Camera: playing {args.clip} instead of a live camera")
    print(f"  Setup page:     {base}/setup  (check projector and camera)")
    print(f"  Calibrate:      {base}/calibrate  (line the camera up with the desk)")
    print(f"  Shadow pointer: {base}/shadow")
    print(f"  Elements:       {base}/elements  (buttons on the desk)")
    if args.dry_run:
        print("  Dry run: elements log what they would do instead of pressing keys")
    print(f"  Projector page: {base}/projector  (drag it to the projector display, press F11)")
    print("  Press Ctrl+C to stop.", flush=True)
    # The camera preview is a never-ending stream; don't wait on it at shutdown.
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
