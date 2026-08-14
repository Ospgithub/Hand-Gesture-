"""
main.py
-------
GestureControl — Entry point.

Launches the Tkinter GUI and blocks until the window is closed.

Usage:
    python main.py

Requires:
    pip install -r requirements.txt
"""

import logging
import sys
import os
import tkinter as tk

# Configure logging before any imports that might emit logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    # ---- Dependency check ----
    missing = []
    for pkg, imp in [
        ("opencv-python", "cv2"),
        ("mediapipe",     "mediapipe"),
        ("Pillow",        "PIL"),
    ]:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(
            "\n[ERROR] Missing required packages:\n"
            + "\n".join(f"  • {p}" for p in missing)
            + "\n\nRun:  pip install -r requirements.txt\n"
        )
        sys.exit(1)

    # ---- Ensure ui package is importable ----
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from ui.app_window import AppWindow

    logger.info("Starting GestureControl GUI …")

    root = tk.Tk()
    root.geometry("1160x580")
    root.minsize(1000, 560)

    # Modern window icon (generated at runtime as a simple coloured icon)
    try:
        from PIL import Image, ImageTk
        icon_img = Image.new("RGB", (64, 64), color="#7c3aed")
        root.iconphoto(True, ImageTk.PhotoImage(icon_img))
    except Exception:
        pass  # Non-critical

    app = AppWindow(root)
    root.mainloop()

    logger.info("GestureControl closed.")


if __name__ == "__main__":
    main()
