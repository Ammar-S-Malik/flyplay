"""Play Super Mario Kart by keyboard through FlyPlay's libretro frontend, to make save states.

Milestone 1 needs one save state per course: Time Trial, 50cc, the countdown just finished.
Drive the menus to that moment, then press F5 to save. Also handy for watching RAM by hand.

    uv run python smk/play.py --save ../data/smk/states/mario-circuit-1.state

Keys: arrows steer, X = B (accelerate), Z = Y (brake), S = A, A = X, Q = L, W = R,
Enter = Start, Right Shift = Select. F5 saves the state to --save, F9 loads it back.
Tab holds fast-forward (4x). Esc quits.
"""

from __future__ import annotations

import argparse
import os
import tkinter as tk

from PIL import Image, ImageTk

import libretro as lr

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
KEYS = {
    "Up": lr.UP,
    "Down": lr.DOWN,
    "Left": lr.LEFT,
    "Right": lr.RIGHT,
    "x": lr.B,
    "z": lr.Y,
    "s": lr.A,
    "a": lr.X,
    "q": lr.L,
    "w": lr.R,
    "Return": lr.START,
    "Shift_R": lr.SELECT,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", default=os.path.join(ROOT, "data", "smk", "snes9x_libretro.dll"))
    p.add_argument("--rom", default=os.path.join(ROOT, "data", "smk", "smk.sfc"))
    p.add_argument("--save", default=os.path.join(ROOT, "data", "smk", "states", "quick.state"))
    p.add_argument("--load", help="a state to start from")
    p.add_argument("--scale", type=int, default=3)
    a = p.parse_args()

    core = lr.Core(a.core, a.rom)
    if a.load:
        with open(a.load, "rb") as f:
            core.load_state(f.read())

    root = tk.Tk()
    root.title("FlyPlay: Super Mario Kart")
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, anchor="w")
    status.pack(fill="x")
    held: set[str] = set()
    fast = [False]

    def down(e: tk.Event) -> None:
        k = e.keysym
        if k == "Escape":
            root.destroy()
        elif k == "Tab":
            fast[0] = True
        elif k == "F5":
            os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
            with open(a.save, "wb") as f:
                f.write(core.save_state())
            status.config(text=f"saved {a.save}")
        elif k == "F9" and os.path.exists(a.save):
            with open(a.save, "rb") as f:
                core.load_state(f.read())
            status.config(text=f"loaded {a.save}")
        else:
            held.add(k)

    def up(e: tk.Event) -> None:
        if e.keysym == "Tab":
            fast[0] = False
        held.discard(e.keysym)

    root.bind("<KeyPress>", down)
    root.bind("<KeyRelease>", up)

    def tick() -> None:
        buttons = 0
        for k in held:
            buttons |= KEYS.get(k, 0)
        core.run(buttons, frames=4 if fast[0] else 1)
        img = Image.fromarray(core.rgb())
        img = img.resize((img.width * a.scale, img.height * a.scale), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        label.config(image=photo)
        label.image = photo  # keep a reference
        root.after(max(1, int(1000 / core.fps)), tick)

    tick()
    root.mainloop()
    core.close()


if __name__ == "__main__":
    main()
