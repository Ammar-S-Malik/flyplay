"""One NeuroMechFly v2 body (FlyGym), driven from Rust over stdin and stdout.

The brain sends a left and a right descending drive each decision; FlyGym's CPG
network and preprogrammed leg steps turn them into joint targets, as in its
hybrid turning controller. A lean loop updates the CPG every `--chunk` physics
steps and lets MuJoCo run the steps in between in C, and renders the compound
eyes once per decision instead of every 2 ms. `--exact` runs FlyGym's own
controller step by step instead (with its stumbling and retraction reflexes), to
check the lean loop against it.

Protocol (little-endian):
  start-up: b"FLYBODY1", u32 ommatidia per eye
  'R' u64 seed            start a new episode
  'S' f32 left f32 right  one decision with these drives
  'V' u8 n, n x f32        values for the recording's brain panel (no reply)
  'Q'                     quit
Each reply: f32 x mm, f32 y mm, f32 heading degrees, u8 flags (1 flipped),
u8 pillars touched since the last reply, f32 target bearing degrees (+ to the left),
f32 target angular radius degrees (0: no target in sight), with --wall-sense f32 distance
to the nearest wall ahead in mm (within 30 degrees of the heading; WALL_FAR if none), then
the ommatidia: eye (L, R) x ommatidium x channel (yellow, pale), u8 0-255.
"""

import argparse
import os
import struct
import sys
import time

import numpy as np

READY = b"FLYBODY1"
FLIPPED = 1
CONTACTS = [f"{leg}{seg}" for leg in ("LF", "LM", "LH", "RF", "RM", "RH")
            for seg in ("Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5")]


BODY_GEOMS = ["Thorax", "A1A2", "A3", "A4", "A5", "A6", "Head", "LEye", "REye"]
WALL_FRICTION = 0.05  # slippery walls: sticky feet can't climb them
ROAM_RADIUS = 1.5  # mm
ROAM_FAR = 30.0  # a pillar left this far behind moves back near the fly
MEDKIT_NEAR = 6.0  # mm: a medkit never appears closer than this to the fly
MEDKIT_APART = 4.0  # mm between medkits
WALL_FAR = 99.0  # mm: no wall ahead nearer than this
HEAD_MM = 1.5  # mm from the thorax to the front of the head
TARGET_FIELD = 170.0  # degrees either side of the heading the eyes cover
TOUCH = ROAM_RADIUS + 0.5  # the thorax this close to a pillar's axis touches it


def make_sim(vision: bool, timestep: float, pillars=(), shade: float = 1.0, roaming: int = 0, arena_xml=None, plain_floor: bool = False,
             follow: bool = False):
    from flygym_gymnasium import Fly
    from flygym_gymnasium.arena import FlatTerrain
    from flygym_gymnasium.preprogrammed import all_leg_dofs
    from flygym_gymnasium.examples.locomotion import HybridTurningController

    from flygym_gymnasium.preprogrammed import get_collision_geometries

    # In a Doom room the head and body must hit walls too, not just the legs (FlyGym's default).
    collide = get_collision_geometries("legs") + (BODY_GEOMS if arena_xml else [])
    fly = Fly(enable_adhesion=True, draw_adhesion=False, enable_vision=vision, render_raw_vision=False,
              contact_sensor_placements=CONTACTS, actuated_joints=all_leg_dofs, floor_collisions=collide)
    if follow:
        # A camera that follows the fly from behind and above, without turning with it. In an
        # arena it looks almost straight down from above the ceiling, which `frame` hides.
        pos, y = ((0, -8, 28), (0, 0.96, 0.27)) if arena_xml else ((0, -16, 14), (0, 0.66, 0.75))
        fly.model.find("body", "Thorax").add(
            "camera", name="follow", mode="track", pos=pos, xyaxes=(1, 0, 0) + y, fovy=50)
    # FlyGym's default floor is drawn 100 mm out (it collides everywhere); past it the eyes see a
    # white void, which flies reach within a T1 episode. Draw it 1 m out instead.
    arena = FlatTerrain(size=(1000, 1000))
    for mat in arena.root_element.find_all("material"):
        mat.texrepeat = (100, 100)  # keep FlyGym's 10 mm squares
    if plain_floor:
        # One grey instead of FlyGym's chequers, whose edges flow past the eyes as the fly walks.
        for tex in arena.root_element.find_all("texture"):
            tex.rgb2 = tex.rgb1 = (0.35, 0.35, 0.35)
    if arena_xml:
        # A section of a Doom map (`flyplay arena`): walls and a ceiling, added straight into the
        # arena's world (FlyGym pairs the legs with arena geoms by name, which attaching would change).
        import xml.etree.ElementTree as ET

        for g in ET.parse(arena_xml).getroot().iter("geom"):
            attrs = {k: (v if k in ("name", "type") else [float(t) for t in v.split()]) for k, v in g.attrib.items()}
            arena.root_element.worldbody.add("geom", **attrs)
    for i, (x, y, r) in enumerate(pillars):
        # Pillars 3 mm tall, of brightness `shade`, placed relative to where the fly starts (facing +x, +y to its left).
        arena.root_element.worldbody.add(
            "geom", name=f"pillar{i}", type="cylinder", size=(r, 1.5), pos=(x, y, 1.5), rgba=(shade, shade, shade, 1),
            contype=0, conaffinity=0,
        )
    for i in range(roaming):
        # Task T1: pillars placed by the episode seed; they don't collide, so touching is walking up to one.
        arena.root_element.worldbody.add(
            "geom", name=f"roam{i}", type="cylinder", size=(ROAM_RADIUS, 1.5), pos=(1e3, 1e3, 1.5),
            rgba=(shade, shade, shade, 1), contype=0, conaffinity=0,
        )
    return HybridTurningController(fly=fly, cameras=[], arena=arena, timestep=timestep)


class Body:
    def __init__(self, vision: bool, chunk: int, exact: bool, decision_s: float, timestep: float = 1e-4, pillars=(), shade: float = 1.0,
                 roaming: int = 0, mirror: bool = False, arena_xml=None, plain_floor: bool = False,
                 record=None, label: str = "", wall_sense: bool = False, panel=()):
        import mujoco

        self.mujoco = mujoco
        self.sim = make_sim(vision, timestep, pillars, shade, roaming, arena_xml, plain_floor, follow=bool(record))
        self.record, self.label, self.frames, self.last_eyes = record, label, [], None
        self.panel_names, self.panel_now, self.panel_history = list(panel), [], []
        self.mirror = mirror
        self.vision, self.exact = vision, exact
        self.chunk = 1 if exact else chunk
        self.steps = round(decision_s / timestep)
        assert self.steps % self.chunk == 0, "decision must be a whole number of chunks"
        fly, phys = self.sim.fly, self.sim.physics
        self.m, self.d = phys.model.ptr, phys.data.ptr
        self.act_ids = np.array(phys.bind(fly.actuators).element_id)
        self.adh_ids = np.array(phys.bind(fly.adhesion_actuators).element_id)
        self.thorax = phys.bind(fly.thorax).element_id
        self.n_omm = fly.retina.num_ommatidia_per_eye if vision else 0
        self.wall_sense, self.wall_ids, self.wall_segments = wall_sense, set(), None
        if arena_xml:
            walls = {i for i in range(self.m.ngeom)
                     if (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(("wall", "ceiling"))}
            on_wall = np.isin(self.m.pair_geom2, list(walls)) | np.isin(self.m.pair_geom1, list(walls))
            self.m.pair_friction[on_wall, :2] = WALL_FRICTION
            # Walls stop the head and body but not the legs: legs that touch a wall push the
            # fly up it and over onto its back. A contact margin no geometry can reach turns
            # a leg-wall pair off (MuJoCo has no per-pair switch).
            body_ids = {mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"{fly.name}/{g}") for g in BODY_GEOMS}
            fly_side = np.where(np.isin(self.m.pair_geom1, list(walls)), self.m.pair_geom2, self.m.pair_geom1)
            self.m.pair_margin[on_wall & ~np.isin(fly_side, list(body_ids))] = -1e3
            self.wall_ids = walls
        self.targets = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"pillar{i}") for i in range(len(pillars))]
        self.roam = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"roam{i}") for i in range(roaming)]
        assert all(g >= 0 for g in self.roam), "roaming pillars not found in the model"
        self.rng = np.random.default_rng(0)
        self.touches = 0
        # In a Doom room, roaming pillars are medkits: they appear only on free floor
        # (spots.txt, written next to arena.xml by `flyplay arena`).
        self.spots = None
        if arena_xml and roaming:
            self.spots = np.loadtxt(os.path.join(os.path.dirname(arena_xml), "spots.txt"), ndmin=2)

    def reset(self, seed: int):
        self.sim.reset(seed=seed)
        cpg = self.sim.cpg_network
        cpg.timestep = self.sim.timestep * self.chunk
        self.rng = np.random.default_rng(seed)
        self.touches = 0
        for g in self.roam:
            self.m.geom_pos[g, :2] = (1e3, 1e3)  # out of the way while the others are placed
        for g in self.roam:
            self.place(g, 5.0, 30.0)
        self.mujoco.mj_kinematics(self.m, self.d)
        self.frames = []  # a recording keeps only the last episode
        self.panel_history = []

    def place(self, g, near, far):
        """Put pillar geom `g` at a random spot `near` to `far` mm from the fly."""
        x, y, _ = self.d.xpos[self.thorax]
        if self.spots is not None:
            # A medkit in a room: any free spot at least MEDKIT_NEAR from the fly and
            # MEDKIT_APART from the other medkits (the room is too small for `far`).
            others = np.array([self.m.geom_pos[o, :2] for o in self.roam if o != g])
            ok = np.hypot(self.spots[:, 0] - x, self.spots[:, 1] - y) >= MEDKIT_NEAR
            for ox, oy in others:
                ok &= np.hypot(self.spots[:, 0] - ox, self.spots[:, 1] - oy) >= MEDKIT_APART
            choice = self.spots[ok] if ok.any() else self.spots
            self.m.geom_pos[g, :2] = choice[self.rng.integers(len(choice))]
            return
        a = self.rng.uniform(-np.pi, np.pi)
        r = self.rng.uniform(near, far)
        self.m.geom_pos[g, :2] = (x + r * np.cos(a), y + r * np.sin(a))

    def check_touches(self):
        x, y, _ = self.d.xpos[self.thorax]
        rot = self.d.xmat[self.thorax].reshape(3, 3)
        # In a room, the head reaching a medkit picks it up, as walking over one does in Doom
        # (from the thorax alone, a fly nosing a medkit stops ~1.5 mm short of a touch).
        hx, hy = x + HEAD_MM * rot[0, 0], y + HEAD_MM * rot[1, 0]
        moved = False
        for g in self.roam:
            px, py = self.m.geom_pos[g, :2]
            d2 = (px - x) ** 2 + (py - y) ** 2
            head_in = self.spots is not None and (px - hx) ** 2 + (py - hy) ** 2 < (ROAM_RADIUS + 0.3) ** 2
            if d2 < TOUCH ** 2 or head_in:
                self.touches += 1
                self.place(g, 8.0, 25.0)  # a touched pillar reappears elsewhere, like Doom's medkits
                moved = True
            elif d2 > ROAM_FAR ** 2 and self.spots is None:
                # Keep the same density of pillars around the fly wherever it walks, so walking
                # far away is no worse or better than staying near the start.
                self.place(g, 10.0, 25.0)
                moved = True
        if moved:
            self.mujoco.mj_kinematics(self.m, self.d)

    def decide(self, left: float, right: float):
        sim = self.sim
        if self.exact:
            action = np.array([left, right])
            for _ in range(self.steps):
                sim.step(action)
        else:
            cpg, steps = sim.cpg_network, sim.preprogrammed_steps
            cpg.intrinsic_amps = np.repeat(np.abs([left, right]), 3)
            freqs = sim.intrinsic_freqs.copy()
            freqs[:3] *= 1 if left > 0 else -1
            freqs[3:] *= 1 if right > 0 else -1
            cpg.intrinsic_freqs = freqs
            for _ in range(self.steps // self.chunk):
                cpg.step()
                joints = np.concatenate([steps.get_joint_angles(leg, cpg.curr_phases[i], cpg.curr_magnitudes[i])
                                         for i, leg in enumerate(steps.legs)])
                adhesion = [steps.get_adhesion_onoff(leg, cpg.curr_phases[i]) for i, leg in enumerate(steps.legs)]
                self.d.ctrl[self.act_ids] = joints
                self.d.ctrl[self.adh_ids] = adhesion
                self.mujoco.mj_step(self.m, self.d, nstep=self.chunk)
        self.check_touches()
        return self.observe()

    def target(self, x, y, heading):
        """The pillar or medkit that looks biggest and isn't hidden behind a wall: its bearing
        (degrees, + to the left) and angular radius (degrees); (0, 0) if none is in sight.
        Mirrored, the bearing flips, as the eyes do."""
        best = (0.0, 0.0)
        for g in self.targets + self.roam:
            px, py = self.m.geom_pos[g, :2]
            r = self.m.geom_size[g, 0]
            dx, dy = px - x, py - y
            dist = float(np.hypot(dx, dy))
            if dist <= r + 0.1:
                continue
            bearing = (np.degrees(np.arctan2(dy, dx)) - heading + 180.0) % 360.0 - 180.0
            if abs(bearing) > TARGET_FIELD:
                continue
            size = float(np.degrees(np.arcsin(min(1.0, r / dist))))
            if size <= best[1]:
                continue
            # Hidden? Cast a ray from just outside the fly toward the pillar's near side.
            u = np.array([dx / dist, dy / dist, 0.0])
            start = np.array([x, y, 0.8]) + 2.0 * u
            hit = np.zeros(1, np.int32)
            reach = self.mujoco.mj_ray(self.m, self.d, start, u, None, 1, -1, hit)
            if 0 <= reach < dist - r - 2.0 - 0.05 and hit[0] != g:
                continue
            best = (float(bearing), size)
        if self.mirror:
            best = (-best[0], best[1])
        return best

    def wall_ahead(self, x, y, heading):
        """Distance in mm from the front of the head to the nearest wall within 30 degrees of
        the heading, from five rays; WALL_FAR if none is nearer. Walls are thin boxes, so this
        is done in 2D against each wall's centre line, less its half-thickness."""
        if not self.wall_ids:
            return WALL_FAR
        if self.wall_segments is None:
            segs = []
            for g in self.wall_ids:
                if not (self.mujoco.mj_id2name(self.m, self.mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("wall"):
                    continue
                c = self.d.geom_xpos[g, :2]
                axis = self.d.geom_xmat[g].reshape(3, 3)[:2, 0]
                half, thick = self.m.geom_size[g, 0], self.m.geom_size[g, 1]
                segs.append((c - half * axis, c + half * axis, thick))
            self.wall_segments = segs
        best = WALL_FAR
        head = np.array([x, y]) + HEAD_MM * np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading))])
        for da in (-30.0, -15.0, 0.0, 15.0, 30.0):
            a = np.radians(heading + da)
            u = np.array([np.cos(a), np.sin(a)])
            for p0, p1, thick in self.wall_segments:
                # Solve head + t*u = p0 + s*(p1 - p0) for t >= 0, s in [0, 1].
                v = p1 - p0
                den = u[0] * v[1] - u[1] * v[0]
                if abs(den) < 1e-9:
                    continue
                w = p0 - head
                t = (w[0] * v[1] - w[1] * v[0]) / den
                sv = (w[0] * u[1] - w[1] * u[0]) / den
                if t >= 0 and 0 <= sv <= 1:
                    best = min(best, max(0.0, float(t) - thick))
        return best

    def observe(self):
        d = self.d
        x, y, _ = d.xpos[self.thorax]
        rot = d.xmat[self.thorax].reshape(3, 3)
        heading = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
        flags = FLIPPED if rot[2, 2] < 0 else 0
        eyes = self.eyes() if self.vision else np.zeros((2, 0, 2), np.uint8)
        if self.record:
            self.frames.append(self.frame(eyes, len(self.frames) * self.steps * self.sim.timestep))
        touches, self.touches = min(self.touches, 255), 0
        bearing, size = self.target(float(x), float(y), float(heading))
        wall = self.wall_ahead(float(x), float(y), float(heading)) if self.wall_sense else None
        return float(x), float(y), float(heading), flags, touches, bearing, size, wall, eyes

    def frame(self, eyes, t):
        """One video frame: the follow camera, with what each eye sees inset at the top."""
        import cv2

        self.total = getattr(self, "total", 0) + self.touches if t > 0 else 0
        # The ceiling is see-through for this camera only (the eyes still see it).
        ceiling = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_GEOM, "ceiling")
        if ceiling >= 0:
            alpha, self.m.geom_rgba[ceiling, 3] = self.m.geom_rgba[ceiling, 3], 0.0
        img = np.ascontiguousarray(self.sim.physics.render(width=960, height=720, camera_id=f"{self.sim.fly.name}/follow"))
        if ceiling >= 0:
            self.m.geom_rgba[ceiling, 3] = alpha
        if eyes.shape[1]:
            retina = self.sim.fly.retina
            views = []
            for e in range(2):
                v = retina.hex_pxls_to_human_readable(eyes[e].max(axis=1).astype(np.float32) / 255.0)
                v = (np.clip(v, 0, 1) * 255).astype(np.uint8)
                views.append(cv2.resize(cv2.cvtColor(v, cv2.COLOR_GRAY2RGB), (200, 176)))
            img[10:186, 10:210] = views[0]
            img[10:186, 750:950] = views[1]
            for x, name in ((10, "left eye"), (750, "right eye")):
                cv2.putText(img, name, (x, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if self.panel_names and self.panel_now:
            self.draw_panel(img)
        thing = "medkits" if self.spots is not None else "pillars touched"
        lines = [self.label, f"{t:4.1f} s   {thing} {self.total}"]
        for i, text in enumerate(l for l in lines if l):
            for colour, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):  # outlined, readable on any background
                cv2.putText(img, text, (230, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, width, cv2.LINE_AA)
        return img

    def draw_panel(self, img):
        """Brain activity under the chase camera: one trace per value over the last 8 s, each
        scaled to the largest value it has reached this episode."""
        import cv2

        self.panel_history.append(list(self.panel_now))
        whole = np.array(self.panel_history, dtype=np.float32)
        hist = whole[-160:]
        top, height, left, width = 520, 190, 10, 940  # each trace spans its own range this episode
        shade = img[top:top + height, left:left + width].astype(np.float32)
        img[top:top + height, left:left + width] = (shade * 0.35).astype(np.uint8)
        colours = [(80, 200, 255), (255, 160, 60), (120, 255, 120), (255, 90, 90), (230, 230, 80), (200, 120, 255)]
        rows = len(self.panel_names)
        row_h = height / rows
        x0 = left + 250  # traces start right of the labels
        for i, name in enumerate(self.panel_names):
            if whole.shape[1] <= i:
                break
            lo, hi = float(whole[:, i].min()), float(whole[:, i].max())
            span = max(hi - lo, 1e-9)
            y0 = top + (i + 1) * row_h - 4
            pts = [(x0 + int(k * (left + width - 10 - x0) / 159), int(y0 - (row_h - 10) * (v - lo) / span))
                   for k, v in enumerate(hist[:, i])]
            c = colours[i % len(colours)]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, c, 2, cv2.LINE_AA)
            cv2.putText(img, name, (left + 6, int(y0 - row_h / 2 + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)

    def save(self):
        if self.record and self.frames:
            import imageio

            imageio.mimwrite(self.record, self.frames, fps=round(1.0 / (self.steps * self.sim.timestep)),
                             quality=8, macro_block_size=8)

    def eyes(self):
        """Render both eyes now and read each ommatidium's two channels."""
        fly, phys = self.sim.fly, self.sim.physics
        cfg = fly.config["vision"]
        for g in fly._geoms_to_hide:
            phys.named.model.geom_rgba[f"{fly.name}/{g}"] = [0.5, 0.5, 0.5, 0]
        raws = [phys.render(width=cfg["raw_img_width_px"], height=cfg["raw_img_height_px"],
                            camera_id=f"{fly.name}/{side}Eye_cam") for side in "LR"]
        if self.mirror:
            # The world mirrored left to right: each eye sees the other eye's view, flipped.
            raws = [raws[1][:, ::-1], raws[0][:, ::-1]]
        out = [fly.retina.raw_image_to_hex_pxls(np.ascontiguousarray(fly.retina.correct_fisheye(raw))) for raw in raws]
        for g in fly._geoms_to_hide:
            phys.named.model.geom_rgba[f"{fly.name}/{g}"] = [0.5, 0.5, 0.5, 1]
        return (np.clip(np.array(out), 0, 1) * 255).round().astype(np.uint8)


def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError
    return b


def serve(body: Body):
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    out.write(READY + struct.pack("<I", body.n_omm))
    out.flush()
    while True:
        try:
            cmd = read_exact(inp, 1)
        except EOFError:
            body.save()
            return
        if cmd == b"Q":
            body.save()
            return
        if cmd == b"R":
            (seed,) = struct.unpack("<Q", read_exact(inp, 8))
            body.reset(seed)
            obs = body.observe()
        elif cmd == b"S":
            left, right = struct.unpack("<ff", read_exact(inp, 8))
            obs = body.decide(left, right)
        elif cmd == b"V":
            (n,) = struct.unpack("<B", read_exact(inp, 1))
            body.panel_now = list(struct.unpack(f"<{n}f", read_exact(inp, 4 * n)))
            continue
        else:
            raise ValueError(f"unknown command {cmd!r}")
        x, y, h, flags, touches, bearing, size, wall, eyes = obs
        head = struct.pack("<fffBBff", x, y, h, flags, touches, bearing, size)
        if wall is not None:
            head += struct.pack("<f", wall)
        out.write(head + eyes.tobytes())
        out.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--chunk", type=int, default=1, help="physics steps per CPG update (lean loop)")
    p.add_argument("--exact", action="store_true", help="FlyGym's own controller, every physics step")
    p.add_argument("--pillar", action="append", default=[], metavar="X,Y,R",
                   help="a dark pillar at (X, Y) mm from the fly's start, radius R mm (repeatable)")
    p.add_argument("--pillar-shade", type=float, default=1.0, help="pillar brightness, 0 black to 1 white")
    p.add_argument("--plain-floor", action="store_true", help="a plain grey floor instead of chequers")
    p.add_argument("--arena", help="an arena.xml from `flyplay arena`: a section of a Doom map")
    p.add_argument("--roaming", type=int, default=0, help="task T1: pillars placed by the episode seed, moved on touch")
    p.add_argument("--mirror", action="store_true", help="mirror the world left to right in the eyes")
    p.add_argument("--record", help="write the last episode as a video (mp4) from a camera following the fly")
    p.add_argument("--label", default="", help="a caption for the recording")
    p.add_argument("--wall-sense", action="store_true", help="also report the distance to the nearest wall ahead")
    p.add_argument("--panel", default="", help="comma-separated names of the brain panel's traces (with --record)")
    p.add_argument("--decision", type=float, default=0.05, help="seconds of fly time per decision")
    a = p.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
    pillars = [tuple(float(v) for v in s.split(",")) for s in a.pillar]
    serve(Body(not a.no_vision, a.chunk, a.exact, a.decision, pillars=pillars, shade=a.pillar_shade,
               roaming=a.roaming, mirror=a.mirror, arena_xml=a.arena,
               plain_floor=a.plain_floor, record=a.record, label=a.label,
               wall_sense=a.wall_sense, panel=[n for n in a.panel.split(",") if n]))


if __name__ == "__main__":
    main()
