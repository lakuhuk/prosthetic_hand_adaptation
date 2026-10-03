"""Animated two-joint fingers. The palm is fixed."""

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GRIPS = [[0] * 5, [1] * 5, [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]]


class Hand:
    def __init__(self):
        bodies = motors = ""
        for i, (x, y, length) in enumerate(
            [
                (-0.040, -0.018, 0.033),
                (-0.030, 0.038, 0.044),
                (-0.010, 0.042, 0.049),
                (0.010, 0.04, 0.045),
                (0.030, 0.032, 0.036),
            ]
        ):
            angle = 55 if i == 0 else 0
            bodies += f"""
            <body pos="{x} {y} 0" euler="0 0 {angle}">
              <joint name="base{i}"/><geom fromto="0 0 0 0 {length} 0"/>
              <body pos="0 {length} 0">
                <joint name="mid{i}"/><geom fromto="0 0 0 0 {length * 0.85} 0"/>
                <site pos="0 {length * 0.85} 0"/>
              </body>
            </body>"""
            motors += f'<position joint="base{i}"/><position joint="mid{i}"/>'
        self.model = mj.MjModel.from_xml_string(f"""
        <mujoco><option gravity="0 0 0" timestep=".002" integrator="implicitfast"/>
        <default><joint axis="1 0 0" damping=".015" armature=".00015"/>
        <geom type="capsule" size=".007" mass=".015" contype="0" conaffinity="0"/>
        <position kp=".35"/></default>
        <worldbody><geom type="box" size=".04 .04 .01"/>{bodies}</worldbody>
        <actuator>{motors}</actuator></mujoco>""")
        self.data = mj.MjData(self.model)

    def move(self, command, steps=125):
        self.data.ctrl[:] = np.outer(GRIPS[command], [1.18, 1.55]).ravel()
        mj.mj_step(self.model, self.data, nstep=steps)
        return np.stack(
            [self.data.xpos[1::2], self.data.xpos[2::2], self.data.site_xpos], axis=1
        )


def frame(pose, text):
    image = Image.new("RGB", (480, 400), "#10283b")
    draw = ImageDraw.Draw(image)
    draw.text((20, 15), text, font=ImageFont.load_default(size=17), fill="white")

    def project(p):
        x, y, z = p
        return (260 + 1550 * (x + 0.48 * z), 288 - 1550 * (y - 0.29 * z))

    draw.rounded_rectangle((198, 226, 322, 350), 18, "#37647c")
    for finger in pose:
        pts = [project(p) for p in finger]
        draw.line(pts, "#66d6c0", width=20, joint="curve")
        for x, y in pts:
            draw.ellipse((x - 10, y - 10, x + 10, y + 10), "#dbf7f2")
    return image


def animate():
    from .study import ROOT, LABELS

    out = ROOT / "results"
    hand = Hand()
    frames = []
    with np.load(out / "example.npz") as run:
        for i in range(64):
            cmd = run["predicted"][-64 + i, 2]
            truth = run["truth"][-64 + i]
            for _ in range(5):
                pose = hand.move(cmd, 25)
                frames.append(
                    frame(pose, f"Cue: {LABELS[truth]}     Adaptive: {LABELS[cmd]}")
                )
    frames[0].save(
        out / "hand.gif", save_all=True, append_images=frames[1:], duration=50, loop=0
    )


if __name__ == "__main__":
    animate()
