"""Battery-only hobby setup. See README before attaching electrodes."""

import argparse
import numpy as np
from .study import Controller, LABELS


def parse(line):
    value = int(line)
    if not 0 <= value <= 1023:
        raise ValueError("Invalid Uno ADC reading")
    return value


def calibrate(levels):
    levels = np.asarray(levels)
    if levels.shape != (4, 8) or np.any(np.diff(levels.mean(axis=1)) <= 0):
        raise ValueError(
            "Calibration levels overlap or are out of order. Repeat calibration."
        )
    return Controller(levels.reshape(-1, 1), np.repeat(np.arange(4), 8))


def main():
    import serial
    import matplotlib.pyplot as plt
    from .visual import Hand, frame

    parser = argparse.ArgumentParser()
    parser.add_argument("port")
    args = parser.parse_args()
    with serial.Serial(args.port, 115200, timeout=2) as device:
        levels = []
        for cue in ["rest", "light", "medium", "higher comfortable effort"]:
            input(f"Press Enter when ready for two seconds of {cue}. ")
            device.reset_input_buffer()
            device.readline()
            levels.append([parse(device.readline()) for _ in range(8)])
        model = calibrate(levels)
        hand = Hand()
        fig, ax = plt.subplots()
        ax.axis("off")
        display = ax.imshow(frame(hand.move(0), "Waiting for signal"))
        device.reset_input_buffer()
        device.readline()
        while plt.fignum_exists(fig.number):
            value = parse(device.readline())
            _, fixed, adapt = model.step(np.array([value]))
            display.set_data(
                frame(
                    hand.move(adapt),
                    f"Fixed: {LABELS[fixed]}    Adaptive: {LABELS[adapt]}",
                )
            )
            plt.pause(0.01)


if __name__ == "__main__":
    main()
