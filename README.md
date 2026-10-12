# Prosthetic Hand Adaptation (Adaptive EMG)

Can an online controller keep recognizing commands when muscle signal strength changes? This study replays public forearm EMG recordings with a controlled gain change. The ten-minute timeline is simulated and does not measure physiological fatigue.

![Minute-by-minute results](emg/results/accuracy.png)

| Minute 10 | Threshold | Fixed classifier | Adaptive classifier |
|---|---:|---:|---:|
| Stable replay | 65.2% | 96.8% | 98.3% |
| Gain falls to 45% | 32.4% | 42.5% | 97.2% |

[Accuracy by minute](emg/results/accuracy.csv) · [Controller code](emg/study.py)

## Reproduce from the repository root

```sh
uv run --locked python -m emg.study
uv run --locked python -m emg.visual
uv run --locked pytest -q
```

The first run downloads the UCI archive. The second command renders the final 16 seconds of participant 01's replay. Each command drives ten MuJoCo finger joints. The graphic projects the simulated joint positions. Fingers have no object contact or grasp-force model.

![Adaptive hand replay](emg/results/hand.gif)

## Method and limits

- [EMG Data for Gestures, UCI Machine Learning Repository](https://doi.org/10.24432/C5ZP5C) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The plots and example are derived from filtered, resampled and gain-modified recordings.
- Each of 36 people provides two sessions from an eight-channel MYO armband. Session one calibrates that person's controller. Session two supplies non-overlapping 250 ms windows with a single label. The reader discards an incomplete trailing row in participant 34's first file.
- The original rest, fist, wrist flexion and wrist extension labels **command** open, power, pinch and tripod poses respectively. Pinch and tripod were not directly measured. Accuracy scores gesture recognition.
- Each seeded replay samples held-out windows with replacement in two-second cues, balancing all four classes every eight seconds. Stable and declining runs use the same windows. Gain drops linearly from 100% to 45% on every channel. Scores average participants equally.
- Thresholds compare mean channel RMS with midpoints between calibrated levels. The classifier finds the nearest eight-channel class centroid. The adaptive version divides by an estimated gain from the preceding 60 seconds of unlabelled activity, bounded to 0.3–1.8. It uses the fixed classifier for the first minute.
- Balanced activity and uniform gain favour this correction. Long rests, changing grip preferences, electrode movement and frequency changes can defeat it. Repeated windows are not independent observations.

## Optional live MyoWare input

**It's a hobby sensor, not a medical device, battery-powered only, and tested on yourself with a parent's agreement.** Use the simulation if those conditions cannot be met. Follow [SparkFun's MyoWare guidance](https://www.sparkfun.com/myoware). Keep the laptop disconnected from its charger, dock, monitor and mains-connected accessories. Nothing in the connected setup may be on mains power while electrodes are attached.

1. With electrodes off, upload [the sketch](emg/myoware/myoware.ino) to an Arduino Uno. Use the manufacturer's wiring instructions for power and ground. The sketch reads the MyoWare ENV output on A0 and sends one average every 250 ms at 115200 baud.
2. From the repository root run `uv run --extra sensor python -m emg.live PORT`, replacing PORT with the Uno serial port. Close the serial monitor first.
3. Follow the four calibration prompts. Rest, light, medium and higher comfortable activity select the four poses. Close the window to stop.

One envelope channel distinguishes activation levels. It cannot reproduce the eight-channel classifier's gesture information. The live demo displays predictions without ground truth. It has not been hardware tested.
