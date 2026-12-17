# Dice-Under-Cup Physical AI Sensor Fusion (Vision + Audio + 240 Hz 3D Physics)

> **Reference Implementation (MIT)** by **Eng. Ibrahim Elghazaly** — AI Solutions Lead @ ELARABY Group & Founder @ [Learn AI Academy](https://tantajobs.com)

Viral clips often caption "AI guessed the dice under an opaque cup" as pure LLM magic. In reality, inferring an unseen physical state inside an opaque container is **Multimodal Physical AI & Sensor Fusion** — combining three deterministic engineering stages:

1. **Computer Vision Cup-Rim Tracking (`track_cup_rim_trajectory`)**: Extracts 2D metric position, velocity, and acceleration `(x, y, vx, vy, ax, ay)` from 30 fps footage.
2. **Acoustic Impact Onset Detection (`detect_acoustic_impacts`)**: High-pass pre-emphasis + adaptive RMS peak detection isolates exact millisecond timestamps of every die-to-wall impact inside the cup.
3. **240 Hz 3D Rigid-Body Monte Carlo Inference (`RigidBodyDiceSim240Hz` + `infer_hidden_dice_posterior`)**: Simulates 128+ physics particles with quaternion orientation (`SO(3)`) and scores every trajectory against the detected acoustic hits to compute the posterior distribution `P(face = 1..6)`.

### Why This Matters for Real Factories & Enterprises
The exact same **Vision + Audio + Physics Digital Twin** architecture powers non-invasive industrial diagnostics — detecting hidden bearing faults, gearbox wear, and closed-line anomalies **without opening the machine**.

## Run & Test Locally (Zero External Dependencies)
```bash
python3 dice_cup_sensor_fusion.py
python3 -m pytest -v
```

*(Note: Educational Physical AI reference implementation — zero external GPU required.)*
