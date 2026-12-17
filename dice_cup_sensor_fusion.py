"""
Multimodal Physical AI Reference Implementation:
Vision Cup-Rim Tracking + Acoustic Impact Detection + 240 Hz 3D Rigid-Body Monte Carlo Inference
License: MIT — Eng. Ibrahim Elghazaly | Learn AI Academy (https://tantajobs.com)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

# Standard right-handed die face normals in local cube coordinates (opposite faces sum to 7)
FACE_NORMALS: Dict[int, Tuple[float, float, float]] = {
    1: (0.0, 0.0, -1.0),
    2: (0.0, -1.0, 0.0),
    3: (0.0, 0.0, 1.0),   # Starting top face = 3 (matches visual start state)
    4: (1.0, 0.0, 0.0),
    5: (0.0, 1.0, 0.0),
    6: (-1.0, 0.0, 0.0),
}


@dataclass(frozen=True)
class CupKeyframe:
    t_sec: float
    x: float
    y: float
    vx: float
    vy: float
    ax: float
    ay: float


@dataclass(frozen=True)
class ParticleOutcome:
    particle_id: int
    top_face: int
    sim_contact_times: Tuple[float, ...]
    alignment_loss: float
    weight: float


@dataclass(frozen=True)
class PosteriorResult:
    predicted_face: int
    probabilities: Dict[int, float]
    detected_hits: int
    num_particles: int
    best_alignment_loss: float


def track_cup_rim_trajectory(
    rim_centers_px: Sequence[Tuple[float, float]],
    fps: float = 30.0,
    meters_per_pixel: float = 0.00045,
) -> List[CupKeyframe]:
    """Convert tracked 2D cup-rim centers (from OpenCV optical flow/contour tracker)
    into metric position, velocity, and acceleration keyframes."""
    if len(rim_centers_px) < 3:
        raise ValueError("Need at least 3 tracked video frames to compute acceleration.")
    dt = 1.0 / fps
    xs = [pt[0] * meters_per_pixel for pt in rim_centers_px]
    ys = [pt[1] * meters_per_pixel for pt in rim_centers_px]
    n = len(xs)

    vx = [0.0] * n
    vy = [0.0] * n
    for i in range(1, n - 1):
        vx[i] = (xs[i + 1] - xs[i - 1]) / (2.0 * dt)
        vy[i] = (ys[i + 1] - ys[i - 1]) / (2.0 * dt)
    vx[0], vy[0] = (xs[1] - xs[0]) / dt, (ys[1] - ys[0]) / dt
    vx[-1], vy[-1] = (xs[-1] - xs[-2]) / dt, (ys[-1] - ys[-2]) / dt

    keyframes: List[CupKeyframe] = []
    for i in range(n):
        if 0 < i < n - 1:
            ax = (vx[i + 1] - vx[i - 1]) / (2.0 * dt)
            ay = (vy[i + 1] - vy[i - 1]) / (2.0 * dt)
        elif i == 0:
            ax, ay = (vx[1] - vx[0]) / dt, (vy[1] - vy[0]) / dt
        else:
            ax, ay = (vx[-1] - vx[-2]) / dt, (vy[-1] - vy[-2]) / dt
        keyframes.append(CupKeyframe(i * dt, xs[i], ys[i], vx[i], vy[i], ax, ay))
    return keyframes


def detect_acoustic_impacts(
    audio_samples: Sequence[float],
    sample_rate: int = 44100,
    window_ms: float = 8.0,
    threshold_sigma: float = 3.2,
    refractory_ms: float = 28.0,
) -> List[float]:
    """Detect sharp dice-to-cup acoustic impact timestamps via high-pass first-difference energy."""
    if len(audio_samples) < 64:
        return []
    win = max(16, int(sample_rate * window_ms / 1000.0))
    hop = max(8, win // 2)

    # First-order high-pass pre-emphasis isolates sharp plastic/ceramic clicks from hand rumble
    hp = [audio_samples[i] - 0.92 * audio_samples[i - 1] for i in range(1, len(audio_samples))]
    energies: List[Tuple[float, float]] = []
    for start in range(0, len(hp) - win, hop):
        seg = hp[start : start + win]
        rms = math.sqrt(sum(s * s for s in seg) / win)
        t_center = (start + win * 0.5) / sample_rate
        energies.append((t_center, rms))

    if not energies:
        return []
    vals = [e[1] for e in energies]
    mean_e = sum(vals) / len(vals)
    var_e = sum((v - mean_e) ** 2 for v in vals) / len(vals)
    std_e = math.sqrt(var_e)
    cutoff = mean_e + threshold_sigma * max(std_e, 1e-9)

    hits: List[float] = []
    min_gap = refractory_ms / 1000.0
    for i in range(1, len(energies) - 1):
        t_cur, e_cur = energies[i]
        if e_cur > cutoff and e_cur >= energies[i - 1][1] and e_cur >= energies[i + 1][1]:
            if not hits or (t_cur - hits[-1]) >= min_gap:
                hits.append(round(t_cur, 4))
    return hits


def quat_normalize(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    w, x, y, z = q
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return (w / norm, x / norm, y / norm, z / norm)


def quat_integrate(
    q: Tuple[float, float, float, float],
    omega: Tuple[float, float, float],
    dt: float,
) -> Tuple[float, float, float, float]:
    """Integrate orientation quaternion q under angular velocity omega = (wx, wy, wz)."""
    w, x, y, z = q
    wx, wy, wz = omega
    dw = 0.5 * (-x * wx - y * wy - z * wz)
    dx = 0.5 * (w * wx + y * wz - z * wy)
    dy = 0.5 * (w * wy - x * wz + z * wx)
    dz = 0.5 * (w * wz + x * wy - y * wx)
    return quat_normalize((w + dw * dt, x + dx * dt, y + dy * dt, z + dz * dt))


def rotate_vec_by_quat(
    v: Tuple[float, float, float], q: Tuple[float, float, float, float]
) -> Tuple[float, float, float]:
    w, qx, qy, qz = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    )


def resolve_top_face(q: Tuple[float, float, float, float]) -> int:
    """Return the die face (1..6) whose rotated normal aligns most closely with world +Z."""
    best_face = 3
    best_z = -2.0
    for face, normal in FACE_NORMALS.items():
        _, _, rz = rotate_vec_by_quat(normal, q)
        if rz > best_z:
            best_z = rz
            best_face = face
    return best_face


class RigidBodyDiceSim240Hz:
    """240 Hz rigid-body die simulator inside a moving cylindrical cup."""

    def __init__(
        self,
        cup_radius_m: float = 0.036,
        die_half_size_m: float = 0.008,
        restitution: float = 0.54,
        friction_spin: float = 4.2,
    ) -> None:
        self.cup_radius_m = cup_radius_m
        self.die_half_size_m = die_half_size_m
        self.restitution = restitution
        self.friction_spin = friction_spin

    def simulate(
        self,
        cup_keyframes: Sequence[CupKeyframe],
        rng: random.Random,
        dt: float = 1.0 / 240.0,
    ) -> Tuple[int, Tuple[float, ...]]:
        if not cup_keyframes:
            raise ValueError("cup_keyframes cannot be empty")
        duration = cup_keyframes[-1].t_sec
        steps = max(1, int(duration / dt))
        max_r = max(0.005, self.cup_radius_m - self.die_half_size_m)

        # Die position/velocity relative to cup center, with micro physical uncertainty
        rx = rng.uniform(-0.003, 0.003)
        ry = rng.uniform(-0.003, 0.003)
        vx = rng.uniform(-0.02, 0.02)
        vy = rng.uniform(-0.02, 0.02)
        wx = rng.uniform(-0.5, 0.5)
        wy = rng.uniform(-0.5, 0.5)
        wz = rng.uniform(-0.5, 0.5)
        q = (1.0, 0.0, 0.0, 0.0)  # Starts with face 3 on top

        contacts: List[float] = []
        kf_idx = 0
        n_kf = len(cup_keyframes)

        for step in range(steps):
            t = step * dt
            while kf_idx + 1 < n_kf and cup_keyframes[kf_idx + 1].t_sec <= t:
                kf_idx += 1
            kf = cup_keyframes[kf_idx]

            # Inertial acceleration inside accelerating cup frame + slight aerodynamic drag
            vx += (-kf.ax - 1.6 * vx) * dt
            vy += (-kf.ay - 1.6 * vy) * dt
            rx += vx * dt
            ry += vy * dt

            # Cylindrical wall collision impulse + angular torque transfer
            dist = math.hypot(rx, ry)
            if dist > max_r:
                nx, ny = rx / dist, ry / dist
                rx, ry = nx * max_r, ny * max_r
                v_rad = vx * nx + vy * ny
                if v_rad > 0.0:
                    impulse = (1.0 + self.restitution) * v_rad
                    vx -= impulse * nx
                    vy -= impulse * ny
                    # Tangential friction induces tumbling spin about perpendicular axis
                    v_tan = -vx * ny + vy * nx
                    wx += (-ny * impulse * self.friction_spin + rng.gauss(0.0, 0.8)) * 18.0
                    wy += (nx * impulse * self.friction_spin + rng.gauss(0.0, 0.8)) * 18.0
                    wz += (v_tan * self.friction_spin + rng.gauss(0.0, 0.5)) * 10.0
                    if impulse > 0.18 and (not contacts or (t - contacts[-1]) >= 0.025):
                        contacts.append(round(t, 4))

            # Angular damping as die slides on table surface
            wx *= 0.992
            wy *= 0.992
            wz *= 0.990
            q = quat_integrate(q, (wx, wy, wz), dt)

        return resolve_top_face(q), tuple(contacts)


def acoustic_alignment_loss(sim_hits: Sequence[float], real_hits: Sequence[float]) -> float:
    """Symmetric nearest-neighbor timing error (seconds^2) between simulated and real audio hits."""
    if not real_hits and not sim_hits:
        return 0.0
    if not real_hits or not sim_hits:
        return 1.0
    err_r = sum(min((r - s) ** 2 for s in sim_hits) for r in real_hits) / len(real_hits)
    err_s = sum(min((s - r) ** 2 for r in real_hits) for s in sim_hits) / len(sim_hits)
    count_penalty = 0.0004 * abs(len(sim_hits) - len(real_hits))
    return 0.5 * (err_r + err_s) + count_penalty


def infer_hidden_dice_posterior(
    cup_keyframes: Sequence[CupKeyframe],
    real_audio_hits: Sequence[float],
    num_particles: int = 128,
    seed: int = 2304,
    sigma: float = 0.08,
) -> PosteriorResult:
    """Run 128 rigid-body Monte Carlo particles and weight each by acoustic contact alignment."""
    sim = RigidBodyDiceSim240Hz()
    raw_outcomes: List[Tuple[int, int, Tuple[float, ...], float]] = []
    for pid in range(num_particles):
        rng = random.Random(seed + pid * 17)
        face, sim_hits = sim.simulate(cup_keyframes, rng=rng)
        loss = acoustic_alignment_loss(sim_hits, real_audio_hits)
        raw_outcomes.append((pid, face, sim_hits, loss))

    min_loss = min(o[3] for o in raw_outcomes)
    denom = 2.0 * sigma * sigma
    face_weights: Dict[int, float] = {f: 0.0 for f in range(1, 7)}
    total_w = 0.0
    for _, face, _, loss in raw_outcomes:
        w = math.exp(-(loss - min_loss) / denom)
        face_weights[face] += w
        total_w += w

    probs = {f: round(face_weights[f] / total_w, 4) for f in range(1, 7)}
    predicted = max(probs.items(), key=lambda kv: kv[1])[0]
    return PosteriorResult(
        predicted_face=predicted,
        probabilities=probs,
        detected_hits=len(real_audio_hits),
        num_particles=num_particles,
        best_alignment_loss=round(min_loss, 6),
    )


if __name__ == "__main__":
    # Quick reproducible demo: circular cup shake + synthetic acoustic impact impulses
    fps = 30
    centers = []
    for frame in range(90):
        t = frame / fps
        amp = 110.0 if 0.5 <= t <= 2.2 else 0.0
        centers.append((320.0 + amp * math.cos(19.0 * t), 390.0 + amp * math.sin(19.0 * t)))
    keyframes = track_cup_rim_trajectory(centers, fps=fps)
    sample_hits = [0.62, 0.78, 0.95, 1.12, 1.31, 1.49, 1.66, 1.84, 2.02, 2.15]
    result = infer_hidden_dice_posterior(keyframes, sample_hits, num_particles=128, seed=2304)
    print(f"Predicted hidden top face: {result.predicted_face}")
    print(f"Posterior P(1..6): {result.probabilities}")
    print(f"Best acoustic alignment loss: {result.best_alignment_loss}")
