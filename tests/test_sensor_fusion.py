import math
import random
from dice_cup_sensor_fusion import (
    FACE_NORMALS,
    RigidBodyDiceSim240Hz,
    acoustic_alignment_loss,
    detect_acoustic_impacts,
    infer_hidden_dice_posterior,
    quat_integrate,
    quat_normalize,
    resolve_top_face,
    track_cup_rim_trajectory,
)


def _sample_shake_keyframes(frames: int = 90, fps: float = 30.0):
    centers = []
    for f in range(frames):
        t = f / fps
        amp = 115.0 if 0.4 <= t <= 2.1 else 0.0
        centers.append((320.0 + amp * math.cos(18.0 * t), 390.0 + amp * math.sin(18.0 * t)))
    return track_cup_rim_trajectory(centers, fps=fps)


def test_cup_rim_tracker_returns_metric_acceleration():
    kfs = _sample_shake_keyframes()
    assert len(kfs) == 90
    max_accel = max(math.hypot(k.ax, k.ay) for k in kfs)
    assert max_accel > 2.0


def test_cup_rim_tracker_requires_minimum_frames():
    try:
        track_cup_rim_trajectory([(0.0, 0.0), (1.0, 1.0)])
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_acoustic_impact_detector_finds_sharp_clicks():
    sr = 8000
    samples = [0.001 * math.sin(2 * math.pi * 40 * i / sr) for i in range(sr * 2)]
    expected_times = [0.35, 0.72, 1.15, 1.58]
    for t in expected_times:
        idx = int(t * sr)
        samples[idx] += 0.95
        samples[idx + 1] -= 0.80
        samples[idx + 2] += 0.50
    detected = detect_acoustic_impacts(samples, sample_rate=sr, threshold_sigma=3.0)
    assert len(detected) == len(expected_times)
    for d, e in zip(detected, expected_times):
        assert abs(d - e) < 0.025


def test_quaternion_integration_preserves_unit_norm():
    q = (1.0, 0.0, 0.0, 0.0)
    for _ in range(240):
        q = quat_integrate(q, (12.5, -8.3, 4.1), 1.0 / 240.0)
    norm = math.sqrt(sum(c * c for c in q))
    assert abs(norm - 1.0) < 1e-9


def test_resolve_top_face_identity_and_90deg_rotations():
    assert resolve_top_face((1.0, 0.0, 0.0, 0.0)) == 3
    # Rotate +90 deg around Y maps +X (face 4) or -X (face 6) to +Z
    q_y90 = quat_normalize((math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0))
    assert resolve_top_face(q_y90) in (4, 6)
    # 180 deg around X flips face 3 (+Z) to face 1 (-Z)
    assert resolve_top_face((0.0, 1.0, 0.0, 0.0)) == 1
    assert len(FACE_NORMALS) == 6


def test_rigid_body_sim_generates_wall_contacts():
    kfs = _sample_shake_keyframes()
    sim = RigidBodyDiceSim240Hz()
    face, contacts = sim.simulate(kfs, rng=random.Random(42))
    assert face in range(1, 7)
    assert len(contacts) >= 3
    assert contacts == tuple(sorted(contacts))


def test_acoustic_alignment_loss_zero_on_identical_impacts():
    hits = [0.5, 0.9, 1.4]
    assert acoustic_alignment_loss(hits, hits) == 0.0
    assert acoustic_alignment_loss([0.5, 0.9], [0.5, 1.5]) > 0.0


def test_monte_carlo_posterior_deterministic_and_normalized():
    kfs = _sample_shake_keyframes()
    real_hits = [0.52, 0.71, 0.89, 1.08, 1.26, 1.45, 1.63, 1.82]
    r1 = infer_hidden_dice_posterior(kfs, real_hits, num_particles=64, seed=2304)
    r2 = infer_hidden_dice_posterior(kfs, real_hits, num_particles=64, seed=2304)
    assert r1 == r2
    assert r1.predicted_face in range(1, 7)
    assert abs(sum(r1.probabilities.values()) - 1.0) < 0.01
    assert r1.detected_hits == len(real_hits)
