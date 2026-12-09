"""Local load feedback shared by swing training and deployment."""

GRF_GAIN_HZ_PER_BW = 0.5
MAX_CADENCE_FRACTION = 0.2


def stance_phase_rate(phase, nominal_hz, vertical_grf_bw):
    """Return per-foot Hz, using phase [0, pi) for stance."""
    # In stance, load speeds up entry and slows exit; unloading restores
    # nominal cadence. Keep the phase advancing under any load.
    correction = GRF_GAIN_HZ_PER_BW * vertical_grf_bw.clamp(0.0, 1.0) * phase.cos()
    limit = MAX_CADENCE_FRACTION * nominal_hz
    return nominal_hz + correction.clamp(-limit, limit)
