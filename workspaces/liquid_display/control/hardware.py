"""Behavioral mixed-signal hardware and indicative benchtop budgets."""
from dataclasses import dataclass

import numpy as np

FPS = 60
TONES = np.arange(1, 9) * 480.
SENSORS = 8


@dataclass(frozen=True)
class Board:
    name: str
    ports: int
    dac_bits: int
    adc_bits: int
    sample_hz: int
    clock_hz: float
    jitter_s: float
    compute_macs_s: float
    memory_bytes: int
    off_frame_w: float
    frame_idle_w: float
    link_bps: float
    link_latency_s: float
    eye_hz: int
    bom_usd: tuple


BOARDS = (
    Board('MCU', 4, 12, 12, 12000, 480e6, 500e-9, 50e6, 512 * 1024,
          .65, .25, 12e6, .001, 120, (170, 340)),
    Board('FPGA', 8, 16, 16, 48000, 100e6, 10e-9, 800e6, 225 * 1024,
          2.5, .42, 100e6, .0002, 240, (320, 620)),
    Board('GPU + FPGA', 8, 16, 16, 48000, 100e6, 10e-9, 20e9, 8 * 2**30,
          12.5, .42, 1e9, .001, 240, (570, 1020)),
)


def quantize(x, bits):
    scale = 2**(bits - 1) - 1
    return np.rint(np.clip(x, -1., 1.) * scale) / scale


def project(x, radius=1.):
    """Shared electrical budget on complex carrier envelopes (L2 ball)."""
    return x / max(1., np.linalg.norm(x) / radius)


class Exciter:
    """Phase-accumulator DDS, synchronized DAC and complex lock-in readback."""
    def __init__(self, board, tones=TONES):
        self.board = board
        self.tones = tones
        self.phase_word = np.rint(tones / board.sample_hz * 2**32).astype(np.int64)
        self.samples = 0

    def emit(self, envelope, dt, rng):
        count = round(self.board.sample_hz * dt)
        indices = np.arange(self.samples, self.samples + count)
        words = (indices[:, None] * self.phase_word) % 2**32
        phase = words * (2 * np.pi / 2**32)
        ideal = np.exp(1j * phase)
        skew = rng.normal(0, self.board.jitter_s, (count, 1))
        rf = np.exp(1j * (phase + 2 * np.pi * skew * self.tones))
        # Keep worst-case simultaneous crest factor inside the converter range.
        backoff = np.sqrt(len(self.tones))
        samples = quantize((rf @ envelope.T).real / backoff, self.board.dac_bits)
        basis = np.column_stack([ideal.real, -ideal.imag])
        demod = np.linalg.lstsq(basis, samples, rcond=None)[0] * backoff
        self.samples += count
        half = len(self.tones)
        return (demod[:half] + 1j * demod[half:]).T, float(np.mean(samples**2))


def load_budget(board, states, pixels, control_hz=480, iterations=8):
    # Two real quadratures per tone; forward + adjoint per optimizer step.
    commands = board.ports * len(TONES) * 2
    # Optimizer includes retinal forward/adjoint and state-drive projections.
    matrices = states * (pixels + commands)
    macs = iterations * 4 * matrices
    packet_bits = 16 * commands + 128
    compute_s = macs / board.compute_macs_s
    # One 120-Hz-duration signed pilot pair per identified quadrature plus holdout.
    calibration_s = 2 * commands / 120 + 8 / FPS
    spi_load_s = 24 * board.ports / 20e6
    dac_settle_s = 5e-6 if board.dac_bits == 16 else 3e-6
    return dict(
        ports=board.ports, carrier_tones_hz=TONES.tolist(), quadratures=commands,
        excitation_bandwidth_hz=float(TONES[-1] + control_hz / 2),
        dac_bits=board.dac_bits, adc_bits=board.adc_bits, dac_per_port_Sps=board.sample_hz,
        dac_spi_clock_MHz=20, dac_load_us=1e6*spi_load_s, assumed_dac_settle_us=1e6*dac_settle_s,
        dac_timing_margin_us=1e6*(1/board.sample_hz-spi_load_s-dac_settle_s),
        assumed_dac_bipolar_peak_V=20, input_rms_budget=1.,
        adc_aggregate_Sps=control_hz * SENSORS, clock_hz=board.clock_hz,
        clock_tick_ns=1e9 / board.clock_hz, assumed_trigger_jitter_ns=1e9 * board.jitter_s,
        jitter_phase_rms_deg=360 * TONES[-1] * board.jitter_s,
        dds_frequency_resolution_hz=board.sample_hz / 2**32,
        eye_sample_hz=board.eye_hz, inference_MMAC_s=macs * control_hz / 1e6,
        dense_model_bytes=4 * matrices, available_memory_bytes=board.memory_bytes,
        dense_model_fits=4 * matrices <= board.memory_bytes,
        modeled_inverse_ms=1000 * compute_s,
        eye_acquisition_period_ms=1000/board.eye_hz,
        retinal_exposure_ms=1000/FPS,
        fixed_slot_ms=1000/control_hz,
        host_command_Mbps=packet_bits * control_hz / 1e6,
        feedback_Mbps=(16 * SENSORS * control_hz + 96 * board.eye_hz) / 1e6,
        raw_dac_payload_Mbps=board.sample_hz * board.ports * board.dac_bits / 1e6,
        command_latency_ms=1000 * (compute_s + board.link_latency_s + packet_bits / board.link_bps),
        estimated_pilot_floor_s=calibration_s,
        off_frame_W=board.off_frame_w, frame_idle_W=board.frame_idle_w,
        estimated_bom_USD=list(board.bom_usd))
