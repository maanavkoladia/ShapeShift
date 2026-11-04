"""Array configurations and buffer policies for the 128x128 study.

Nothing here alters simulator behaviour: every entry is an ordinary
`systolic.Config(rows, cols, wave_rows)` passed to the unmodified model.

Buffer requirements follow docs/architecture.md exactly:
  A-input (nonstationary) buffer  >= wave_rows * rows  words
  output accumulation buffer      >= wave_rows * cols  words
A "word" is one operand element (A) or one accumulator element (output). No
bit width is assumed. These are required capacities implied by the schedule,
not simulated SRAMs (no banks, ports, or conflicts are modeled).
"""
from dataclasses import dataclass

# Fixed-buffer policy budget, chosen to equal the 128x128 baseline's own
# requirement at wave_rows=128 (128*128 = 16,384 words each).
A_BUFFER_BUDGET_WORDS = 16384
OUT_BUFFER_BUDGET_WORDS = 16384
BASELINE_WAVE_ROWS = 128


@dataclass(frozen=True)
class ArrayConfig:
    rows: int
    cols: int
    wave_rows: int

    @property
    def name(self):
        return f"{self.rows}x{self.cols}_w{self.wave_rows}"

    @property
    def pes(self):
        return self.rows * self.cols

    @property
    def a_buffer_words(self):
        return self.wave_rows * self.rows

    @property
    def out_buffer_words(self):
        return self.wave_rows * self.cols


def fixed_buffer_wave_rows(rows, cols, a_budget=A_BUFFER_BUDGET_WORDS,
                           out_budget=OUT_BUFFER_BUDGET_WORDS):
    """Largest integer wave length whose A and output requirements fit the budgets."""
    w = min(a_budget // rows, out_budget // cols)
    if w < 1:
        raise ValueError("Budget too small for one M row")
    return w


BASELINE = ArrayConfig(128, 128, BASELINE_WAVE_ROWS)
WAVE_SWEEP = [ArrayConfig(128, 128, w) for w in (32, 64, 128, 256, 512, 1024)]
SQUARE_SIZES = (16, 32, 64, 128, 256)
RECT_EQUAL_PE = ((64, 256), (128, 128), (256, 64))  # (rows, cols), 16,384 PEs each

# Policy A: fixed wave length (only array dimensions change).
SQUARE_FIXED_WAVE = [ArrayConfig(d, d, BASELINE_WAVE_ROWS) for d in SQUARE_SIZES]
RECT_FIXED_WAVE = [ArrayConfig(r, c, BASELINE_WAVE_ROWS) for r, c in RECT_EQUAL_PE]
# Policy B: fixed A-input and output buffer budgets (wave length adapts).
SQUARE_FIXED_BUFFER = [ArrayConfig(d, d, fixed_buffer_wave_rows(d, d)) for d in SQUARE_SIZES]
RECT_FIXED_BUFFER = [ArrayConfig(r, c, fixed_buffer_wave_rows(r, c)) for r, c in RECT_EQUAL_PE]

STUDIES = {
    "wave_sweep_128x128": WAVE_SWEEP,
    "square_fixed_wave": SQUARE_FIXED_WAVE,
    "square_fixed_buffer": SQUARE_FIXED_BUFFER,
    "rect_equal_pe_fixed_wave": RECT_FIXED_WAVE,
    "rect_equal_pe_fixed_buffer": RECT_FIXED_BUFFER,
}


def all_configs():
    """Distinct configs, baseline first (it carries the largest workload set)."""
    seen = [BASELINE]
    for configs in STUDIES.values():
        for cfg in configs:
            if cfg not in seen:
                seen.append(cfg)
    return seen


def config_studies(cfg):
    return sorted(name for name, configs in STUDIES.items() if cfg in configs)
