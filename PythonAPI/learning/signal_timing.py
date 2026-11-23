"""Deterministic signal phase shared by the benchmark and driver's countdown."""
import math


def signal_phase(seconds, offset, index, count, forced_red=False):
    cycle = 25 * count
    phase = (seconds + offset) % cycle
    local = phase - 25 * index
    if forced_red and seconds < 20:
        state_at_release, wait = signal_phase(20, offset, index, count)
        return 'red', 20 - seconds + (0 if state_at_release == 'green' else wait)
    if 0 <= local < 20:
        return 'green', 20 - local
    if 20 <= local < 23:
        return 'yellow', (25 * index - phase) % cycle
    return 'red', (25 * index - phase) % cycle
