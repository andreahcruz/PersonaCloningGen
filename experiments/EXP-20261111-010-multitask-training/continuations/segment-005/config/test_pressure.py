"""CPU checks for the approved pressure rules. No model and no GPU."""
import time
from resources import Pressure

def sample(avail, pages, commit):
    return {'ram_available_bytes': avail, 'pages_input_per_sec': pages, 'commit_fraction': commit}

def test():
    now = 1000.0
    pressure = Pressure()
    warnings, reason = pressure.update(sample(3 * 1024 ** 3, 80000, 0.75), now)
    assert reason is None and 'hard_fault_spike' in warnings
    warnings, reason = pressure.update(sample(3 * 1024 ** 3, 0, 0.91), now + 1)
    assert reason is None and 'commit_above_90_percent' in warnings
    pressure = Pressure()
    warnings, reason = pressure.update(sample(int(0.05 * 1024 ** 3), 0, 0.5), now)
    assert reason is None
    warnings, reason = pressure.update(sample(int(0.05 * 1024 ** 3), 0, 0.5), now + 31)
    assert reason == 'critical_ram_pressure'
    pressure = Pressure()
    warnings, reason = pressure.update(sample(512 * 1024 ** 2, 6000, 0.5), now)
    assert reason is None
    warnings, reason = pressure.update(sample(512 * 1024 ** 2, 6000, 0.5), now + 61)
    assert reason == 'sustained_memory_thrashing'
    pressure = Pressure()
    warnings, reason = pressure.update(sample(8 * 1024 ** 3, 0, 0.99), now)
    assert reason is None
    warnings, reason = pressure.update(sample(8 * 1024 ** 3, 0, 0.99), now + 31)
    assert reason == 'critical_commit_exhaustion'
    print('PASS')

if __name__ == '__main__':
    test()
