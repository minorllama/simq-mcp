"""One-dimensional Lennard–Jones dimer in reduced units."""
from dataclasses import dataclass
from math import isfinite

TICK = 0.001
MAX_TIMESTEP_TICKS = 40
MIN_DURATION_TICKS = 100
MAX_DURATION_TICKS = 20_000


@dataclass(frozen=True)
class Run:
    timestep_ticks: int
    steps: int
    initial_energy: float
    final_energy: float
    max_abs_energy_error: float
    mean_separation: float


def potential_and_force(r: float) -> tuple[float, float]:
    """Return U(r) and the force component on the right particle."""
    if not isfinite(r) or r <= 0:
        raise ValueError("The particle separation became invalid.")
    inv_r6 = (1 / r) ** 6
    potential = 4 * inv_r6 * (inv_r6 - 1)
    force = 24 * inv_r6 * (2 * inv_r6 - 1) / r
    return potential, force


def simulate(timestep_ticks: int, duration_ticks: int) -> Run:
    steps, remainder = divmod(duration_ticks, timestep_ticks)
    if remainder or steps < 1:
        raise ValueError("Duration must be a positive multiple of the timestep.")

    # The two unit masses stay at ±r/2. The relative acceleration is 2F.
    dt = timestep_ticks * TICK
    r, relative_velocity = 1.25, 0.0
    potential, force = potential_and_force(r)
    initial_energy = energy = relative_velocity**2 / 4 + potential
    max_error = 0.0
    separation_sum = 0.5 * r  # trapezoid rule at t = 0

    for step in range(1, steps + 1):
        relative_velocity += force * dt
        r += relative_velocity * dt
        potential, force = potential_and_force(r)
        relative_velocity += force * dt
        energy = relative_velocity**2 / 4 + potential
        max_error = max(max_error, abs(energy - initial_energy))
        separation_sum += r if step < steps else 0.5 * r

    return Run(timestep_ticks, steps, initial_energy, energy, max_error, separation_sum / steps)
