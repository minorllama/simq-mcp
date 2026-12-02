"""Expose the Lennard–Jones dimer simulator as a local MCP tool."""
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from md import MAX_DURATION_TICKS, MAX_TIMESTEP_TICKS, MIN_DURATION_TICKS, Run, simulate

mcp = FastMCP("Lennard–Jones dimer", log_level="WARNING")


@mcp.tool()
def simulate_dimer(
    timestep_ticks: Annotated[int, Field(strict=True, ge=1, le=MAX_TIMESTEP_TICKS)],
    duration_ticks: Annotated[
        int, Field(strict=True, ge=MIN_DURATION_TICKS, le=MAX_DURATION_TICKS)
    ],
) -> Run:
    """Run velocity Verlet at one timestep. A tick is 0.001 reduced time units.

    The timestep must divide the duration exactly. Returns energies, peak
    absolute energy deviation, and mean separation for a fixed dimer.
    """
    return simulate(timestep_ticks, duration_ticks)


if __name__ == "__main__":
    mcp.run(transport="stdio")
