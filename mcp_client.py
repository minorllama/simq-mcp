"""Call the dimer simulator over MCP using a local stdio subprocess."""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import TypeAdapter

from md import Run

RUN_RESULT = TypeAdapter(Run)


async def _run_sweep(timesteps: list[int], duration: int) -> list[Run]:
    server_path = Path(__file__).with_name("mcp_server.py").resolve()
    server = StdioServerParameters(command=sys.executable, args=[str(server_path)])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            runs = []
            for timestep in timesteps:
                reply = await session.call_tool(
                    "simulate_dimer", {"timestep_ticks": timestep, "duration_ticks": duration}
                )
                if reply.isError:
                    raise RuntimeError(f"simulate_dimer failed at {timestep} ticks: {reply.content}")
                runs.append(RUN_RESULT.validate_python(reply.structuredContent))
            return runs


def run_sweep_over_mcp(timesteps: list[int], duration: int) -> list[Run]:
    """Reuse one MCP session for the sweep from the synchronous graph node."""
    return asyncio.run(_run_sweep(timesteps, duration))
