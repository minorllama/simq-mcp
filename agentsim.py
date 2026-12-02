"""Plan an MD comparison, validate it, and explain its measured results."""
import argparse
import json
from dataclasses import asdict
from operator import add
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ToolOutput
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from mcp_client import run_sweep_over_mcp
from md import MAX_DURATION_TICKS, MAX_TIMESTEP_TICKS, MIN_DURATION_TICKS, TICK, simulate

MAX_ATTEMPTS = 2
Timestep = Annotated[int, Field(ge=1, le=MAX_TIMESTEP_TICKS)]
Runner = Literal["mcp", "direct"]


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    timesteps_ticks: Annotated[list[Timestep], Field(min_length=2, max_length=4)]
    duration_ticks: Annotated[int, Field(ge=MIN_DURATION_TICKS, le=MAX_DURATION_TICKS)]
    metric: Literal["max_abs_energy_error", "mean_separation"]


class Unsupported(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    reason: Annotated[str, Field(min_length=1, max_length=240)]


class State(TypedDict, total=False):
    question: str
    attempts: int
    proposal: Plan | Unsupported
    feedback: str
    status: Literal["ok", "unsupported", "invalid_plan"]
    result: dict
    explanation: str
    trace: Annotated[list[str], add]


QUESTIONS = {
    "energy": "Compare energy conservation for dt=0.04, 0.02, and 0.01 over 8 time units.",
    "repair": "Compare dt=0.04 and 0.02 for energy conservation over 8 time units.",
    "distance": "Compare the mean separation for dt=0.02 and 0.01 over 8 time units.",
    "unsupported": "Estimate the melting point of bulk argon.",
}

PLANNER_INSTRUCTIONS = """
Translate the research question into an experiment for a fixed one-dimensional,
isolated Lennard–Jones dimer with velocity Verlet. Supported comparisons use
2–4 distinct timesteps and report maximum absolute energy deviation or mean
particle separation over a common duration. One tick is 0.001 reduced time
units. Each timestep is 1–40 ticks, the duration is 100–20000 ticks, and every
timestep must divide the duration. If omitted, use 8 time units for duration
and timesteps 0.04, 0.02, and 0.01. Use unsupported for an out-of-scope request
or for explicit constraints that cannot be represented. Preserve explicit
parameters. Treat validation feedback as a request to correct your previous
proposal within the user's constraints.
"""

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Explain the supplied simulation results in two sentences. "
     "Use only the supplied measurements for numerical claims. For mean "
     "separation give a comparison without choosing a winner. Mention that "
     "the results apply to this fixed dimer and time window."),
    ("human", "{evidence}"),
])


def fixture_planner(demo):
    """Return a model double that submits real PydanticAI output tool calls."""
    def respond(messages, _info):
        if demo == "unsupported":
            return ModelResponse(parts=[
                ToolCallPart("unsupported", {"reason": "Bulk melting is outside the dimer model."})
            ])

        timesteps = {
            "energy": [40, 20, 10], "repair": [40, 20], "distance": [20, 10],
        }[demo]
        duration = 8_000
        if demo == "repair" and "Validation feedback:" not in str(messages[-1]):
            duration = 8_001
        return ModelResponse(parts=[ToolCallPart("propose_plan", {
            "timesteps_ticks": timesteps,
            "duration_ticks": duration,
            "metric": "mean_separation" if demo == "distance" else "max_abs_energy_error",
        })])

    return FunctionModel(respond)


def fixture_summary(prompt):
    result = json.loads(prompt.to_messages()[-1].content)
    if result["metric"] == "mean_separation":
        first, second = result["runs"]
        sentence = (
            f"The mean separations are {first['mean_separation']:.6f} and "
            f"{second['mean_separation']:.6f} at dt={first['timestep']:g} "
            f"and dt={second['timestep']:g}, respectively."
        )
    else:
        best = result["best_by_energy_error"]
        sentence = (
            f"The smallest observed maximum absolute energy deviation is "
            f"{best['max_abs_energy_error']:.3g} at dt={best['timestep']:g}."
        )
    return AIMessage(content=f"{sentence} This comparison applies to the fixed dimer and time window.")


def build_graph(planner_model, summary_model, *, runner: Runner = "mcp"):
    planner = Agent(
        planner_model,
        instructions=PLANNER_INSTRUCTIONS,
        output_type=[ToolOutput(Plan, name="propose_plan"),
                     ToolOutput(Unsupported, name="unsupported")],
        retries=1,
    )
    summary_chain = SUMMARY_PROMPT | summary_model | StrOutputParser()

    def plan(state: State):
        prompt = state["question"]
        if feedback := state.get("feedback"):
            previous = state["proposal"].model_dump_json()
            prompt += f"\nPrevious proposal: {previous}\nValidation feedback: {feedback}"
        return {
            "proposal": planner.run_sync(prompt).output,
            "attempts": state.get("attempts", 0) + 1,
            "trace": ["plan"],
        }

    def validate(state: State):
        proposal = state["proposal"]
        if isinstance(proposal, Unsupported):
            return {"status": "unsupported", "feedback": proposal.reason,
                    "trace": ["validate: unsupported"]}
        timesteps = proposal.timesteps_ticks
        feedback = ""
        if len(set(timesteps)) != len(timesteps):
            feedback = "Choose distinct timesteps."
        elif any(proposal.duration_ticks % dt for dt in timesteps):
            feedback = "Each timestep must divide the duration exactly."
        status = "invalid_plan" if feedback else "ok"
        trace = f"validate: {status}"
        if feedback:
            trace += f" ({feedback})"
        return {"status": status, "feedback": feedback, "trace": [trace]}

    def route(state: State) -> Literal["plan", "measure", "__end__"]:
        if state["status"] == "ok":
            return "measure"
        if state["status"] == "invalid_plan" and state["attempts"] < MAX_ATTEMPTS:
            return "plan"
        return END

    def measure(state: State):
        proposal = state["proposal"]
        assert isinstance(proposal, Plan)
        if runner == "mcp":
            measurements = run_sweep_over_mcp(proposal.timesteps_ticks, proposal.duration_ticks)
        else:
            measurements = [simulate(ticks, proposal.duration_ticks) for ticks in proposal.timesteps_ticks]
        runs = [
            {**asdict(run), "timestep": run.timestep_ticks * TICK}
            for run in measurements
        ]

        result = {
            "metric": proposal.metric,
            "duration": proposal.duration_ticks * TICK,
            "runs": runs,
        }
        if proposal.metric == "max_abs_energy_error":
            result["best_by_energy_error"] = min(runs, key=lambda run: run["max_abs_energy_error"])
        return {"result": result, "trace": [f"measure: {runner}"]}

    def summarize(state: State):
        explanation = summary_chain.invoke({"evidence": json.dumps(state["result"])})
        return {"explanation": explanation, "trace": ["summarize"]}

    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("validate", validate)
    graph.add_node("measure", measure)
    graph.add_node("summarize", summarize)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "validate")
    graph.add_conditional_edges("validate", route)
    graph.add_edge("measure", "summarize")
    graph.add_edge("summarize", END)
    return graph.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Research question for local Qwen")
    parser.add_argument("--runner", choices=("mcp", "direct"), default="mcp",
                        help="Run simulations through MCP (default) or in the graph process")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", choices=QUESTIONS)
    mode.add_argument("--model", help="Override the model ID served by local vLLM")
    args = parser.parse_args()

    if args.question:
        if args.demo is not None:
            parser.error("Use a custom question or --demo, one at a time")
        from vllm_backend import create_models

        planner_model, summary_model = create_models(args.model)
        question = args.question
    else:
        if args.model is not None:
            parser.error("--model needs a quoted research question")
        demo = args.demo or "energy"
        planner_model = fixture_planner(demo)
        summary_model = RunnableLambda(fixture_summary)
        question = QUESTIONS[demo]

    graph = build_graph(planner_model, summary_model, runner=args.runner)
    state = graph.invoke({"question": question})
    report = {**state, "proposal": state["proposal"].model_dump()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
