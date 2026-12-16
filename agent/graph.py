"""LangGraph over the MCP specialist functions.

Question-style tools are nodes. list / probe / n8n stay LangChain tools
with no routing supervisor. The node bodies call the existing server functions.
"""

from __future__ import annotations

from typing import Callable, TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from agent.routing import extract_hv, extract_profile, route_specialists

# Desk specialist name -> graph node. Critic runs last so it can see predict and SEM.
_MAP = {
    "standards": "standards",
    "knowledge": "graph",
    "fracture": "predict",
    "vision": "sem",
    "twin": "motor",
    "critic": "critic",
}
_ORDER = ("standards", "graph", "predict", "sem", "motor", "critic")


class MCPState(TypedDict, total=False):
    question: str
    forced: str
    args: dict
    image_path: str | None
    profile_id: int | None
    planned: list
    completed: list
    results: dict
    answer: str


def build_materials_graph(
    impls: dict,
    standard_findings: Callable[[str], list],
):
    """Compile the specialist graph and the three direct LangChain tools."""

    @tool
    def predict(mean_hv10: float) -> dict:
        """Hardness-only axle model. Same coefficients as the case desk."""
        return impls["predict_axle_fracture"](mean_hv10)

    @tool
    def standards(query: str, top_k: int = 4) -> dict:
        """Standards retrieval used by the case desk."""
        return impls["search_standards"](query, top_k)

    @tool
    def sem(image_path: str) -> dict:
        """SEM U-Net classification when local ONNX weights are configured."""
        return impls["classify_sem"](image_path)

    @tool
    def motor(profile_id: int | None = None) -> dict:
        """Recorded plant motor session used by the motor twin."""
        return impls["assess_motor_session"](profile_id)

    @tool
    def graph_tool(query: str, max_edges: int = 10) -> dict:
        """Knowledge graph the case-desk agent queries."""
        return impls["query_knowledge_graph"](query, max_edges)

    @tool
    def critic(
        claim: str = "",
        axle_brittle_pct: float | None = None,
        sem_brittle_pct: float | None = None,
    ) -> dict:
        """Critic for a hardness-method claim or an axle-versus-SEM disagreement."""
        return impls["critic"](claim, axle_brittle_pct, sem_brittle_pct)

    @tool
    def list_deployed_services() -> dict:
        """Deployment inventory. No routing supervisor."""
        return impls["list_deployed_services"]()

    @tool
    def probe_service_health() -> dict:
        """HTTP and Grafana synthetic health. No routing supervisor."""
        return impls["probe_service_health"]()

    @tool
    def describe_n8n_workflow() -> dict:
        """Read-only n8n workflow description. No routing supervisor."""
        return impls["describe_n8n_workflow"]()

    direct = {
        "list_deployed_services": list_deployed_services,
        "probe_service_health": probe_service_health,
        "describe_n8n_workflow": describe_n8n_workflow,
    }
    nodes = {
        "predict": predict,
        "standards": standards,
        "sem": sem,
        "motor": motor,
        "graph": graph_tool,
        "critic": critic,
    }

    def _supervisor(state: MCPState) -> dict:
        forced = (state.get("forced") or "").strip()
        if forced:
            return {"planned": [forced], "completed": [], "results": {}, "answer": ""}
        question = state.get("question") or ""
        image_path = state.get("image_path")
        profile = state.get("profile_id")
        if profile is None:
            profile = extract_profile(question)
        planned = []
        for name in route_specialists(
            question, image_path=image_path, motor_profile_id=profile
        ):
            node = _MAP[name]
            if node not in planned:
                planned.append(node)
        if standard_findings(question) and "critic" not in planned:
            planned.append("critic")
        return {
            "planned": planned,
            "completed": [],
            "results": {},
            "answer": "",
            "profile_id": profile,
        }

    def _next(state: MCPState) -> str:
        planned = state.get("planned") or []
        done = set(state.get("completed") or [])
        for name in _ORDER:
            if name in planned and name not in done:
                return name
        return "compose"

    def _finish(state: MCPState, name: str, result: dict | None = None) -> dict:
        results = dict(state.get("results") or {})
        if result is not None:
            results[name] = result
        return {
            "results": results,
            "completed": list(state.get("completed") or []) + [name],
        }

    def _predict(state: MCPState) -> dict:
        if state.get("forced") == "predict":
            result = predict.invoke({"mean_hv10": float(state["args"]["mean_hv10"])})
            return _finish(state, "predict", result)
        hv = extract_hv(state.get("question") or "")
        if hv is None:
            return _finish(state, "predict")
        return _finish(state, "predict", predict.invoke({"mean_hv10": hv}))

    def _standards(state: MCPState) -> dict:
        if state.get("forced") == "standards":
            args = state.get("args") or {}
            payload = {"query": args.get("query") or ""}
            if args.get("top_k") is not None:
                payload["top_k"] = int(args["top_k"])
            return _finish(state, "standards", standards.invoke(payload))
        return _finish(
            state,
            "standards",
            standards.invoke({"query": state.get("question") or "", "top_k": 4}),
        )

    def _sem(state: MCPState) -> dict:
        if state.get("forced") == "sem":
            return _finish(state, "sem", sem.invoke({"image_path": state["args"]["image_path"]}))
        image_path = state.get("image_path")
        if not image_path:
            return _finish(state, "sem")
        return _finish(state, "sem", sem.invoke({"image_path": image_path}))

    def _motor(state: MCPState) -> dict:
        if state.get("forced") == "motor":
            profile = (state.get("args") or {}).get("profile_id")
            payload = {} if profile is None else {"profile_id": int(profile)}
            return _finish(state, "motor", motor.invoke(payload))
        profile = state.get("profile_id")
        payload = {} if profile is None else {"profile_id": int(profile)}
        return _finish(state, "motor", motor.invoke(payload))

    def _graph(state: MCPState) -> dict:
        if state.get("forced") == "graph":
            args = state.get("args") or {}
            payload = {"query": args.get("query") or ""}
            if args.get("max_edges") is not None:
                payload["max_edges"] = int(args["max_edges"])
            return _finish(state, "graph", graph_tool.invoke(payload))
        return _finish(
            state,
            "graph",
            graph_tool.invoke({"query": state.get("question") or "", "max_edges": 10}),
        )

    def _critic(state: MCPState) -> dict:
        if state.get("forced") == "critic":
            args = state.get("args") or {}
            payload = {"claim": args.get("claim") or ""}
            if args.get("axle_brittle_pct") is not None:
                payload["axle_brittle_pct"] = args["axle_brittle_pct"]
            if args.get("sem_brittle_pct") is not None:
                payload["sem_brittle_pct"] = args["sem_brittle_pct"]
            return _finish(state, "critic", critic.invoke(payload))

        question = state.get("question") or ""
        findings = standard_findings(question)
        results = state.get("results") or {}
        axle = results.get("predict") if isinstance(results.get("predict"), dict) else None
        sem_result = results.get("sem") if isinstance(results.get("sem"), dict) else None
        payload = {"claim": question}
        if axle and sem_result and axle.get("ok") and sem_result.get("ok"):
            payload["axle_brittle_pct"] = axle.get("brittle_pct")
            payload["sem_brittle_pct"] = sem_result.get("brittle_pct")
        if findings or "axle_brittle_pct" in payload:
            return _finish(state, "critic", critic.invoke(payload))
        return _finish(
            state,
            "critic",
            {
                "ok": True,
                "flagged": False,
                "standards": [],
                "conflict": None,
                "message": "Critic: no standards mix-up and no model disagreement to flag.",
            },
        )

    def _compose(state: MCPState) -> dict:
        results = state.get("results") or {}
        forced = (state.get("forced") or "").strip()
        if forced:
            return {"answer": results.get(forced)}
        parts = []
        axle = results.get("predict") if isinstance(results.get("predict"), dict) else None
        if axle and axle.get("ok"):
            parts.append(
                f"Fracture specialist: Mean HV10 {axle.get('mean_hv10')} is "
                f"ductile {axle.get('ductile_pct')}% and brittle {axle.get('brittle_pct')}% "
                f"({axle.get('label')}). {axle.get('standards', '')} {axle.get('note', '')}"
            )
        standards_result = results.get("standards") if isinstance(results.get("standards"), dict) else None
        if standards_result and standards_result.get("ok") and standards_result.get("answer"):
            parts.append("Standards specialist: " + str(standards_result.get("answer"))[:1200])
        elif standards_result and standards_result.get("passages"):
            bits = []
            for passage in standards_result["passages"][:3]:
                bits.append(f"{passage.get('source')}: {passage.get('text')}")
            parts.append("Standards specialist: " + " ".join(bits))
        graph_result = results.get("graph") if isinstance(results.get("graph"), dict) else None
        if graph_result and graph_result.get("ok"):
            entities = graph_result.get("entities") or []
            if entities:
                parts.append("Knowledge graph: " + ", ".join(str(item) for item in entities) + ".")
        critic_result = results.get("critic") if isinstance(results.get("critic"), dict) else None
        if critic_result and critic_result.get("message"):
            message = str(critic_result["message"])
            if message.lower().startswith("critic:"):
                parts.append(message)
            else:
                parts.append("Critic: " + message)
        motor_result = results.get("motor") if isinstance(results.get("motor"), dict) else None
        if motor_result and motor_result.get("ok") and motor_result.get("profile_id") is not None:
            parts.append(
                f"Motor twin: profile {motor_result.get('profile_id')}, "
                f"winding max {motor_result.get('winding_max_c')} °C."
            )
        return {"answer": "\n\n".join(parts)}

    builder = StateGraph(MCPState)
    builder.add_node("supervisor", _supervisor)
    builder.add_node("predict", _predict)
    builder.add_node("standards", _standards)
    builder.add_node("sem", _sem)
    builder.add_node("motor", _motor)
    builder.add_node("graph", _graph)
    builder.add_node("critic", _critic)
    builder.add_node("compose", _compose)
    routes = {name: name for name in (*_ORDER, "compose")}
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", _next, routes)
    for name in _ORDER:
        builder.add_conditional_edges(name, _next, routes)
    builder.add_edge("compose", END)
    return builder.compile(), direct, nodes
