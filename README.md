# Materials Intelligence MCP

This is the MCP door for the materials services that are already running. It is not a second desk. The case desk — Streamlit, standards retrieval, SEM, Grafana, and the n8n plant workflow — stays in the [materials intelligence repository](https://github.com/Shyam-Gupta-Chiliveri/Agentic-AI__Materials-Intelligence-MI-). The live desk is [https://shyam-sunder-chiliveri-materials-intelligence.hf.space](https://shyam-sunder-chiliveri-materials-intelligence.hf.space).

A client such as Cursor, Claude, or the MCP Inspector launches `server.py` and calls the tools over stdin/stdout. This process does not replace the Streamlit app.

The tools are the operations those deployments already support: service inventory, HTTP and Grafana synthetic health, hardness-only HV10 inference, standards retrieval (`POST /rag/ask` on the Hugging Face Space), SEM ONNX inference when you point at a local weights file, motor-session evaluation, the knowledge graph, a critic, and a read-only description of the n8n workflow.

Grafana results are Synthetic Monitoring HTTP checks. This server does not report virtual-machine CPU or Kubernetes pod counts, and it does not execute n8n. No API keys belong in the repository. Standards retrieval uses the key already configured on the Space. A Grafana token, if you have one, is read from `~/.config/materials-grafana-cloud.token` and is never written into tool output. `GROQ_API_KEY` is not required here.

## Orchestration

LangGraph on LangChain. The specialists are the same.

## Science

`predict_axle_fracture` uses the hardness-only model, the same coefficients as the case desk. These values are the constants in `server.py`:

```python
HV_MEAN = 639.2640973010601
HV_SCALE = 30.649748669752107
HV_COEF = -5.278270897833233
HV_INTERCEPT = 27.44733719995966
```

```text
ductile = intercept + coef * ((hv - mean) / scale), clipped to 0–100
brittle = 100 - ductile
```

HV10 520 is 47.99% ductile and 52.01% brittle. That model is not the notebook model. The notebook model needs bending force.

ISO 6507 is Vickers, ISO 6506 is Brinell, and ISO 6508 is Rockwell.

## What is in this repository

- `server.py` — the MCP server
- `requirements.txt` — the MCP package
- `agent/knowledge_graph.py` — graph used by `query_knowledge_graph`
- `data/motor/profile_summaries.csv` — sessions used by `assess_motor_session`
- `n8n/plant-workflow.json` — export used by `describe_n8n_workflow` (credentials are not in the file)

The SEM ONNX weights (about 129MB) are not in git. The case-desk Streamlit app stays in the [materials intelligence repository](https://github.com/Shyam-Gupta-Chiliveri/Agentic-AI__Materials-Intelligence-MI-).

## Run

From this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then connect a client to this repository's `server.py`. Two ways:

### Cursor

Use the absolute path to this checkout in `~/.cursor/mcp.json`. The same `mcpServers` block works in Claude Desktop (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS).

```json
{
  "mcpServers": {
    "materials-intelligence": {
      "command": "/ABSOLUTE/PATH/TO/Materials-Intelligence-MCP/.venv/bin/python",
      "args": [
        "/ABSOLUTE/PATH/TO/Materials-Intelligence-MCP/server.py"
      ]
    }
  }
}
```

To score SEM images, add an `env` object with `SEM_ONNX_PATH` set to the local ONNX file. Do not put a Grafana token or a Groq key in this file.

### MCP Inspector

From this repository, point the inspector at the same Python:

```bash
npx @modelcontextprotocol/inspector .venv/bin/python server.py
```

The inspector opens its own local session for that process. Leave the session address and its token on your machine. They are not part of this repository.

To smoke-test a tool without a client:

```bash
.venv/bin/python -c 'import importlib.util; spec = importlib.util.spec_from_file_location("materials_mcp", "server.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); print(mod.predict_axle_fracture(520))'
```

SEM pixel inference needs the ONNX file outside git and optional packages that are not in `requirements.txt`:

```bash
pip install onnxruntime numpy opencv-python-headless pillow
export SEM_ONNX_PATH=/absolute/path/to/sem_unet.onnx
```

## Tools

| Tool | What it calls |
|---|---|
| `list_deployed_services` | Public URLs of the Spaces, GitHub Pages apps, Grafana boards, n8n canvas, and the hardness-only model |
| `probe_service_health` | HTTP status of those URLs, and Grafana `probe_success` when the token file is present |
| `predict_axle_fracture` | Hardness-only HV10 inference. HV10 520 is 47.99% ductile and 52.01% brittle |
| `search_standards` | `POST /rag/ask` on the case desk, or a local FAISS index if that call fails and the index libraries are installed |
| `classify_sem` | Local ONNX U-Net when `SEM_ONNX_PATH` points at the weights. The weights are not in git |
| `assess_motor_session` | `data/motor/profile_summaries.csv` |
| `query_knowledge_graph` | `agent/knowledge_graph.py` |
| `critic` | ISO 6507 Vickers, ISO 6506 Brinell, ISO 6508 Rockwell, and axle-vs-SEM brittle disagreement |
| `describe_n8n_workflow` | Node count in `n8n/plant-workflow.json` and the public canvas at [https://n8n-production-9be6e9f7.up.railway.app/workflow/MrNM1LaRA2jejZy7](https://n8n-production-9be6e9f7.up.railway.app/workflow/MrNM1LaRA2jejZy7) |
