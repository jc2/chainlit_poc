# Arquitectura general — Reasoning Lab (Chainlit POC)

Diagrama de arquitectura que muestra la separación en tres capas desacopladas:
**Producer** (`src/agent`), **Contract** (`src/core`) y **Consumer** (`src/ui`).
Las dependencias apuntan en un único sentido: `agent → core ← ui`. El agente
nunca importa `chainlit`; la UI nunca importa `pydantic_ai`.

```mermaid
flowchart LR
    subgraph Browser["Browser"]
        CL["Chainlit UI<br/>+ voice.js"]
    end

    subgraph UI["CONSUMER · src/ui"]
        APP["app.py<br/>@cl.on_message"]
        REN["renderer.py<br/>ChainlitTurnRenderer"]
        DB["database.py<br/>SQLAlchemyDataLayer"]
    end

    subgraph CORE["CONTRACT · src/core"]
        EVT["events.py<br/>AgentEvent union"]
        MET["metrics.py<br/>TurnMetrics"]
        SES["session.py<br/>ConversationTurn · RunOptions"]
    end

    subgraph AGENT["PRODUCER · src/agent"]
        RUN["pydantic_runner.py<br/>PydanticAIRunner"]
        PA["pydantic_agent.py<br/>Agent + OpenAIProvider"]
        TOOLS["tools.py<br/>calculator · current_time · fake_weather"]
        PR["pricing.py<br/>estimate_cost + httpx hook"]
    end

    subgraph EXT["External"]
        LITELLM["LiteLLM proxy<br/>localhost:4000"]
        PG[("Postgres<br/>db_data/")]
    end

    CL -->|HTTP / WebSocket| APP
    APP -->|RUNNER.run| RUN
    APP --> REN
    APP --> DB
    DB --> PG

    RUN -->|agent.iter| PA
    PA --> TOOLS
    PA --> PR
    PA -->|OpenAI-compatible| LITELLM
    PR -->|x-litellm-* headers| LITELLM

    RUN -->|emits| EVT
    RUN -->|builds| MET
    RUN -->|reads| SES

    REN -->|consumes| EVT
    REN -->|renders| MET
    REN -->|uses| SES

    REN -->|cl.Message / cl.Step / UsageCard| CL
```

## Referencias a código por componente

### Browser
- **Chainlit UI + voice.js**: `public/voice.js` (Web Speech API → composer). El
  HTML/CSS base se sirve desde `public/` y `public/style.css`.

### CONSUMER · src/ui
- **app.py · @cl.on_message**: `src/ui/app.py` líneas 175-215. Cableado delgado:
  construye `RunOptions`, llama a `RUNNER.run(...)` y lo pasa a
  `renderer.consume(...)`.
- **renderer.py · ChainlitTurnRenderer**: `src/ui/renderer.py` líneas 138-200.
  Consume el `AsyncIterator[AgentEvent]` y lo traduce a `cl.Step`, `cl.Message`
  y `cl.CustomElement` (UsageCard).
- **database.py · SQLAlchemyDataLayer**: `src/ui/database.py` líneas 1-30. Motor
  async SQLAlchemy + `init_db()`. La capa de datos se registra en
  `src/ui/app.py` líneas 44-46 con `@cl.data_layer`.

### CONTRACT · src/core
- **events.py · AgentEvent union**: `src/core/events.py` líneas 1-95. Unión
  discriminada por `type` (`RunStarted`, `ReasoningDelta`, `TextDelta`,
  `ToolStarted/Finished`, `RunFinished`, `RunFailed`).
- **metrics.py · TurnMetrics**: `src/core/metrics.py` líneas 1-40. `TokenUsage`
  (con `total_tokens` como `computed_field`), `CostBreakdown`, `TurnMetrics`.
- **session.py · ConversationTurn · RunOptions**: `src/core/session.py` líneas
  1-35. Inputs agnósticos: historial plano + knobs por turno.

### PRODUCER · src/agent
- **pydantic_runner.py · PydanticAIRunner**: `src/agent/pydantic_runner.py`
  líneas 1-160. Único archivo que conoce `agent.iter()`, `ThinkingPartDelta`,
  `FunctionToolCallEvent`, etc. Traduce eventos de Pydantic AI al contrato.
- **pydantic_agent.py · Agent + OpenAIProvider**: `src/agent/pydantic_agent.py`
  líneas 1-160. Construye el `Agent`, el `OpenAIProvider` apuntando al proxy
  LiteLLM, `get_model()` (cache por id) y `build_model_settings()`.
- **tools.py**: `src/agent/tools.py` líneas 1-95. `calculator` (eval segura por
  AST), `current_time` (zoneinfo), `fake_weather` (hash determinista).
- **pricing.py**: `src/agent/pricing.py` líneas 1-95. `estimate_cost()` desde
  `MODEL_PRICING` + hook httpx `_capture_litellm_headers` en un `ContextVar`.

### External
- **LiteLLM proxy**: `http://localhost:4000` (OpenAI-compatible). Configurado en
  `src/agent/pydantic_agent.py` líneas 40-45 (`LITELLM_BASE_URL`, `POC_API_KEY`).
- **Postgres**: contenedor Docker (`docker-compose.yml`), datos en `db_data/`.
  Esquema inicial en `init.sql`.

## Decisiones arquitectónicas clave

1. **Contrato como único glue**: `src/core` es Pydantic puro sin dependencias
   de framework. Permite cambiar el agente (otro `AgentRunner`) o la UI (React
   sobre SSE) sin tocar el otro lado.
2. **Streaming end-to-end**: el producer emite deltas (`ReasoningDelta`,
   `TextDelta`) que el consumer reenvía tal cual a `cl.Step.stream_token` /
   `cl.Message.stream_token`.
3. **Costo calculado, no leído**: en streaming el header
   `x-litellm-response-cost` llega en `0.0`, así que `pricing.py` calcula el
   costo desde `usage` con una tabla de precios calibrada.
4. **Metadata de proveedor por turno**: un `ContextVar` en `pricing.py` acumula
   los headers `x-litellm-*` de cada request del turno para el panel de debug.
