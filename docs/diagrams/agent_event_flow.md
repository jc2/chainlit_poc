# Flujo de eventos del agente (PydanticAIRunner)

Diagrama de flujo del interior de `PydanticAIRunner.run()`: cómo el grafo de
streaming de Pydantic AI (`agent.iter()`) se traduce evento a evento en el
contrato `AgentEvent` de `src/core`.

```mermaid
flowchart TD
    Start([on_message]) --> Reset[reset_turn]
    Reset --> YieldRS[yield RunStarted]
    YieldRS --> Iter[agent.iter]
    Iter --> NodeLoop{next node}

    NodeLoop -->|is_model_request_node| MRN[ModelRequestNode.stream]
    NodeLoop -->|is_call_tools_node| CTN[CallToolsNode.stream]
    NodeLoop -->|run ends| Done

    MRN --> EvLoop{next stream event}
    EvLoop -->|PartStartEvent ThinkingPart| RS[yield ReasoningStarted]
    RS --> RD1[yield ReasoningDelta part.content]
    RD1 --> EvLoop
    EvLoop -->|PartStartEvent TextPart| TD1[yield TextDelta part.content]
    TD1 --> EvLoop
    EvLoop -->|ThinkingPartDelta| RD2[yield ReasoningDelta content_delta]
    RD2 --> EvLoop
    EvLoop -->|TextPartDelta| TD2[yield TextDelta content_delta]
    TD2 --> EvLoop
    EvLoop -->|stream end| RF{reasoning_open?}
    RF -->|yes| YieldRF[yield ReasoningFinished]
    RF -->|no| NodeLoop
    YieldRF --> NodeLoop

    CTN --> ToolEv{next tool event}
    ToolEv -->|FunctionToolCallEvent| TS[yield ToolStarted call_id name args]
    TS --> Inc[tool_calls += 1]
    Inc --> ToolEv
    ToolEv -->|FunctionToolResultEvent| TF[yield ToolFinished call_id result]
    TF --> ToolEv
    ToolEv -->|stream end| NodeLoop

    Done[run.result + run.usage] --> Cost[estimate_cost]
    Cost --> Metrics[_build_metrics]
    Metrics --> YieldFin[yield RunFinished answer metrics]
    YieldFin --> End([end stream])

    Iter -.->|exception| Fail[yield RunFailed error]
    Fail --> End
```

## Referencias a código por paso

- **`on_message` (entrada)**: `src/agent/pydantic_runner.py` línea 73
  (`async def run(...)`). Recibe `user_message`, `history`, `options`.
- **`reset_turn`**: `src/agent/pydantic_runner.py` línea 75 →
  `src/agent/pricing.py` `reset_turn()` (líneas 55-58). Vacía el `ContextVar`
  `_litellm_meta` para este turno.
- **`yield RunStarted`**: `src/agent/pydantic_runner.py` línea 76. Emite
  `RunStarted(model=options.model)`.
- **`agent.iter`**: `src/agent/pydantic_runner.py` líneas 84-86. Abre el
  context manager asíncrono sobre el grafo de Pydantic AI con
  `message_history=pa_history`, `model=model`, `model_settings=settings`.
- **`next node` (bucle principal)**: `src/agent/pydantic_runner.py` línea 88
  (`async for node in run`). Pydantic AI entrega nodos del grafo de ejecución.
- **`is_model_request_node`**: `src/agent/pydantic_runner.py` línea 90
  (`Agent.is_model_request_node(node)`). Nodo donde el modelo piensa/escribe.
- **`ModelRequestNode.stream`**: `src/agent/pydantic_runner.py` línea 92
  (`async with node.stream(run.ctx) as stream`). Sub-stream de partes.
- **`PartStartEvent ThinkingPart` → `ReasoningStarted`**:
  `src/agent/pydantic_runner.py` líneas 95-99. Abre la fase de razonamiento y
  marca `reasoning_open = True`.
- **`ReasoningDelta part.content`**: `src/agent/pydantic_runner.py` líneas
  100-101. Si el `ThinkingPart` trae contenido inicial, lo emite como delta.
- **`PartStartEvent TextPart` → `TextDelta`**:
  `src/agent/pydantic_runner.py` líneas 102-104. Acumula en `answer_parts` y
  emite el delta de respuesta visible.
- **`ThinkingPartDelta` → `ReasoningDelta content_delta`**:
  `src/agent/pydantic_runner.py` líneas 108-112. Si llega un delta de
  razonamiento sin `PartStartEvent` previo, emite `ReasoningStarted` tardío.
- **`TextPartDelta` → `TextDelta content_delta`**:
  `src/agent/pydantic_runner.py` líneas 113-115. Streaming del texto de
  respuesta.
- **`reasoning_open?` → `ReasoningFinished`**: `src/agent/pydantic_runner.py`
  líneas 116-117. Al cerrar el `ModelRequestNode`, si hubo razonamiento abierto,
  emite `ReasoningFinished`.
- **`is_call_tools_node`**: `src/agent/pydantic_runner.py` línea 120
  (`Agent.is_call_tools_node(node)`). Nodo donde se ejecutan herramientas.
- **`CallToolsNode.stream`**: `src/agent/pydantic_runner.py` línea 121.
- **`FunctionToolCallEvent` → `ToolStarted`**:
  `src/agent/pydantic_runner.py` líneas 123-127. Incrementa `tool_calls` y
  emite `ToolStarted(call_id, name, args)`.
- **`FunctionToolResultEvent` → `ToolFinished`**:
  `src/agent/pydantic_runner.py` líneas 128-133. Extrae `tool_call_id` (con
  fallbacks defensivos) y `content`, emite `ToolFinished`.
- **`run.result + run.usage`**: `src/agent/pydantic_runner.py` línea 148.
  Al terminar el bucle de nodos, `run.usage` contiene los tokens.
- **`estimate_cost`**: `src/agent/pydantic_runner.py` línea 149 →
  `src/agent/pricing.py` `estimate_cost()` (líneas 30-45). USD desde
  `MODEL_PRICING`.
- **`_build_metrics`**: `src/agent/pydantic_runner.py` líneas 50-68. Construye
  `TurnMetrics` con split `reasoning_tokens` / `text_tokens` desde
  `usage.details`, costo, latencia y `provider_meta` (`get_litellm_meta()`).
- **`yield RunFinished`**: `src/agent/pydantic_runner.py` línea 150. Evento
  terminal con `answer` (de `run.result.output` o unión de `answer_parts`) y
  `metrics`.
- **`exception` → `RunFailed`**: `src/agent/pydantic_runner.py` líneas 135-137.
  Cualquier excepción se captura y se emite como `RunFailed(error=str(exc))`
  para no romper el stream.

## Notas de diseño

- **Dos sub-streams anidados**: por cada nodo del grafo se abre un
  `node.stream(run.ctx)` que produce `PartStartEvent` / `PartDeltaEvent`
  (modelo) o `FunctionToolCallEvent` / `FunctionToolResultEvent` (tools).
- **`reasoning_open` es local al nodo**: se reinicia por cada
  `ModelRequestNode`, porque el modelo puede razonar varias veces en un mismo
  turno (p. ej. tras recibir resultados de tools).
- **`answer_parts` como respaldo**: si `run.result.output` no está disponible,
  el texto final se reconstruye concatenando los deltas acumulados.
- **Agnosticismo del contrato**: este flujo es el único que sabe de
  `ThinkingPartDelta`, `FunctionToolCallEvent`, etc. Todo lo que sale hacia la
  UI son eventos de `src/core/events.py`.
