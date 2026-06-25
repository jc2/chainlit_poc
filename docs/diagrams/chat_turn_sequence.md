# Secuencia de un turno de chat

Diagrama de secuencia del flujo completo cuando el usuario envía un mensaje:
desde el browser hasta la persistencia en Postgres, pasando por el agente, el
proxy LiteLLM y las herramientas locales.

```mermaid
sequenceDiagram
    autonumber
    participant U as Browser
    participant App as app.py<br/>@cl.on_message
    participant Ren as ChainlitTurnRenderer
    participant Run as PydanticAIRunner
    participant Agent as Pydantic AI Agent
    participant Lit as LiteLLM proxy
    participant Tools as tools.py
    participant Pg as Postgres

    U->>App: cl.Message (user text)
    App->>App: build RunOptions(model, reasoning_effort, temperature)
    App->>App: load history (list[ConversationTurn])
    App->>Run: RUNNER.run(message, history, options)
    Run->>Run: reset_turn() (fresh x-litellm-* bucket)
    Run-->>Ren: yield RunStarted(model)
    Run->>Agent: agent.iter(user_message, message_history, model, model_settings)

    loop model_request_node (thinking + answer)
        Agent->>Lit: POST /chat/completions (stream=true)
        Lit-->>Agent: SSE: reasoning_content + content deltas
        Agent-->>Run: PartStartEvent(ThinkingPart)
        Run-->>Ren: yield ReasoningStarted
        Run-->>Ren: yield ReasoningDelta(delta)
        Agent-->>Run: PartStartEvent(TextPart)
        Run-->>Ren: yield TextDelta(delta)
        Ren-->>U: cl.Message.stream_token()
    end

    loop call_tools_node (tool round-trips)
        Agent-->>Run: FunctionToolCallEvent
        Run-->>Ren: yield ToolStarted(call_id, name, args)
        Ren-->>U: cl.Step(type="tool") send
        Run->>Tools: execute tool (calculator / current_time / fake_weather)
        Tools-->>Run: result string
        Agent-->>Run: FunctionToolResultEvent
        Run-->>Ren: yield ToolFinished(call_id, result)
        Ren-->>U: cl.Step.update()
    end

    Agent-->>Run: run.result + run.usage
    Run->>Run: estimate_cost(model, input_tokens, output_tokens)
    Run->>Run: _build_metrics(model, usage, elapsed, tool_calls)
    Run-->>Ren: yield RunFinished(answer, metrics)
    Ren-->>U: cl.Message.update() + UsageCard widget
    Ren-->>App: return metrics
    App->>App: append ConversationTurn(user) + ConversationTurn(assistant)
    App->>App: update session stats (tokens, cost, tool_calls)
    App->>Pg: persist via SQLAlchemyDataLayer
    App-->>U: sidebar SessionStats refresh
```

## Referencias a código por paso

1. **`cl.Message (user text)`** — `src/ui/app.py` línea 176 (`@cl.on_message`).
   Chainlit entrega el mensaje del usuario al handler.
2. **`build RunOptions(...)`** — `src/ui/app.py` líneas 178-183. Lee
   `settings` y `_selected_model()` del `user_session` y construye
   `RunOptions(model, reasoning_effort, temperature)`.
3. **`load history`** — `src/ui/app.py` línea 177. El historial es un
   `list[ConversationTurn]` plano guardado en `user_session`.
4. **`RUNNER.run(message, history, options)`** — `src/ui/app.py` línea 191.
   `renderer.consume(RUNNER.run(...))` conecta producer y consumer.
5. **`reset_turn()`** — `src/agent/pydantic_runner.py` línea 75; implementación
   en `src/agent/pricing.py` `reset_turn()` (líneas 55-58). Reinicia el
   `ContextVar` de headers `x-litellm-*` para este turno.
6. **`yield RunStarted(model)`** — `src/agent/pydantic_runner.py` línea 76.
   Primer evento del stream.
7. **`agent.iter(...)`** — `src/agent/pydantic_runner.py` líneas 84-86. Abre el
   grafo de streaming de Pydantic AI con `message_history`, `model` y
   `model_settings` por turno.
8. **`POST /chat/completions (stream=true)`** — `src/agent/pydantic_agent.py`
   líneas 40-45 (`OpenAIProvider` con `base_url` del proxy). El `http_client`
   inyecta el hook de captura de headers.
9. **`PartStartEvent(ThinkingPart)` → `ReasoningStarted` / `ReasoningDelta`** —
   `src/agent/pydantic_runner.py` líneas 98-104. Detecta el inicio de la fase
   de razonamiento y emite el evento del contrato.
10. **`PartStartEvent(TextPart)` → `TextDelta`** — `src/agent/pydantic_runner.py`
    líneas 105-107. Acumula en `answer_parts` y emite el delta de respuesta.
11. **`cl.Message.stream_token()`** — `src/ui/renderer.py` líneas 175-177
    (`TextDelta` → `_start_answer()` + `stream_token`).
12. **`FunctionToolCallEvent` → `ToolStarted`** — `src/agent/pydantic_runner.py`
    líneas 122-127. Incrementa `tool_calls` y emite `ToolStarted(call_id, name,
    args)`.
13. **`cl.Step(type="tool") send`** — `src/ui/renderer.py` líneas 184-189.
    Crea un `cl.Step` con `name="🔧 {tool}"` y `input = _fmt_args(args)`.
14. **`execute tool`** — `src/agent/tools.py`. `calculator` (líneas 30-45),
    `current_time` (líneas 50-60), `fake_weather` (líneas 68-78). Todas locales
    y deterministas.
15. **`FunctionToolResultEvent` → `ToolFinished`** — `src/agent/pydantic_runner.py`
    líneas 128-133. Extrae `tool_call_id` y `content` y emite el evento.
16. **`cl.Step.update()`** — `src/ui/renderer.py` líneas 190-195. Asigna
    `step.output` y `step.is_error` y actualiza el step.
17. **`run.result + run.usage`** — `src/agent/pydantic_runner.py` línea 148.
    Al cerrarse `agent.iter`, `run.usage` trae los tokens contados.
18. **`estimate_cost(...)`** — `src/agent/pricing.py` líneas 30-45. Calcula
    USD desde `MODEL_PRICING` (calibrado para `gemini-3.1-pro-preview`).
19. **`_build_metrics(...)`** — `src/agent/pydantic_runner.py` líneas 50-68.
    Construye `TurnMetrics` con `TokenUsage`, `CostBreakdown`, `latency_s`,
    `requests`, `tool_calls` y `provider_meta`.
20. **`yield RunFinished(answer, metrics)`** — `src/agent/pydantic_runner.py`
    línea 150. Evento terminal del stream.
21. **`cl.Message.update() + UsageCard widget`** — `src/ui/renderer.py` líneas
    197-201. Adjunta `usage_card_element(m)` y, si `debug`, un `cl.Step(type="run")`
    con el JSON de métricas.
22. **`return metrics`** — `src/ui/renderer.py` línea 144 (`consume` devuelve
    `self.metrics`).
23. **`append ConversationTurn(...)`** — `src/ui/app.py` líneas 194-199. Agrega
    el par user/assistant al historial (única "memoria").
24. **`update session stats`** — `src/ui/app.py` líneas 201-210. Acumula
    tokens, costo y tool_calls en `user_session["stats"]`.
25. **`persist via SQLAlchemyDataLayer`** — `src/ui/app.py` líneas 44-46
    (`@cl.data_layer`). Chainlit persiste mensajes y steps en Postgres.
26. **`sidebar SessionStats refresh`** — `src/ui/app.py` `_show_sidebar()`
    (líneas 130-140) → `session_stats_element(stats)` en
    `src/ui/renderer.py` líneas 88-90.
