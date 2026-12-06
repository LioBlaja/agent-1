# agent-1

A small LLM agent harness in Python, built directly on the OpenAI **Responses API** with no agent framework,
to understand every moving part: streaming, reasoning, tool calling, sandboxing, and conversation state.

It is the starting point for a larger agent framework: the next steps are multi-step agent loops and
retrieval-backed memory.

## What it does

- **Interactive chat in the terminal** with streamed answers and streamed reasoning summaries
  (`reasoning.effort: high`, `summary: detailed`).
- **Tool calling with strict schemas.** Tools are declared as JSON Schema with `strict: true` and
  `additionalProperties: false`, so the model can only call them with exactly the parameters they define.
- **Sandboxed tool execution.** The built-in `open_project_file` tool reads UTF-8 text files inside the
  project only: it refuses absolute paths, `..` escapes, directories, missing files and binary files, and
  reports each case back to the model as a structured error instead of crashing.
- **Persistent sessions.** Every turn (user message, tool calls, tool results, answers) is saved to
  `data/session.json` and reloaded on start, so a conversation survives restarts. A corrupt or empty
  session file is reset safely.
- **Stateless on the API side.** Requests run with `store: false`: nothing is kept by the API, and the saved
  history is sent with every turn.

## How a turn works

```
You: question
  │
  ├─► Responses API (streamed) ──► text and reasoning summary printed live
  │
  ├─► function_call?  ──► look up tool ──► run it in the sandbox ──► function_call_output
  │                                                                   │
  │   ◄────────────── follow-up request with the tool result ◄────────┘
  │
  └─► turn appended to the session and saved to data/session.json
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_LLM_KEY=sk-..." > .env
python main.py
```

Run it from the repository root (the session path is relative). In the chat, `--clear` wipes the session history and `--exit` quits. The model is set by `MODEL` in `main.py`.

## Adding a tool

Tools live in `tools/function_tools.py`:

1. Declare the schema (name, description, `strict: true`, parameters) and add it to `TOOLS`.
2. Write the Python function and register it in `AVAILABLE_FUNCTIONS`.

Errors raised by a tool are caught and returned to the model as `{"error": ...}`, and unknown tool names are
answered the same way, so a bad call never stops the session.

## Project layout

```
main.py                  chat loop, streaming event handling, tool dispatch, session persistence
tools/function_tools.py  tool schemas and their sandboxed implementations
data/session.json        saved conversation history
input/                   sample files for the file tool
```

## Limitations and next steps

- One tool round per call: after a tool result the model answers once; a further tool call in that
  follow-up is not run yet. **Next:** a proper multi-step agent loop that runs until the model stops calling tools.
- A single read-only tool. **Next:** more tools behind the same strict-schema and sandbox rules.
- History grows without bound. **Next:** retrieval-backed memory instead of resending everything.
