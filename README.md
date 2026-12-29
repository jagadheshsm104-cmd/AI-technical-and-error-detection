# DCL AI — Tech Support & Error-Log Triage Bot

A student project built from the previously uploaded Streamlit chatbot. It uses **local retrieval-augmented generation (RAG)**, official documentation through actual MCP tool calls, and Groq's `openai/gpt-oss-120b`.

## Architecture
1. The user pastes a **sanitized** error log or message.
2. Greeting messages receive a local greeting.
3. The local TF-IDF vector index retrieves an eligible ticket by lowest cosine distance. Explicit error signatures (and HTTP-context checks for status codes) reject unrelated questions.
4. If nothing qualifies, the app returns exactly:
   **No matching ticket found—escalate to L2.**
   No Groq or MCP requests are made in this case.
5. For a qualified ticket, the MCP client fetches its curated official documentation URL. Microsoft Learn links first use the official remote Microsoft Learn MCP endpoint; other links use the included local MCP documentation server over stdio. That server fetches approved official websites only. If the remote Microsoft endpoint is unavailable, it also uses the local MCP server.
6. Groq receives the selected ticket and a bounded documentation excerpt, plus a best-effort redacted excerpt of the user's query. It formats the response as Cause → Fix → Next Step.
7. If the services are unavailable, the bot shows the local ticket resolution, with a visible warning and an honest source label. The app never calls arbitrary web search to bypass a failed ticket match.

This is a demonstration, not production incident management. All 20 tickets are synthetic examples; no real customer logs were used. The TF-IDF method is lexical vector retrieval (not neural semantic embeddings or ChromaDB), chosen for simple Python 3.13 installation and reproducible distance-based testing. It can miss paraphrases or misclassify logs with multiple errors. Review its evidence and escalate uncertain cases.

## Files
| File | Purpose |
|---|---|
| `vec_chroma.py` | Existing Streamlit UI integrated with triage |
| `dataset/ticket_001.txt` through `ticket_020.txt` | 20 synthetic troubleshooting notes |
| `ingest.py` | Build a local TF-IDF vector index |
| `ticket_index.json` | Prebuilt index (rebuild whenever the dataset changes) |
| `retrieval.py` | Signature filtering, cosine distance, refusal, best-effort redaction |
| `mcp_client.py` | Microsoft Learn Streamable HTTP and local stdio MCP client |
| `docs_server.py` | MCP tool that retrieves curated official documentation |
| `triage.py` | Grounded Groq generation, fallbacks and related questions |
| `requirements.txt` | Python dependencies |
| `test_triage.py` | Offline retrieval and triage tests |
| `.streamlit/config.toml` | Matching light theme |
| `.env.example` | API key template (no actual key) |

## Setup (Windows PowerShell)
1. Extract `TechSupportBot.zip` in a new folder. This keeps the original chatbot intact.
2. Open the extracted `TechSupportBot` directory in VS Code. Start a PowerShell terminal inside that directory.
3. Use your existing Python 3.13 installation:

```powershell
py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

You do not need to activate the environment if using the explicit interpreter path above. Alternatively, use `.\venv\Scripts\Activate.ps1` if permitted.

4. Copy your existing project's `.env` file into the new folder, or create one from the example:

```powershell
Copy-Item .env.example .env
```

Replace the placeholder in `.env` with your existing Groq key. Never share the key. No Tavily or other search API key is required. If you leave the key blank, remove the placeholder value and the app can display local ticket fixes without Groq.

5. Build the index and run offline tests:

```powershell
.\venv\Scripts\python.exe ingest.py
.\venv\Scripts\python.exe -m unittest -v
```

6. Optional: check live documentation MCP (internet required):

```powershell
.\venv\Scripts\python.exe mcp_client.py TICKET-001
.\venv\Scripts\python.exe mcp_client.py TICKET-010
```

The first uses the bundled MCP server to retrieve Python documentation; the second tries Microsoft Learn first. It displays the provider, URL and a short excerpt. If a provider is blocked or unavailable, the chatbot will still show the local ticket and explain that the documentation was not fetched.

7. Run your chatbot:

```powershell
.\venv\Scripts\python.exe -m streamlit run vec_chroma.py
```

## Demonstration questions
| Query | Expected |
|---|---|
| Hi | Greeting without search |
| ModuleNotFoundError: No module named 'pandas' | TICKET-001 |
| ImportError: cannot import name ClientSession | TICKET-002 |
| HTTP 429 Too Many Requests | TICKET-015 |
| Activate.ps1 cannot be loaded because running scripts is disabled | TICKET-010 |
| Port 8501 already in use | TICKET-019 |
| Industrial PLC controller fault E782 | Exact escalation message |
| Explain OOPS concept | Exact escalation message (not a troubleshooting ticket) |

Click a related question to run another matching triage request. The full response has a copy icon; the greeting and refusal have no copy button. Source links identify whether documentation was actually fetched.

## Distance and threshold
Cosine distance = 1 minus cosine similarity; smaller is closer. This implementation uses a candidate threshold of 0.95 **plus an error-signature gate**. It is not a percentage accuracy score. The threshold is a starting value for this small synthetic dataset, not a universal confidence value. Change `MAX_DISTANCE` in retrieval.py only after testing representative positive and negative cases. For new errors, add a ticket with the same field format, then run ingest.py again. The local MCP allowlist is read from the same curated dataset; do not accept untrusted ticket URLs.

## UI preservation
The gradient, right-aligned half-width light-blue bubble, transparent assistant area, hidden avatars, separate scrollable conversation and white input bar are preserved from the available uploaded Python file. Larger chat fonts, left-aligned black sidebar history, copy icon, clickable related questions and history are included. If you have a legitimately licensed local OpenAI Sans file, copy it to `fonts/OpenAISans-Regular.woff2`; it is optional and not bundled. The app otherwise uses the configured Streamlit font. Any later edits made only on your PC are not available in this archive.

## Privacy and safety
Do not paste API keys, tokens, production secrets, private source code or real customer information. Redaction is best effort, not a guarantee. The sanitized query excerpt is sent to Groq when configured. The MCP fetch only receives the fixed documentation URL, not the query. The bot provides suggestions and never executes troubleshooting commands, changes settings, or accesses systems. Chat history lives in the Streamlit session, not a ticketing backend.

## Validation
- All Python files compiled under CPython 3.13.5.
- Seven offline unittest methods passed under CPython 3.13.5, including all 20 ticket examples, seven alternative errors, all 20 follow-up title matches, five escalation examples, mocked Groq/MCP success and failure, and a redaction test.
- A real MCP SDK 1.29.0 local stdio handshake, tool discovery, and rejection of an unauthorized documentation URL passed under Python 3.12 in the build environment.
- Full dependency installation and live Streamlit rendering under Windows/Python 3.13, Groq authentication and real documentation HTTP retrieval were not tested in the build environment. Run the commands above on your computer to verify these end-to-end.

Documentation for the integration:
- Microsoft Learn MCP: https://learn.microsoft.com/en-us/training/support/mcp-developer-reference
- Streamlit containers: https://docs.streamlit.io/develop/api-reference/layout/st.container
- MCP Python SDK: https://pypi.org/project/mcp/1.29.0/
- Groq model: https://console.groq.com/docs/model/openai/gpt-oss-120b
#   A I - t e c h n i c a l - a n d - e r r o r - d e t e c t i o n  
 