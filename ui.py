"""
ui.py - a chat app for asking the documents questions. It talks to the API (api.py).

Run in TWO terminals:
    uv run uvicorn api:app --port 8000        # 1. the API
    uv run streamlit run ui.py                # 2. this app -> opens http://localhost:8501

The app never touches FAISS or OpenAI itself: it only sends HTTP requests to the
API, exactly like a real website or mobile app would.
"""

import json

import httpx
import streamlit as st

from settings import get_settings

API_URL = get_settings().api_url                     # http://localhost:8000 by default
EXAMPLES = [
    "How many sick days do I get?",
    "What does error NC-4031 mean?",
    "Can I use text messages for two-factor login?",
    "What should I do if I lose my YubiKey?",
]

st.set_page_config(page_title="Ask the Docs", page_icon="📄")


# ================================================================ 1. talking to the API

def parse_sse(lines):
    """
    Turn the raw lines of a Server-Sent Events stream into (event, data) pairs.
        event: token          <- remember the event name
        data: {"text": "Hi"}  <- the JSON payload
        (blank line)          <- end of this event: hand it over
    """
    event, data = "message", []
    for line in lines:
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data.append(line[len("data:"):].strip())
        elif line == "" and data:
            yield event, json.loads("\n".join(data))
            event, data = "message", []
    if data:                                          # a last event without a trailing blank line
        yield event, json.loads("\n".join(data))


def stream_answer(question):
    """Ask the API and yield (event, data) pairs as the answer streams in."""
    with httpx.Client(base_url=API_URL, timeout=httpx.Timeout(60.0, connect=5.0)) as client:
        with client.stream("POST", "/ask/stream", json={"question": question}) as response:
            if response.status_code != 200:
                response.read()
                detail = response.json().get("detail", response.text)
                if isinstance(detail, list):          # a 422 lists each validation problem
                    detail = detail[0].get("msg", str(detail))
                yield "error", {"detail": f"{detail} (HTTP {response.status_code})"}
                return
            yield from parse_sse(response.iter_lines())


@st.cache_data(ttl=30)                                # re-check at most every 30 seconds
def api_health():
    try:
        response = httpx.get(f"{API_URL}/health", timeout=3)
        return response.status_code, response.json()
    except httpx.HTTPError:
        return None, {"detail": f"Can't reach the API at {API_URL}. Is it running?"}


# ================================================================ 2. showing an answer's details

def show_details(result, show_all_sources):
    """Citations, plus (optionally) every passage the model was given, plus cost and timing."""
    if result.get("is_refusal"):
        st.caption("The documents don't contain this answer.")

    for c in result.get("citations", []):
        badge = " · :orange[ARCHIVED]" if c["status"] == "archived" else ""
        with st.expander(f"[{c['number']}] {c['source']}, page {c['page']}{badge}"):
            st.caption(f"{c['title']}" + (f" › {c['section']}" if c["section"] else ""))
            st.markdown(c["text"])

    if show_all_sources and result.get("sources"):
        with st.expander(f"All {len(result['sources'])} passages given to the model"):
            for s in result["sources"]:
                cited = "✓ cited" if any(c["number"] == s["number"] for c in result["citations"]) else "not cited"
                st.markdown(f"**[{s['number']}] {s['source']}, p.{s['page']}** · {s['status']} · {cited}")
                st.caption((s["section"] or s["title"]))

    if result.get("invalid_citations"):
        st.warning(f"The answer cited sources that don't exist: {result['invalid_citations']}")

    usage, timing = result.get("usage", {}), result.get("timing", {})
    if usage:
        st.caption(f"{usage['input_tokens']} in / {usage['output_tokens']} out tokens · "
                   f"${usage['cost_usd']:.5f} · search {timing.get('retrieval_ms', 0):.0f} ms · "
                   f"answer {timing.get('generation_ms', 0):.0f} ms")


# ================================================================ 3. sidebar

if "messages" not in st.session_state:
    st.session_state.messages = []                    # the chat history: [{"role", "content", "result"}]
    st.session_state.total_cost = 0.0

with st.sidebar:
    st.header("Ask the Docs")
    status, health = api_health()
    if status == 200:
        st.success(f"API connected · {health['chunks']} chunks indexed")
        st.caption(f"LLM: {health['llm_model']}  \nEmbeddings: {health['embedding_model']}  \n"
                   f"Index: {health['index_type']}")
    else:
        st.error(health.get("detail", "API not ready"))

    show_all_sources = st.toggle("Show all passages given to the model", value=False)
    st.caption(f"Cost this session: ${st.session_state.total_cost:.4f}")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.total_cost = 0.0
        st.rerun()
    st.caption("Each question is answered on its own: the assistant doesn't remember "
               "earlier questions, so include the details in every question.")


# ================================================================ 4. the chat

st.title("📄 Ask the Docs")
st.caption("Answers come only from NimbusCloud's internal documents, with sources.")

# Re-draw the conversation so far (Streamlit re-runs this whole file on every interaction)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("result"):
            show_details(message["result"], show_all_sources)

# Example questions, only while the chat is empty
clicked = None
if not st.session_state.messages:
    st.write("Try one of these:")
    columns = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if columns[i % 2].button(example, use_container_width=True):
            clicked = example

question = st.chat_input("Ask about leave, expenses, security, IT or the API...") or clicked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()                      # a slot we keep overwriting as text arrives
        text, result, error = "", None, None
        try:
            for event, data in stream_answer(question):
                if event == "token":
                    text += data["text"]
                    placeholder.markdown(text + "▌")  # the ▌ looks like a typing cursor
                elif event == "done":
                    result = data
                elif event == "error":
                    error = data["detail"]
        except httpx.HTTPError:
            error = f"Can't reach the API at {API_URL}. Is it running?"

        if error:
            placeholder.error(error)
            text = f"⚠️ {error}"
        else:
            text = result["answer"] if result else text
            placeholder.markdown(text)
            if result:
                show_details(result, show_all_sources)
                st.session_state.total_cost += result["usage"]["cost_usd"]

    st.session_state.messages.append({"role": "assistant", "content": text, "result": result})
    st.rerun()                                        # redraw so the sidebar cost and history update