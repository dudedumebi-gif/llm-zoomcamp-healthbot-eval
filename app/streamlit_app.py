"""
streamlit_app.py

Main user-facing chat interface for HealthBot.

Run with: streamlit run app/streamlit_app.py
"""

import time

import streamlit as st
from rag import answer_question
from db import init_db, log_conversation, log_feedback

st.set_page_config(page_title="HealthBot", page_icon="🩺", layout="centered")

init_db()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"]  {
    font-family: 'IBM Plex Sans', sans-serif;
}
h1, h2, h3 {
    font-family: 'Lora', serif;
    letter-spacing: -0.01em;
}
.hb-header h1 {
    margin: 0;
    font-size: 2.2rem;
    color: #0F6B5C;
}
.hb-pulse {
    width: 100%;
    height: 28px;
    margin: 0.3rem 0 1.1rem 0;
    display: block;
}
.hb-disclaimer {
    background: #FFFFFF;
    border-left: 4px solid #D9A24B;
    padding: 0.75rem 1rem;
    border-radius: 4px;
    font-size: 0.92rem;
    color: #1B2B29;
    margin-bottom: 1.2rem;
}
[data-testid="stChatMessage"] {
    border-radius: 12px;
}
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(15,107,92,0.15);
}
.stCaption, small {
    font-family: 'IBM Plex Mono', monospace;
}
</style>
""", unsafe_allow_html=True)

PULSE_SVG = """
<svg class="hb-pulse" viewBox="0 0 600 40" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">
  <polyline points="0,20 140,20 160,4 180,36 200,20 600,20"
    fill="none" stroke="#0F6B5C" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

st.markdown('<div class="hb-header"><h1>🩺 HealthBot</h1></div>', unsafe_allow_html=True)
st.markdown(PULSE_SVG, unsafe_allow_html=True)
st.markdown(
    '<div class="hb-disclaimer">⚠️ <strong>Not medical advice.</strong> '
    'HealthBot shares general health information for educational purposes. '
    'Always consult a healthcare professional for concerns about your health.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    retriever = st.selectbox("Retrieval method", ["vector", "hybrid", "keyword"], index=0)
    prompt_style = st.selectbox("Answer style", ["concise", "default", "cited"], index=0)
    top_k = st.slider("Number of sources to retrieve", 2, 10, 5)
    use_query_rewriting = st.checkbox("Rewrite query before retrieval", value=False)
    use_reranking = st.checkbox("Re-rank retrieved sources (slower)", value=False)
    st.divider()
    st.caption(
        "Retrieval method and answer style are exposed here so you can see "
        "how they affect answers — this maps to the retrieval/LLM evaluation "
        "done in evaluation/. Query rewriting and re-ranking are best-practice "
        "additions that use extra local LLM calls, so responses will be slower "
        "when enabled."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_conv_id" not in st.session_state:
    st.session_state.last_conv_id = None

for msg in st.session_state.messages:
    avatar = "🙋" if msg["role"] == "user" else "🩺"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- [{s['title']}]({s['url']})")

query = st.chat_input("Ask a health question, e.g. 'How much sleep do adults need?'")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🙋"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("Thinking..."):
            start = time.time()
            result = answer_question(
                query,
                retriever=retriever,
                prompt_style=prompt_style,
                top_k=top_k,
                use_query_rewriting=use_query_rewriting,
                use_reranking=use_reranking,
            )
            elapsed = time.time() - start

            st.markdown(result["answer"])
            with st.expander("Sources"):
                for s in result["sources"]:
                    st.markdown(f"- [{s['title']}]({s['url']})")

            conv_id = log_conversation(
                question=query,
                answer=result["answer"],
                retriever=retriever,
                prompt_style=prompt_style,
                response_time_seconds=elapsed,
                num_sources=len(result["sources"]),
            )
            st.session_state.last_conv_id = conv_id

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })

# Feedback on the most recent answer
if st.session_state.last_conv_id:
    st.divider()
    st.caption("Was this answer helpful?")
    col1, col2, _ = st.columns([1, 1, 6])
    with col1:
        if st.button("👍"):
            log_feedback(st.session_state.last_conv_id, 1)
            st.success("Thanks for your feedback!")
    with col2:
        if st.button("👎"):
            log_feedback(st.session_state.last_conv_id, -1)
            st.info("Thanks — we'll use this to improve the app.")