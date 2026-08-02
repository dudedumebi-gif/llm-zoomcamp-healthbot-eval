"""
dashboard.py

Monitoring dashboard for HealthBot: visualizes usage patterns and feedback
collected in data/healthbot.db.

Run with: streamlit run monitoring/dashboard.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
from db import get_all_conversations, get_all_feedback  # noqa: E402

st.set_page_config(page_title="HealthBot Monitoring", page_icon="📊", layout="wide")
st.title("📊 HealthBot Monitoring Dashboard")

conversations = get_all_conversations()
feedback = get_all_feedback()

if not conversations:
    st.info("No conversations logged yet. Use the app to generate some data, then refresh.")
    st.stop()

conv_df = pd.DataFrame(
    conversations,
    columns=["id", "timestamp", "question", "answer", "retriever",
             "prompt_style", "response_time_seconds", "num_sources"]
)
conv_df["datetime"] = pd.to_datetime(conv_df["timestamp"], unit="s")

fb_df = pd.DataFrame(feedback, columns=["id", "conversation_id", "timestamp", "rating"])

# --- Top-level metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total conversations", len(conv_df))
col2.metric("Avg response time", f"{conv_df['response_time_seconds'].mean():.2f}s")
if not fb_df.empty:
    thumbs_up = (fb_df["rating"] == 1).sum()
    thumbs_down = (fb_df["rating"] == -1).sum()
    col3.metric("👍 Thumbs up", thumbs_up)
    col4.metric("👎 Thumbs down", thumbs_down)
else:
    col3.metric("👍 Thumbs up", 0)
    col4.metric("👎 Thumbs down", 0)

st.divider()

# --- Chart 1: Conversations over time ---
st.subheader("1. Conversations over time")
by_day = conv_df.groupby(conv_df["datetime"].dt.date).size().reset_index(name="count")
fig1 = px.bar(by_day, x="datetime", y="count", labels={"datetime": "Date", "count": "Conversations"})
st.plotly_chart(fig1, use_container_width=True)

# --- Chart 2: Response time distribution ---
st.subheader("2. Response time distribution")
fig2 = px.histogram(conv_df, x="response_time_seconds", nbins=20,
                     labels={"response_time_seconds": "Response time (seconds)"})
st.plotly_chart(fig2, use_container_width=True)

# --- Chart 3: Retriever usage breakdown ---
st.subheader("3. Retrieval method usage")
retriever_counts = conv_df["retriever"].value_counts().reset_index()
retriever_counts.columns = ["retriever", "count"]
fig3 = px.pie(retriever_counts, names="retriever", values="count")
st.plotly_chart(fig3, use_container_width=True)

# --- Chart 4: Prompt style usage ---
st.subheader("4. Prompt style usage")
style_counts = conv_df["prompt_style"].value_counts().reset_index()
style_counts.columns = ["prompt_style", "count"]
fig4 = px.bar(style_counts, x="prompt_style", y="count")
st.plotly_chart(fig4, use_container_width=True)

# --- Chart 5: Feedback breakdown ---
st.subheader("5. User feedback breakdown")
if not fb_df.empty:
    fb_counts = fb_df["rating"].map({1: "👍 Positive", -1: "👎 Negative"}).value_counts().reset_index()
    fb_counts.columns = ["feedback", "count"]
    fig5 = px.pie(fb_counts, names="feedback", values="count",
                  color="feedback",
                  color_discrete_map={"👍 Positive": "green", "👎 Negative": "red"})
    st.plotly_chart(fig5, use_container_width=True)
else:
    st.caption("No feedback collected yet.")

# --- Chart 6: Number of sources retrieved per answer ---
st.subheader("6. Sources retrieved per answer")
fig6 = px.histogram(conv_df, x="num_sources", labels={"num_sources": "Number of sources"})
st.plotly_chart(fig6, use_container_width=True)

st.divider()
st.subheader("Recent conversations")
st.dataframe(
    conv_df[["datetime", "question", "retriever", "prompt_style", "response_time_seconds"]].head(20),
    use_container_width=True,
)
