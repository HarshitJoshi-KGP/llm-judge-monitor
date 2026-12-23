"""
Streamlit dashboard for LLM Judge Monitoring.
Run: streamlit run dashboard/app.py

By default the API runs inside this process on a temporary database with demo data, so one
command is enough and the app can be hosted on Streamlit Community Cloud.
Set API_URL (e.g. http://localhost:8000/api/v1) to use a separate API server.
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
API_URL = os.getenv("API_URL")

st.set_page_config(page_title="LLM Judge Monitor", layout="wide", page_icon="⚖️")
st.title("LLM Judge Monitor")
st.caption("Scores LLM answers, checks the scores against human labels, and detects when the judge drifts.")


@st.cache_resource(show_spinner="Loading demo data...")
def embedded_api():
    """The FastAPI app in this process, on a fresh database filled by scripts/seed_demo.py."""
    os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/demo.db"
    os.environ["DEBUG"] = "false"  # no SQL echo in the logs
    from fastapi.testclient import TestClient

    from app.main import app
    from scripts.seed_demo import main as seed

    asyncio.run(seed())
    client = TestClient(app, raise_server_exceptions=False)
    client.__enter__()
    return client


def send(method: str, path: str, timeout: float = 60, **kwargs) -> httpx.Response:
    if API_URL:
        return httpx.request(method, API_URL.rstrip("/") + path, timeout=timeout, **kwargs)
    return embedded_api().request(method, "/api/v1" + path, **kwargs)


if API_URL:
    st.sidebar.caption(f"Connected to {API_URL}")
else:
    st.sidebar.info(
        "**Demo mode.** The data is a small seeded set, shared by all visitors and reset on restart. "
        + ("Scores come from a real model." if os.getenv("OPENAI_API_KEY") else
           "The judges are keyword-based stand-ins, so scores on your own text mean little.")
    )

# ---------- Helpers ----------
def api_get(path: str, **params):
    try:
        r = send("GET", path, timeout=15, params={k: v for k, v in params.items() if v is not None})
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, json: dict):
    try:
        r = send("POST", path, json=json)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# ---------- Sidebar navigation ----------
page = st.sidebar.radio(
    "Navigate",
    ["Live Evaluate", "Calibration", "Drift Detection", "Stats & Batches", "Prompt Versions"],
)

# ---------- Live Evaluate ----------
if page == "Live Evaluate":
    st.header("Evaluate an LLM Output")
    col1, col2 = st.columns(2)
    with col1:
        input_text = st.text_area("Input / Question / Source", height=150, value="What is the capital of France?")
    with col2:
        output_text = st.text_area("Model Output", height=150, value="Paris is the capital of France.")

    task_type = st.selectbox("Task type", ["general", "summary", "qa", "reasoning"])
    use_hierarchy = st.checkbox("Use hierarchy of judges", value=True)
    human_score = st.slider("Optional human score (0-10) for calibration", 0.0, 10.0, 0.0, 0.5)
    human_score = human_score if human_score > 0 else None

    if st.button("Run Evaluation", type="primary"):
        with st.spinner("Judging..."):
            payload = {
                "input_text": input_text,
                "output_text": output_text,
                "task_type": task_type,
                "use_hierarchy": use_hierarchy,
                "human_score": human_score,
            }
            res = api_post("/evaluate", payload)
            if res:
                st.success("Evaluation complete")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Hierarchy Score", f"{res.get('hierarchy_score', '—'):.2f}" if res.get("hierarchy_score") else "—")
                c2.metric("Single Score", f"{res.get('single_score', '—'):.2f}" if res.get("single_score") else "—")
                c3.metric("Confidence", f"{res.get('confidence', 0):.2f}")
                c4.metric("Latency (ms)", f"{res.get('latency_ms', 0):.0f}")

                st.subheader("Individual Judge Scores")
                for j in res.get("judge_scores", []):
                    st.write(f"**{j['model_name']}**: {j['score']:.2f} — _{j.get('explanation', '')}_")

                with st.expander("Raw response"):
                    st.json(res)

# ---------- Calibration ----------
elif page == "Calibration":
    st.header("Calibration vs Human Labels")
    known = (api_get("/batches") or {}).get("batches", [])
    batch = st.selectbox("Batch", ["All"] + sorted(known))
    batch = None if batch == "All" else batch
    use_h = st.checkbox("Use hierarchy scores", value=True)
    if st.button("Compute Calibration"):
        data = api_get("/calibration", batch_id=batch or None, use_hierarchy=use_h)
        if data and data.get("n_samples", 0) > 0:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Samples", data["n_samples"])
            c2.metric("Spearman", f"{data.get('spearman') or 0:.3f}")
            c3.metric("Pearson", f"{data.get('pearson') or 0:.3f}")
            c4.metric("MAE", f"{data.get('mae') or 0:.3f}")
            st.json(data)
        else:
            st.warning("No human-labeled data yet. Run evaluations with human_score set, or use the seed script.")

# ---------- Drift ----------
elif page == "Drift Detection":
    st.header("Score Distribution Drift")
    batches = api_get("/batches")
    batch_list = batches.get("batches", []) if batches else []
    if len(batch_list) < 2:
        st.info("Need at least two batches. Use the seed script or evaluate with different batch_ids.")
    else:
        batch_list = sorted(batch_list)
        ref = st.selectbox("Reference batch", batch_list, index=batch_list.index("ref-2024-q4") if "ref-2024-q4" in batch_list else 0)
        others = [b for b in batch_list if b != ref]
        cur = st.selectbox("Current batch", others, index=len(others) - 1)
        if st.button("Detect Drift"):
            try:
                r = send(
                    "POST",
                    "/drift",
                    params={
                        "current_batch_id": cur,
                        "reference_batch_id": ref,
                        "use_hierarchy": True,
                    },
                    timeout=30,
                )
                r.raise_for_status()
                report = r.json()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("PSI", f"{report['psi']:.4f}", delta="drift" if report["significant_drift"] else "stable")
                c2.metric("KL Divergence", f"{report['kl_divergence']:.4f}")
                c3.metric("Mean Shift", f"{report['mean_score_shift']:.3f}")
                c4.metric("p-value", f"{report['p_value']:.3f}")
                if report["significant_drift"]:
                    st.error(report["recommendation"])
                else:
                    st.success(report["recommendation"])
                st.json(report)
            except Exception as e:
                st.error(str(e))

# ---------- Stats ----------
elif page == "Stats & Batches":
    st.header("Recent statistics")
    data = api_get("/stats", limit=500)
    if data and data.get("count", 0) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Evaluations", data["count"])
        c2.metric("Mean Hierarchy", f"{data.get('mean_hierarchy_score') or 0:.2f}")
        c3.metric("Mean Confidence", f"{data.get('mean_confidence') or 0:.2f}")
        c4.metric("Mean Latency (ms)", f"{data.get('mean_latency_ms') or 0:.0f}")
        st.write("Active batches:", data.get("batches", []))
    else:
        st.info("No evaluations yet.")

# ---------- Prompts ----------
elif page == "Prompt Versions":
    st.header("Prompt Template Versions")
    prompts = api_get("/prompts")
    if prompts:
        for p in prompts:
            with st.expander(f"{p['name']} @ v{p['version']} {'(active)' if p['is_active'] else ''}"):
                st.code(p["template"][:800] + ("..." if len(p["template"]) > 800 else ""))
                if p.get("rubric"):
                    st.write("**Rubric:**", p["rubric"])
    else:
        st.info("No prompt versions stored yet.")

st.sidebar.markdown("---")
st.sidebar.caption("LLM Judge Monitor v1.0")
