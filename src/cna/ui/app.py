"""Streamlit demo UI. It only talks to the API over HTTP, so it holds no models itself.

Run: make api (one terminal) and make ui (another) -> http://localhost:8501
"""

import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
TIMEOUT = 300  # local LLM extraction can take a minute or more

# A short synthetic note written for this demo (not from the dataset).
EXAMPLE_NOTE = """CHIEF COMPLAINT: Right knee pain.
HISTORY: A 64-year-old woman with osteoarthritis of the right knee and hypertension.
Pain has worsened over 2 years despite physical therapy and a steroid injection.
MEDICATIONS: Lisinopril 10 mg daily, ibuprofen 600 mg p.o. t.i.d. as needed.
ASSESSMENT: Severe tricompartmental osteoarthritis of the right knee.
PLAN: Right total knee arthroplasty was discussed and scheduled. Follow up in 2 weeks
after surgery for wound check."""


def call(method: str, path: str, **kwargs) -> dict | None:
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API_URL}: {exc}")
        return None
    if response.status_code != 200:
        st.error(f"API error {response.status_code}: {response.json().get('detail')}")
        return None
    return response.json()


st.set_page_config(page_title="Clinical Note Assistant", layout="wide")
st.title("Clinical Note Assistant")
st.caption(
    "Research demo on de-identified MTSamples notes. Not a medical device: "
    "outputs can be wrong and must not be used for patient care."
)

health = call("GET", "/health")
if health:
    with st.sidebar:
        st.subheader("Service")
        st.write("Classifiers:", ", ".join(health["classifiers"]) or "none")
        st.write("LLM:", health["llm"] or "not configured")
        st.write("Q&A index:", "loaded" if health["retriever"] else "missing")
        for name, problem in health["problems"].items():
            st.warning(f"{name}: {problem}")

tab_note, tab_ask = st.tabs(["Analyze a note", "Ask the notes"])

with tab_note:
    note = st.text_area("Clinical note", value=EXAMPLE_NOTE, height=220)
    st.subheader("Specialty")
    col_model, col_button = st.columns([3, 1])
    model = col_model.radio("Model", ["baseline", "distilbert"], horizontal=True)
    if col_button.button("Classify") and note.strip():
        result = call("POST", "/classify", json={"text": note, "model": model})
        if result:
            st.metric("Predicted specialty", result["label"])
            st.dataframe(pd.DataFrame(result["top_k"]), hide_index=True)
            if result["top_k"][0]["probability"] < 0.5:
                st.info("Low confidence: the top class has under 50% probability.")

    st.subheader("Extracted fields")
    if st.button("Extract") and note.strip():
        with st.spinner("Running the LLM (can take a minute locally)..."):
            result = call("POST", "/extract", json={"text": note})
        if result:
            rate = result["grounding_rate"]
            st.write(
                f"Model `{result['model']}`, prompt {result['prompt_version']}, "
                + (f"grounding rate {rate:.0%}" if rate is not None else "no items found")
            )
            for field, items in result["extraction"].items():
                if not items:
                    continue
                st.markdown(f"**{field.replace('_', ' ').title()}**")
                df = pd.DataFrame(items)
                check = df.pop("grounded").map({True: "ok", False: "NOT IN NOTE"})
                df.insert(0, "check", check)
                df["evidence"] = df.pop("evidence")  # long quote goes last
                st.dataframe(
                    df.style.apply(
                        lambda row: (
                            ["background-color: #fde2e1" if row["check"] != "ok" else ""] * len(row)
                        ),
                        axis=1,
                    ),
                    hide_index=True,
                    width="stretch",
                )
            st.caption("NOT IN NOTE = the quoted evidence was not found in the note text.")

with tab_ask:
    question = st.text_input(
        "Question about the note collection",
        value="Which notes describe a laparoscopic cholecystectomy?",
    )
    method = st.radio("Retrieval", ["hybrid", "dense", "bm25"], horizontal=True)
    if st.button("Ask") and question.strip():
        with st.spinner("Retrieving and answering..."):
            result = call("POST", "/ask", json={"question": question, "method": method})
        if result:
            (st.success if result["found"] else st.warning)(result["answer"])
            if result["invalid_citations"]:
                st.error(f"Removed invented citations: {result['invalid_citations']}")
            sources = pd.DataFrame(result["sources"])
            if not sources.empty:
                sources["cited"] = sources["note_id"].isin(result["cited"])
                st.dataframe(sources, hide_index=True)
