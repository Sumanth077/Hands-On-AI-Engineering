"""Streamlit UI for the claim checker.  Run with:  streamlit run app.py"""

from __future__ import annotations

import os
from dataclasses import asdict

import streamlit as st
from dotenv import load_dotenv

from claim_checker import ClaimChecker, OpenAICompatibleModel, WebTools

load_dotenv()

BADGES = {
    "supported": ":green[SUPPORTED]",
    "contradicted": ":red[CONTRADICTED]",
    "not_enough_evidence": ":orange[NOT ENOUGH EVIDENCE]",
}
EXAMPLE = (
    "The Eiffel Tower was completed in 1889 for the World's Fair in Paris. "
    "It is about 330 metres tall and was the tallest structure in the world until 1950."
)

st.set_page_config(page_title="Web Claim Checker", page_icon="🔎", layout="wide")
st.title("🔎 Web Claim Checker")
st.caption(
    "Paste a paragraph. The agent checks each factual claim against live web sources, with no API keys."
)

with st.sidebar:
    st.header("Settings")
    base_url = st.text_input("LLM base URL", os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    model_name = st.text_input("Model", os.getenv("LLM_MODEL", "qwen3.5:9b"))
    max_claims = st.slider("Max claims", 1, 10, int(os.getenv("MAX_CLAIMS", "5")))
    search_provider = st.text_input("Pin search backend (optional)", os.getenv("WEB_SEARCH_PROVIDER", ""))
    extract_provider = st.text_input("Pin extract backend (optional)", os.getenv("WEB_EXTRACT_PROVIDER", ""))
    st.caption("Leave the backends empty to let WebRouter pick a keyless one and fall back on failure.")

text = st.text_area("Text to check", EXAMPLE, height=160)

if st.button("Check claims", type="primary", disabled=not text.strip()):
    web = WebTools(search_provider=search_provider or None, extract_provider=extract_provider or None)
    checker = ClaimChecker(
        OpenAICompatibleModel(base_url=base_url, model=model_name), web, max_claims=max_claims
    )
    verdicts = []  # kept if a later claim fails, so finished verdicts still show
    try:
        with st.status("Finding claims...", expanded=True) as status:
            claims = checker.extract_claims(text)
            if not claims:
                status.update(label="No checkable claims found.", state="error")
            for claim in claims:
                status.update(label=f"Checking: {claim[:80]}")
                verdict = checker.check_claim(claim)
                verdicts.append(verdict)
                st.write(f"{BADGES[verdict.verdict]} {claim}")
            if claims:
                status.update(label=f"Checked {len(claims)} claims", state="complete", expanded=False)
    except Exception as exc:  # show model connection errors in the page
        st.error(f"Could not finish: {exc}")

    for verdict in verdicts:
        with st.container(border=True):
            st.markdown(f"**{verdict.claim}**  \n{BADGES[verdict.verdict]}")
            st.write(verdict.explanation)
            if verdict.quote:
                st.markdown(f"> {verdict.quote}")
                st.caption(
                    "Quote found in the fetched source."
                    if verdict.quote_verified
                    else "Quote not found in the source."
                )
            if verdict.source_url:
                st.markdown(f"Source: {verdict.source_url}")

    if web.trace:
        st.subheader("Web calls")
        st.caption("Which WebRouter backend answered each search and page read.")
        st.dataframe([asdict(t) for t in web.trace], width="stretch")
