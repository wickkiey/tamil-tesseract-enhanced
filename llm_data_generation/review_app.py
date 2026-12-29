"""Review LLM transcriptions in batches before adding them to training data."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_data_generation.review import pending_items, review_batch, review_page_counts, review_paths


def reload_batch() -> None:
    for item in st.session_state.pop("review_items", []):
        st.session_state.pop(f"text_{item.stem}", None)
        st.session_state.pop(f"delete_{item.stem}", None)


st.set_page_config(page_title="Review LLM transcriptions", layout="wide")
st.title("Review LLM transcriptions")
st.caption("Review up to 10 lines. Approved pairs become manual labels; deleted pairs go to quarantine.")

try:
    pending, labelled, rejected = review_paths()
    available = pending_items(pending)
    pages = review_page_counts(pending, available)
    approved_count = sum(page["approved"] for page in pages.values())
    rejected_count = sum(page["rejected"] for page in pages.values())
except (OSError, ValueError, UnicodeError) as exc:
    st.error(str(exc))
    st.stop()

st.write(f"Pending: {len(available)} | Approved: {approved_count} | Deleted: {rejected_count}")
with st.expander("Progress by source page"):
    for page, counts in pages.items():
        st.write(f"{page}: {counts['pending']} pending, {counts['approved']} approved, "
                 f"{counts['rejected']} deleted")
st.caption(f"Pending: {pending} | Approved: {labelled} | Quarantine: {rejected}")
if message := st.session_state.pop("review_message", None):
    st.success(message)

if "review_items" not in st.session_state:
    st.session_state["review_items"] = available[:10]
items = st.session_state["review_items"]

if not items:
    st.success("No unreviewed lines remain.")
    if available:
        st.button("Load new lines", on_click=reload_batch)
    st.stop()

st.info("Edit the transcriptions, select Delete for unwanted pairs, then approve the entire batch.")
with st.form("review_batch"):
    edits = {}
    deletions = set()
    for item in items:
        with st.container(border=True):
            st.caption(item.stem)
            st.image(item.image, alt=f"Line image {item.stem}")
            edits[item.stem] = st.text_area("Transcription", value=item.transcription,
                                            key=f"text_{item.stem}", height=100)
            if st.checkbox("Delete this pair", key=f"delete_{item.stem}"):
                deletions.add(item.stem)
    submitted = st.form_submit_button("Approve batch and load next")

if submitted:
    try:
        approved, deleted = review_batch(pending, labelled, rejected, items, edits, deletions)
    except (OSError, ValueError, UnicodeError) as exc:
        st.error(str(exc))
    else:
        st.session_state["review_message"] = f"Approved {approved} line(s); moved {deleted} to quarantine."
        del st.session_state["review_items"]
        st.rerun()

st.button("Reload batch (discard unsaved edits)", on_click=reload_batch)
