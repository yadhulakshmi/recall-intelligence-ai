"""Local Streamlit application. Live provider access requires explicit launch opt-in."""
import sys
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from application import dashboard, pages
from application.generation import approved_provider

NAV = {
    "Overview": "dashboard", "Recall Assistant": "forum", "Architecture Lab": "tune",
    "Knowledge Graph": "hub", "Evaluation Dashboard": "analytics", "Dataset Explorer": "table_view",
}


def navigate(page):
    st.session_state.navigation = page


def main():
    st.set_page_config(page_title="Recall Intelligence AI", layout="wide", page_icon=":material/shield:")
    st.html(Path(__file__).with_name("style.css"))
    enabled = "--enable-approved-groq" in sys.argv[1:]
    with st.sidebar:
        st.html('<div class="brand"><span class="mark">R</span><div>Recall Intelligence'
                '<small>AI · AUTOMOTIVE SAFETY</small></div></div>')
        page = st.radio("Navigation", list(NAV), key="navigation", label_visibility="collapsed",
                        format_func=lambda name: f":material/{NAV[name]}:  {name}")
        size = st.radio("Indexed sample", [5000, 500], horizontal=True,
                        format_func=lambda n: "5,000" if n == 5000 else "500")
        st.divider()
        st.link_button("Official NHTSA recall lookup", "https://www.nhtsa.gov/recalls",
                       icon=":material/open_in_new:")
        st.caption("US research sample · Check VIN eligibility with NHTSA. Consult a qualified "
                   "professional for safety decisions.")
    if st.session_state.get("active_size") != size:
        for key in list(st.session_state):
            if key.startswith(("assistant_", "lab_", "data_", "graph_")) or key == "conversation":
                del st.session_state[key]
        st.session_state.active_size = size
    views = {"Overview": lambda: dashboard.overview(size, navigate, enabled),
             "Recall Assistant": lambda: pages.assistant(size, approved_provider if enabled else None),
             "Architecture Lab": lambda: pages.lab(size),
             "Knowledge Graph": lambda: pages.explorer(size),
             "Evaluation Dashboard": dashboard.evaluation,
             "Dataset Explorer": lambda: pages.dataset(size)}
    try:
        views[page]()
    except FileNotFoundError:
        st.error("A local Phase 4 artifact or cached model is missing. Check artifacts/phase4 and .cache.")
    except (ValidationError, ValueError) as error:
        st.warning(str(error))
    except (OSError, KeyError, RuntimeError):
        st.error("The local resource could not be read. Check the saved index and benchmark files.")


if __name__ == "__main__":
    main()
