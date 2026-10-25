import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieve_chunks import retrieve_chunks

st.set_page_config(
    page_title="Spindle Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------
# Session state
# --------------------------------------------------
if "last_filename" not in st.session_state:
    st.session_state.last_filename = None

if "diagnostic_result" not in st.session_state:
    st.session_state.diagnostic_result = None

if "last_image" not in st.session_state:
    st.session_state.last_image = None

if "last_symptoms" not in st.session_state:
    st.session_state.last_symptoms = ""


# --------------------------------------------------
# Styling
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --background: #0b1016;
        --panel: #111923;
        --border: #263342;
        --text: #f1f5f9;
        --muted: #94a3b8;
        --accent: #56d6b0;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    #MainMenu,
    footer {
        display: none !important;
    }

    .block-container {
        max-width: 900px;
        padding: 2rem 2rem 4rem;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--text) !important;
        letter-spacing: -0.035em;
    }

    h1 {
        font-size: clamp(2rem, 4vw, 2.8rem) !important;
        font-weight: 800 !important;
    }

    .brand {
        font-family: 'Manrope', sans-serif;
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        color: var(--text);
    }

    .accent {
        color: var(--accent);
    }

    .brand-caption {
        color: var(--muted);
        font-size: .68rem;
        letter-spacing: .15em;
        margin-top: .2rem;
    }

    .eyebrow {
        color: var(--accent);
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .7rem;
    }

    .subtitle {
        color: var(--muted);
        font-size: .96rem;
        line-height: 1.7;
        max-width: 680px;
    }

    .panel {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 1.4rem;
        margin: 1rem 0;
    }

    .result-panel {
        background: #101b20;
        border: 1px solid #285447;
        border-radius: 15px;
        padding: 1.5rem;
        margin-top: 1.5rem;
    }

    [data-testid="stFileUploader"] {
        background: #0d151e;
        border: 1px dashed #405367;
        border-radius: 12px;
        padding: 1rem;
    }

    [data-testid="stFileUploader"] section {
        background: transparent;
    }

    [data-testid="stTextArea"] textarea {
        background: #0d151e;
        color: var(--text);
        border: 1px solid #334252;
        border-radius: 9px;
    }

    [data-testid="stImage"] img {
        border-radius: 10px;
    }

    div.stButton > button {
        min-height: 2.9rem;
        border-radius: 9px;
        font-weight: 700;
        border: 1px solid #334252;
    }

    div.stButton > button[kind="primary"] {
        background: var(--accent);
        border-color: var(--accent);
        color: #07130f;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #79e7c6;
        border-color: #79e7c6;
        color: #07130f;
    }

    hr {
        border-color: var(--border);
        margin: 1.2rem 0;
    }

    @media (max-width: 650px) {
        .block-container {
            padding: 1.2rem 1rem 3rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    """
    <div class="brand">
        SPINDLE<span class="accent">.</span>INTELLIGENCE
    </div>
    <div class="brand-caption">MACHINE DIAGNOSTICS</div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# Main interface
# --------------------------------------------------

st.markdown(
    '<div class="eyebrow">EQUIPMENT INSPECTION</div>',
    unsafe_allow_html=True,
)

st.title("Diagnose your equipment")

st.markdown(
    """
    <div class="subtitle">
        Upload an image of the faulty machine or component.
        Add any symptoms you have observed, then generate a
        diagnostic report.
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

with st.container():
    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.subheader("Upload machine image")

    uploaded_image = st.file_uploader(
        "Choose a photograph of the faulty equipment",
        type=["png", "jpg", "jpeg", "webp"],
        help="Use a clear photograph showing the affected component.",
        key="machine_image",
    )

    image_bytes = uploaded_image.getvalue() if uploaded_image else None

    if image_bytes:
        st.image(
            image_bytes,
            caption=uploaded_image.name,
            use_container_width=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)

st.subheader("Describe the problem")

symptoms = st.text_area(
    "Observed symptoms (optional)",
    placeholder=(
        "For example: unusual vibration, overheating, "
        "spindle noise, or yarn breakage..."
    ),
    height=120,
    label_visibility="visible",
)

st.markdown("</div>", unsafe_allow_html=True)

st.write("")

generate = st.button(
    "Generate Diagnosis  →",
    type="primary",
    use_container_width=True,
)



# --------------------------------------------------
# Diagnostic action
# --------------------------------------------------


# --------------------------------------------------
# Diagnostic action
# --------------------------------------------------

if generate:
    if uploaded_image is None:
        st.session_state.diagnostic_result = None
        st.error("Please upload an image of the faulty equipment.")

    elif not symptoms.strip():
        st.session_state.diagnostic_result = None
        st.warning(
            "Please describe at least one observed symptom "
            "so the system can search for relevant technical evidence."
        )

    else:
        try:
            with st.spinner("Reviewing technical evidence..."):
                evidence = retrieve_chunks(
                    query=symptoms.strip(),
                    top_k=5,
                    rerank=True,
                )

            # Build a preliminary report from retrieved evidence.
            # This is not an AI-generated or image-based diagnosis.
            if evidence:
                top_evidence = evidence[0]
                source = top_evidence.get("source_file", "Technical reference")
                page = top_evidence.get("pdf_page", "Not specified")
                passage = top_evidence.get(
                    "text", "No passage text available."
                )

                report = (
                    "### Preliminary assessment\n\n"
                    f"**Reported symptoms:** {symptoms.strip()}\n\n"
                    "The knowledge base returned technical material "
                    "relevant to the reported symptoms. The following "
                    "passage provides a starting point for inspection; "
                    "it does not confirm the machine fault.\n\n"
                    f"**Relevant technical evidence:**\n\n{passage}\n\n"
                    "**Reference:** "
                    f"{source}, page {page}\n\n"
                    "**Recommended next step:** Compare the observed "
                    "machine condition with the reference and inspect "
                    "the relevant component before confirming a cause."
                )
            else:
                report = (
                    "### Preliminary assessment\n\n"
                    f"**Reported symptoms:** {symptoms.strip()}\n\n"
                    "No sufficiently relevant technical passages were "
                    "retrieved. Try describing the affected component "
                    "and the symptoms more specifically.\n\n"
                    "**Next step:** Inspect the machine and consult "
                    "the relevant technical manual before confirming "
                    "a fault."
                )

            st.session_state.diagnostic_result = {
                "filename": uploaded_image.name,
                "image": uploaded_image.getvalue(),
                "symptoms": symptoms.strip(),
                "report": report,
                "evidence": evidence,
            }

        except Exception as exc:
            st.session_state.diagnostic_result = None
            st.error(f"Could not complete the inspection: {exc}")


# --------------------------------------------------
# Diagnostic results
# --------------------------------------------------

if st.session_state.diagnostic_result:
    result = st.session_state.diagnostic_result

    st.divider()

    st.markdown(
        '<div class="eyebrow">DIAGNOSTIC REPORT</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="result-panel">', unsafe_allow_html=True)
    st.subheader("Preliminary machine assessment")

    st.image(
        result["image"],
        caption=result["filename"],
        use_container_width=True,
    )

    st.markdown(result["report"])

    st.caption(
        "Prototype report based on reported symptoms and retrieved "
        "technical references. The image has not been automatically "
        "analysed, and the suspected fault requires verification."
    )

    st.markdown("</div>", unsafe_allow_html=True)



# --------------------------------------------------
# Diagnostic results
# --------------------------------------------------

if st.session_state.diagnostic_result:
    result = st.session_state.diagnostic_result

    st.divider()

    st.markdown(
        '<div class="eyebrow">INSPECTION SUBMISSION</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="result-panel">', unsafe_allow_html=True)

    st.subheader("Inspection details")

    st.info(
        "Your image and observations have been captured. "
        "Automated diagnosis is not enabled yet."
    )

    st.markdown("**Uploaded image**")
    st.write(result["filename"])

    st.markdown("**Observed symptoms**")
    if result["symptoms"]:
        st.write(result["symptoms"])
    else:
        st.write("No symptoms provided.")

    st.markdown("**Processing status**")
    st.warning("Image and symptoms captured — automated diagnosis is not enabled yet.")
    if st.session_state.last_image:
        st.image(
            st.session_state.last_image,
            caption=result["filename"],
            use_container_width=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)
