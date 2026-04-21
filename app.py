# app.py
# streamlit frontend — run with: streamlit run app.py
#
# the suggested questions feature was added late and the auto-submit behaviour caused
# problems — if a user clicked a question and wanted to change the store name,
# the query would fire before they could edit. changed to load-then-submit so the
# question loads into the box and waits for the user to click Ask
# simple fix but took a while to notice because in testing I was always using
# the questions exactly as written

# Few Thoughts - Next Version
# - Login-based authentication will drive agent scope — a Category Manager logging in
#   with Men Formal access will only interact with that category's data across all stores,
#   a Store Manager will be scoped to their store, a Regional Manager to their region's stores
# - CEO view will support drill-down navigation — chain level to region to store to
#   category to brand — so a performance exception can be investigated end to end
#   within the same session without switching context
# - Agent persona, data access, and retrieval filters will all be derived from the
#   login profile rather than manual selection, making this production-ready for
#   enterprise deployment with proper data governance boundaries

# - Once logged, category manager will have store selections
# - Store Manager will have category selection

import os, time
from pathlib import Path
import streamlit as st

# api key — load from .env, dont hardcode
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    st.error("OpenAI API key not found. Add OPENAI_API_KEY to your .env file.")
    st.stop()

st.set_page_config(
    page_title="Retail Intelligence Agent",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from rag_backend import (
    build_pipeline, build_retriever, build_rag_chain,
    build_filtered_retriever, route_question_to_source,
    check_guardrails, smart_query, quick_ragas_check, CHROMA_PERSIST_DIR,
)

# dark theme styles — tweaked a few times, settled on this
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Source+Sans+3:wght@300;400;500;600&display=swap');
html, body, [class*="css"] {
    font-family: 'Source Sans 3', sans-serif;
    background-color: #0a1520;
    color: #e8f4f8;
}
.main { background-color: #0a1520; }
.block-container { background-color: #0a1520; padding-top: 1rem; }
.ri-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #1b2a3d 60%, #1a3a2a 100%);
    padding: 1.8rem 2.2rem; border-radius: 14px; margin-bottom: 1.2rem;
    border-left: 5px solid #f5a623;
}
.ri-header h1 { font-family:'Playfair Display',serif; font-size:1.8rem; color:#fff; margin:0; }
.ri-header p  { color:#8ab4c9; font-size:0.82rem; margin:0.3rem 0 0 0; }
.chat-entry {
    background: #0d1b2a; border: 1px solid #1e3a52;
    border-radius: 10px; padding: 1.2rem 1.5rem; margin-bottom: 1rem;
}
.chat-q { color: #f5a623; font-weight: 600; margin-bottom: 0.5rem; font-size: 0.9rem; }
.chat-a { color: #e8f4f8; line-height: 1.7; font-size: 0.88rem; }
.chat-meta { color: #3a6080; font-size: 0.72rem; margin-top: 0.5rem; }
section[data-testid="stSidebar"] { background: #080f18; border-right: 1px solid #1e3a52; }
section[data-testid="stSidebar"] * { color: #cde0ef !important; }
.stButton>button {
    background: #f5a623 !important; color: #080f18 !important;
    font-weight: 600 !important; border: none !important; border-radius: 8px !important;
    width: 100%;
}
.stButton>button:hover { background: #d4920a !important; }
div[data-testid="stHorizontalBlock"] div[data-testid="stVerticalBlock"] .stButton>button {
    height: auto !important; min-height: 4rem;
    white-space: normal !important; word-wrap: break-word !important;
    line-height: 1.4 !important; padding: 0.6rem 0.8rem !important;
    font-size: 0.82rem !important;
}
.stTextArea textarea {
    background: #0d1b2a !important; border: 1px solid #1e3a52 !important;
    color: #cde0ef !important; border-radius: 8px !important;
    caret-color: #f5a623 !important; caret-width: 3px;
}
.stTabs [data-baseweb="tab-list"] { background: #0d1b2a; }
.stTabs [data-baseweb="tab"] { color: #7a9bb5 !important; }
.stTabs [aria-selected="true"] { color: #f5a623 !important; border-bottom: 2px solid #f5a623; }
hr { border-color: #1e3a52 !important; }
</style>
""", unsafe_allow_html=True)

# session state defaults
for k, v in {
    "pipeline_ready": False, "vectorstore": None,
    "retriever": None, "rag_chain": None,
    "chat_history": [], "latencies": [],
    "total_queries": 0, "ragas_scores": [],
    "persona": "category_manager",
    "use_multiquery": False, "run_ragas": False,  # ragas off by default, adds ~10s per query
    "typed_query": "",
    "input_counter": 0,
    "submit_now": False,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# persona specific default questions — gives each role a relevant starting point
# these went through several rounds of changes — the routing for some of these
# was wrong initially and had to add explicit examples to analyse_query() to fix
# the CEO queries were the hardest — "chain total by category" was extracting
# "category" as a literal category name which returned no data
# Also wanted to make questions ready to use rather than typing everytime
# also changed store manager pandas queries twice when they kept going to RAG
QUESTIONS = {
    "category_manager": [
        # pandas queries — need full dataset aggregation
        "Give me Ladies Western performance store-wise with growth and achievement",
        "What is chain total revenue vs target for all categories this week?",
        "Which stores are below 90% achievement this week across all categories?",
        # rag queries — qualitative reasoning, basket affinity, offer intelligence
        "Which offers worked best in Ladies Ethnic this week and why — should I repeat them?",
        "How is Bangalore_Koramangala performing in Ladies Western and what actions should I take?",
        "Which SKUs in Men Formal have strong basket affinity — what are customers buying together?",
    ],
    "store_manager": [
        # pandas queries — complete store picture, all categories guaranteed
        "Show me all category performance for Mumbai_Thane this week — achievement, bills, WoW",
        "What is the conversion rate trend for Bangalore_Koramangala over last 3 weeks?",
        "Which categories in Delhi_VasantKunj grew and which declined this week?",
        # rag queries — qualitative, why questions, offer and basket intelligence
        "Why is conversion dropping in Mumbai_Thane and what should I do to fix it next week?",
        "Which offer ran in Mumbai_Thane this week, how did it perform, and should I repeat it?",
        "What are customers buying together in Pune_Kothrud — which SKUs should I bundle on the gondola?",
    ],
    "ceo": [
        # pandas queries — chain level aggregation
        "Rank all stores by achievement this week — show top 3 and bottom 3",
        "What is chain total revenue, target and achievement this week by category?",
        "Show me growth trends for all stores, categories and loyalty over last 3 weeks",
        # rag queries — synthesised intelligence, exceptions, strategic view
        "What are the top exceptions this week that need my intervention and what action should I take?",
        "Which offer strategy is working this week and where are we wasting margin?",
        "What is the loyalty health of the chain — where is basket premium strong and where is it weak?",
    ],
}

PERSONA_LABELS = {
    "category_manager": ("📦 Category Manager", "#4caf7d"),
    "store_manager":    ("🏪 Store Manager",    "#5ba8d9"),
    "ceo":              ("👔 CEO Review",        "#e07c5c"),
}

# sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    st.markdown("**Select Persona**")
    persona_choice = st.radio(
        "persona",
        options=["category_manager", "store_manager", "ceo"],
        format_func=lambda x: PERSONA_LABELS[x][0],
        index=["category_manager", "store_manager", "ceo"].index(st.session_state.persona),
        label_visibility="collapsed",
    )
    if persona_choice != st.session_state.persona:
        st.session_state.persona = persona_choice
        st.session_state.chat_history = []
        st.session_state.typed_query = ""
        st.session_state.input_counter += 1
        st.session_state.submit_now = False
        if st.session_state.pipeline_ready:
            vs = st.session_state.vectorstore
            st.session_state.retriever = build_retriever(vs, OPENAI_API_KEY, False)
            st.session_state.rag_chain = build_rag_chain(
                st.session_state.retriever, OPENAI_API_KEY, persona_choice
            )

    st.markdown("---")
    new_multiquery = st.checkbox(
        "Multi-Query Retrieval",
        value=st.session_state.use_multiquery,
        help="Rewrites query 3 ways for better recall. Adds ~15s per query."
    )
    if new_multiquery != st.session_state.use_multiquery:
        st.session_state.use_multiquery = new_multiquery
        st.session_state.typed_query = ""
        st.session_state.input_counter += 1
        st.session_state.submit_now = False

    new_ragas = st.checkbox(
        "RAGAS Evaluation",
        value=st.session_state.run_ragas,
        help="Scores faithfulness and relevancy after each answer."
    )
    # TODO: RAGAS adds ~10s per query, should run async
    # leaving it synchronous for now — fine for demo, not for prod
    if new_ragas != st.session_state.run_ragas:
        st.session_state.run_ragas = new_ragas
        st.session_state.typed_query = ""
        st.session_state.input_counter += 1
        st.session_state.submit_now = False

    st.markdown("---")
    if st.button("🚀 Build Pipeline"):
        st.session_state.typed_query = ""
        st.session_state.input_counter += 1
        st.session_state.submit_now = False
        with st.spinner("Loading Data and building vector store..."):
            try:
                vs = build_pipeline(OPENAI_API_KEY, "./data",
                                    st.session_state.use_multiquery)
                # Simple base retriever — actual routing happens per query
                retriever = build_retriever(vs, OPENAI_API_KEY, False)
                chain = build_rag_chain(retriever, OPENAI_API_KEY,
                                       st.session_state.persona)
                st.session_state.vectorstore    = vs
                st.session_state.retriever      = retriever
                st.session_state.rag_chain      = chain
                st.session_state.pipeline_ready = True
                st.success("✅ Pipeline ready!")
            except Exception as e:
                st.error(f"Error: {e}")

    if st.button("🔄 Rebuild (force reindex)"):
        st.session_state.typed_query = ""
        st.session_state.input_counter += 1
        st.session_state.submit_now = False
        import shutil
        if Path(CHROMA_PERSIST_DIR).exists():
            shutil.rmtree(CHROMA_PERSIST_DIR)
        with st.spinner("Rebuilding from scratch..."):
            try:
                vs = build_pipeline(OPENAI_API_KEY, "./data", force_rebuild=True)
                retriever = build_retriever(vs, OPENAI_API_KEY, False)
                chain = build_rag_chain(retriever, OPENAI_API_KEY,
                                       st.session_state.persona)
                st.session_state.vectorstore    = vs
                st.session_state.retriever      = retriever
                st.session_state.rag_chain      = chain
                st.session_state.pipeline_ready = True
                st.success("✅ Rebuilt!")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    status_color = "#4caf7d" if st.session_state.pipeline_ready else "#e05c5c"
    status_text  = "Active" if st.session_state.pipeline_ready else "Not Built"
    st.markdown(f"<span style='color:{status_color}'>● Pipeline {status_text}</span>",
                unsafe_allow_html=True)
    avg_lat = round(sum(st.session_state.latencies) /
                    len(st.session_state.latencies), 2) if st.session_state.latencies else 0
    st.markdown(f"Queries: **{st.session_state.total_queries}** | Avg latency: **{avg_lat}s**")

# header
label, color = PERSONA_LABELS[st.session_state.persona]
st.markdown(f"""
<div class="ri-header">
    <h1>🛍️ Retail Intelligence Agent</h1>
    <p>Weekly Sales · Offer Impact · Loyalty · SKU Performance — Weekly Business Review Ready
    &nbsp;|&nbsp; <span style='color:{color};font-weight:600;'>{label}</span></p>
</div>
""", unsafe_allow_html=True)

tab_chat, tab_data, tab_about = st.tabs(["💬 Chat", "📂 Data Preview", "ℹ️ About"])

# chat
with tab_chat:

    # persona specific default questions — gives each role a relevant starting point
    qs = QUESTIONS.get(st.session_state.persona, [])
    st.markdown("<p style='color:#5a80a0;font-size:0.78rem;text-transform:uppercase;"
                "letter-spacing:0.8px;margin-bottom:0.5rem;'>Suggested Questions</p>",
                unsafe_allow_html=True)
    cols = st.columns(3)
    for i, q in enumerate(qs[:6]):
        with cols[i % 3]:
            if st.button(q, key=f"sq_{i}"):
                st.session_state.typed_query = q
                st.session_state.input_counter += 1
                st.session_state.submit_now = False  # load into box, don't auto-submit
                st.rerun()

    st.markdown("---")

    query = st.text_area(
        "Your question:",
        value=st.session_state.typed_query,
        height=80,
        placeholder="Ask about sales performance, offers, loyalty, SKU stock, or what to do next week…",
        key=f"query_input_{st.session_state.input_counter}",
    )

    col1, col2 = st.columns([4, 1])
    with col1:
        send = st.button("Ask →", type="primary")
    with col2:
        if st.button("🗑️ Clear"):
            st.session_state.typed_query = ""
            st.session_state.input_counter += 1
            st.session_state.submit_now = False
            st.session_state.chat_history = []
            st.session_state.total_queries = 0
            st.session_state.latencies = []
            st.session_state.ragas_scores = []
            st.rerun()

    # auto submit when suggested question was clicked
    if st.session_state.submit_now:
        send = True
        query = st.session_state.typed_query
        st.session_state.submit_now = False

    # Run query
    if send and query.strip():
        if not st.session_state.pipeline_ready:
            st.warning("Build the pipeline first using the sidebar button.")
        else:
            with st.spinner("Retrieving data and generating answer…"):
                try:
                    # guardrail first
                    guard = check_guardrails(
                        query.strip(),
                        st.session_state.persona,
                        OPENAI_API_KEY
                    )
                    if not guard["pass"]:
                        st.warning(guard["message"])
                        st.stop()

                    # route to pandas or RAG depending on question type
                    result = smart_query(
                        query.strip(),
                        st.session_state.retriever,
                        st.session_state.rag_chain,
                        OPENAI_API_KEY,
                        st.session_state.persona,
                        st.session_state.vectorstore,
                    )

                    # Optional RAGAS
                    ragas_result = None
                    if st.session_state.run_ragas:
                        contexts = [s["snippet"] for s in result["sources"]]
                        if contexts:
                            ragas_result = quick_ragas_check(
                                query.strip(), result["answer"],
                                contexts, OPENAI_API_KEY,
                            )

                    st.session_state.chat_history.append({
                        **result, "ragas": ragas_result
                    })
                    st.session_state.total_queries += 1
                    st.session_state.latencies.append(result["latency_sec"])

                except Exception as e:
                    import traceback
                    st.error(f"Query failed: {e}")
                    st.code(traceback.format_exc())
                    # keeping full traceback visible — useful during dev
                    # would suppress this in prod and log to file instead

    # Display chat history
    if st.session_state.chat_history:
        st.markdown("---")
        for entry in reversed(st.session_state.chat_history):
            engine = entry.get("engine_used", "rag").upper()
            params = entry.get("query_params", {})
            sources_str = ", ".join(
                s["source_type"].replace("_", " ").title()
                for s in entry.get("sources", [])
            )
            sources_str = f"[{engine}] {sources_str}"
            if params.get("category"):
                sources_str += f" | Category: {params['category']}"
            if params.get("store") and params.get("store") != "all":
                sources_str += f" | Store: {params['store']}"
            ragas_str = ""
            if entry.get("ragas") and entry["ragas"].get("faithfulness") is not None:
                r = entry["ragas"]
                ragas_str = (f" &nbsp;|&nbsp; Faithfulness: {r['faithfulness']:.2f}"
                             f" &nbsp;|&nbsp; Relevancy: {r['answer_relevancy']:.2f}")

            st.markdown(f"""
<div class="chat-entry">
    <div class="chat-q">🧑‍💼 {entry['question']}</div>
    <div class="chat-a">{entry['answer'].replace(chr(10), '<br>')}</div>
    <div class="chat-meta">
        Sources: {sources_str if sources_str else 'none'}
        &nbsp;|&nbsp; ⚡ {entry['latency_sec']}s
        &nbsp;|&nbsp; {entry['num_chunks']} chunks{ragas_str}
    </div>
</div>
""", unsafe_allow_html=True)

# data preview
with tab_data:
    import pandas as pd
    file_map = {
        "Weekly Sales":    "./data/01_Weekly_Sales_Report.xlsx",
        "Offer Impact":    "./data/02_Offer_Impact_Report.xlsx",
        "Loyalty":         "./data/03_Loyalty_Report.xlsx",
        "SKU Performance": "./data/04_SKU_Performance_Report.xlsx",
    }
    chosen = st.selectbox("Select file to preview:", list(file_map.keys()))
    fpath  = file_map[chosen]
    if Path(fpath).exists():
        df = pd.read_excel(fpath)
        st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
        st.dataframe(df.head(30), height=400)
    else:
        st.warning(f"File not found: {fpath}. Run generate_data.py first.")

# about
with tab_about:
    st.markdown("""
<style>
.about-content { color: #e8f4f8 !important; line-height: 1.8; font-size: 0.9rem; }
.about-content h3 { color: #f5a623; font-family: 'Playfair Display', serif; }
.about-content h4 { color: #5ba8d9; margin-top: 1.2rem; }
.about-content strong { color: #f5a623; }
.about-content em { color: #8ab4c9; }
</style>
<div class="about-content">
<h3>Retail Intelligence Agent</h3>

**The Business Problem**
Weekly business reviews in large format retail consume hours of manually cross-referencing
Excel reports across stores and categories. This agent collapses that into a single
natural language interface with instant, cited, action-oriented answers.

**Three Personas — Same Data, Different Intelligence**
- **Category Manager:** Store-wise category performance, brand breakdown, loyalty penetration, SKU reorder alerts
- **Store Manager:** Bills, conversion, UPT, WoW/YoY, category mix, specific next-week actions
- **CEO:** Chain-level exceptions only — pre-synthesised decision brief, what needs a decision this week

**Every answer ends with mandatory Action Recommendations** — because a review that
tells you what happened is a report. A review that tells you what to do is intelligence.

**The Three-Tier Escalation Model**
With 12 stores × 8 categories generating recommendations simultaneously, the system uses
a hierarchy: routine alerts go direct to the responsible person → coordination conflicts
surface in a store-category sync → only material exceptions reach the CEO as a
pre-synthesised decision brief. Weekly business review meeting: 8 hours → 90 minutes.

**In Production**
Authentication would restrict each user to their role and data scope — a Men category
manager sees only Men category data, a store manager sees only their store.
The RAG retriever would use metadata filtering to enforce this at query time.

**Technical Stack**
**Technical Stack:** LangChain · ChromaDB · GPT-4o · text-embedding-3-small · Multi-Query Retrieval · MMR · RAGAS · Streamlit

**Pre-processing in RAG:** Unlike ML where you normalise and scale features for model training, RAG pre-processing focuses on text quality — cleaning nulls, formatting numbers readably (INR 18.4L not 0.184), consistent date formats. The LLM reasons over language not mathematical relationships, so statistical transformations are irrelevant.

**Authentication in Production:** Each user role would be restricted by metadata filtering at retrieval time — a Men category manager's queries only search chunks tagged category=Men. Store managers see only their store. CEO sees all. The persona selector here simulates this for portfolio demonstration.
</div>
""", unsafe_allow_html=True)
