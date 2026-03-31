# rag_backend.py
# core pipeline: ingestion, chunking, retrieval, generation
# note: uses langchain_classic for MultiQueryRetriever (moved out of community)

import os
import time
from pathlib import Path
from typing import List, Dict, Optional

import pandas as pd

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from analytics_engine import analyse_query, run_analytics

# --- config ---

CHROMA_PERSIST_DIR = "./chroma_db_v2"
COLLECTION_NAME    = "retail_monday_review"
CHUNK_SIZE         = 600
CHUNK_OVERLAP      = 100
RETRIEVER_K        = 8  # 12 works better in practice, keeping 8 for speed
MODEL_NAME         = "gpt-4o"
EMBED_MODEL        = "text-embedding-3-small"

DATA_FILES = {
    "weekly_sales":    "01_Weekly_Sales_Report.xlsx",
    "offer_impact":    "02_Offer_Impact_Report.xlsx",
    "loyalty":         "03_Loyalty_Report.xlsx",
    "sku_performance": "04_SKU_Performance_Report.xlsx",
}



# --- guardrails — input validation before retrieval ---

def check_guardrails(question, persona, api_key):
    # relevance + tone + persona scope check before we touch the LLM
    # returns {"pass": True} or {"pass": False, "message": "..."}
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)
    
    guardrail_prompt = """You are a guardrail for a retail business intelligence system.
Evaluate this input against three criteria and return ONLY a JSON response.

Input: "{question}"
Current persona: {persona}

Criteria:
1. RELEVANCE: Is this a retail business question? (sales, inventory, offers, loyalty, stores, categories, brands, SKUs, performance)
2. TONE: Is the input professional and appropriate? (not abusive, not gibberish, not personal)
3. SCOPE: Is it reasonable for a {persona} to ask this? 

Return ONLY this JSON format:
{{"pass": true}} if all criteria pass
{{"pass": false, "reason": "off_topic"}} if not retail related
{{"pass": false, "reason": "inappropriate_tone"}} if abusive or unprofessional
{{"pass": false, "reason": "out_of_scope"}} if wrong persona for this question

Examples that should PASS:
- "Give me Ladies Western performance store-wise" → pass
- "Which SKUs need reorder?" → pass  
- "How can I improve conversion in my store?" → pass

Examples that should FAIL:
- "How are you doing today?" → off_topic
- "Are you stupid?" → inappropriate_tone
- "Write me a poem" → off_topic
- "What is the capital of France?" → off_topic"""

    try:
        response = llm.invoke(guardrail_prompt.format(
            question=question, persona=persona
        ))
        import json, re
        content_str = response.content.strip()
        match = re.search(r'[{].*?[}]', content_str, re.DOTALL)
        if match:
            result = json.loads(match.group())
            if result.get("pass") == True:
                return {"pass": True}
            else:
                reason = result.get("reason", "off_topic")
                messages = {
                    "off_topic": "I am a retail business intelligence assistant. I can help with sales performance, inventory, offers, loyalty data, and store operations. Please ask a retail business question.",
                    "inappropriate_tone": "I am here to help with retail business analysis. Please keep questions professional and business-focused.",
                    "out_of_scope": f"That question is outside the scope for the {persona.replace('_', ' ')} role. Please ask questions relevant to your area of responsibility."
                }
                return {"pass": False, "message": messages.get(reason, messages["off_topic"])}
    except Exception:
        pass
    # If guardrail itself fails, allow the question through
    return {"pass": True}


# --- 1. excel ingestion ---

def excel_rows_to_documents(df, source_type, file_name, text_template):
    docs = []
    for _, row in df.iterrows():
        try:
            text = text_template(row)
            if text:
                docs.append(Document(
                    page_content=text,
                    metadata={"source_type": source_type, "file_name": file_name}
                ))
        except Exception:
            continue
    return docs


def load_and_convert_excel(data_dir="./data"):
    all_docs = []
    data_path = Path(data_dir)

    p = data_path / DATA_FILES["weekly_sales"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        def sales_text(row):
            try:
                actual = float(row['Actual_INR_L'])
                target = float(row['Target_INR_L'])
                ach = round(actual/target*100, 1) if target > 0 else 0
                ach_status = "ABOVE TARGET" if ach >= 100 else "BELOW TARGET"
            except:
                actual = row['Actual_INR_L']; target = row['Target_INR_L']
                ach = "N/A"; ach_status = ""
            try:
                lw = float(row['LW_INR_L'])
                wow = round((float(actual)/lw - 1)*100, 1) if lw > 0 else 0
                wow_str = f"+{wow}%" if wow >= 0 else f"{wow}%"
            except:
                wow_str = "N/A"
            try:
                lyly = float(row['LYLY_INR_L'])
                yoy = round((float(actual)/lyly - 1)*100, 1) if lyly > 0 else 0
                yoy_str = f"+{yoy}%" if yoy >= 0 else f"{yoy}%"
                lyly_str = f"INR {lyly}L"
            except:
                yoy_str = "N/A"; lyly_str = "N/A"
            return (
                f"STORE PERFORMANCE DATA — {row['Category']} category, {row['Store']} store, {row['Week']}. "
                f"This is store-wise weekly sales and year-on-year performance data. "
                f"Revenue this week: INR {actual}L. Target: INR {target}L. Achievement: {ach}% ({ach_status}). "
                f"Week-on-Week (WoW) growth: {wow_str}. "
                f"Same week last year revenue: {lyly_str}. Year-on-Year (YoY) growth: {yoy_str}. "
                f"Bills cut: {row['Bills_Count']}. Units sold: {row['Units_Sold']}. "
                f"Average selling price (ASP): INR {row['ASP_INR']}. "
                f"Footfall: {row['Footfall']}. Conversion rate: {row['Conversion_%']}%. UPT: {row['UPT']}."
            )
        docs = excel_rows_to_documents(df, "weekly_sales", DATA_FILES["weekly_sales"], sales_text)
        all_docs.extend(docs)
        print(f"  Weekly Sales: {len(docs)} documents")

    p = data_path / DATA_FILES["offer_impact"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        def offer_text(row):
            return (
                f"Offer Performance: '{row['Offer_Name']}' ({row['Offer_Type']}) "
                f"for {row['Category']} in {row['Store']}, {row['Week']}. "
                f"Bills with offer: {row['Bills_With_Offer']} vs baseline {row['Bills_Without_Offer_Baseline']}. "
                f"Revenue with offer: INR {row['Revenue_With_Offer_L']}L vs baseline INR {row['Revenue_Baseline_L']}L. "
                f"Loyalty bills: {row['Loyalty_Bills_In_Offer']}, New customer bills: {row['New_Customer_Bills']}. "
                f"Margin before: {row['Margin_Without_Offer_%']}%, after: {row['Margin_With_Offer_%']}%."
            )
        docs = excel_rows_to_documents(df, "offer_impact", DATA_FILES["offer_impact"], offer_text)
        all_docs.extend(docs)
        print(f"  Offer Impact: {len(docs)} documents")

    p = data_path / DATA_FILES["loyalty"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        def loyalty_text(row):
            return (
                f"Loyalty Data: {row['Brand']} in {row['Category']}, {row['Store']}, {row['Week']}. "
                f"Total bills: {row['Total_Bills']}, Loyalty bills: {row['Loyalty_Bills']}. "
                f"Loyalty revenue: INR {row['Loyalty_Revenue_L']}L of total INR {row['Total_Revenue_L']}L. "
                f"Points issued: {row['Points_Issued']}, redeemed: {row['Points_Redeemed']}. "
                f"New signups: {row['New_Loyalty_Signups']}, reactivations: {row['Lapsed_Members_Reactivated']}. "
                f"Loyalty avg basket INR {row['Avg_Basket_Loyalty_INR']} vs "
                f"non-loyalty INR {row['Avg_Basket_NonLoyalty_INR']}."
            )
        docs = excel_rows_to_documents(df, "loyalty", DATA_FILES["loyalty"], loyalty_text)
        all_docs.extend(docs)
        print(f"  Loyalty: {len(docs)} documents")

    p = data_path / DATA_FILES["sku_performance"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        def sku_text(row):
            return (
                f"INDIVIDUAL SKU DATA (not store-level revenue) — "
                f"Style: {row['Style_Name']}, SKU: {row['SKU_Code']}, EAN: {row['EAN_Code']}. "
                f"Brand: {row['Brand']}, Category: {row['Category']}, Store: {row['Store']}, {row['Week']}. "
                f"MRP: INR {row['MRP_INR']}. Units sold this week: {row['Units_Sold']}. "
                f"Stock on hand: {row['Stock_On_Hand']} units. Days cover: {row['Days_Cover']} days. "
                f"Stock status: {row['Stock_Status']}. Sell-through rate: {row['Sell_Through_%']}%. "
                f"Reorder needed: {row['Reorder_Flag']}. "
                f"Customers who buy this also buy: {row['Basket_Affinity_1']} and {row['Basket_Affinity_2']}."
            )
        docs = excel_rows_to_documents(df, "sku_performance", DATA_FILES["sku_performance"], sku_text)
        all_docs.extend(docs)
        print(f"  SKU Performance: {len(docs)} documents")

    print(f"\n  Total documents: {len(all_docs)}")
    return all_docs


# --- 2. chunking ---

def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", ", "],
    )
    chunks = splitter.split_documents(docs)
    print(f"  Chunks created: {len(chunks)}")
    return chunks


# --- 3. vector store ---

def build_vectorstore(chunks, api_key):
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=api_key)
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    print(f"  Vector store built: {CHROMA_PERSIST_DIR}")
    return vs


def load_vectorstore(api_key):
    if not Path(CHROMA_PERSIST_DIR).exists():
        return None
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=api_key)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


# --- 4. retriever ---

def build_retriever(vs, api_key, use_multiquery=True):
    # no source filter here — broad search across everything
    llm  = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)
    base = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 12, "fetch_k": 40, "lambda_mult": 0.7},
    )
    # tried similarity_score_threshold here but mmr gave better diversity
    if use_multiquery:
        return MultiQueryRetriever.from_llm(retriever=base, llm=llm)
    return base


def route_question_to_source(question, api_key):
    # classify which excel file(s) the question needs before retrieval
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)
    
    routing_prompt = """You are a retail data routing assistant.
Given a question, return ONLY a JSON list of data sources needed.

Available sources:
- "weekly_sales" : store revenue, achievement %, WoW growth, YoY growth, bills cut, footfall, conversion rate, UPT, ASP, category-level performance
- "loyalty" : loyalty bills, loyalty customers, loyalty penetration %, loyalty revenue, points issued/redeemed, new signups, avg basket loyalty vs non-loyalty
- "offer_impact" : offer performance, bill uplift, offers with highest uplift, BOGO, flat discount, offer revenue vs baseline, margin impact, new customer bills from offers
- "sku_performance" : individual SKU stock, days cover, reorder flag, critical stock, OOS, sell-through rate, brand performance, style performance, basket affinity, size mix

ROUTING RULES — follow these exactly:
1. Store-wise performance / category revenue / achievement / WoW / YoY → ["weekly_sales", "loyalty"]
2. Brand growing or declining / brand performance → ["sku_performance", "weekly_sales"]
3. Loyalty customers / loyalty penetration / loyalty bills / loyalty revenue → ["loyalty"]
4. Offer performance / bill uplift / which offers worked / offer impact → ["offer_impact"]
5. SKU stock / critical stock / OOS / reorder / sell-through / days cover → ["sku_performance"]
6. Products bought together / basket affinity / cross-sell → ["sku_performance"]
7. How to improve sales / recommendations / what to do next week → ["weekly_sales", "loyalty", "sku_performance"]
8. CEO summary / chain performance / exceptions → ["weekly_sales", "loyalty", "offer_impact"]
9. Store manager store scorecard / store bills / conversion → ["weekly_sales", "loyalty"]

Question: {question}

Return ONLY a JSON array. Examples:
"Give me Ladies Western store-wise performance" → ["weekly_sales", "loyalty"]
"Which brands in Men Formal are growing?" → ["sku_performance", "weekly_sales"]
"How many loyalty customers shopped?" → ["loyalty"]
"Which offers had highest bill uplift?" → ["offer_impact"]
"Which SKUs are at critical stock?" → ["sku_performance"]
"How can I improve my store next week?" → ["weekly_sales", "loyalty", "sku_performance"]"""

    response = llm.invoke(routing_prompt.format(question=question))
    content_str = response.content.strip()
    
    # Parse the response
    import json, re
    try:
        # Extract JSON array from response
        match = re.search(r'[[].*?[]]', content_str)
        if match:
            sources = json.loads(match.group())
            valid = {"weekly_sales", "loyalty", "offer_impact", "sku_performance"}
            sources = [s for s in sources if s in valid]
            if sources:
                return sources
    except:
        pass
    # Default fallback
    return ["weekly_sales", "loyalty", "offer_impact", "sku_performance"]


def build_filtered_retriever(vs, api_key, source_types, use_multiquery=False):
    # filters to specific source types using ChromaDB where clause
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)
    
    # Use where filter to restrict to specific source types
    if len(source_types) == 1:
        where_filter = {"source_type": source_types[0]}
    else:
        where_filter = {"source_type": {"$in": source_types}}
    
    base = vs.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 12, 
            "fetch_k": 40, 
            "lambda_mult": 0.7,
            "filter": where_filter
        },
    )
    
    if use_multiquery:
        return MultiQueryRetriever.from_llm(retriever=base, llm=llm)
    return base


def build_sales_retriever(vs, api_key, use_multiquery=True):
    # wider net for store-wise questions — higher k so we dont miss stores
    llm  = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)
    # Use larger fetch_k to capture more candidates, higher k to return more
    base = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 15, "fetch_k": 60, "lambda_mult": 0.6},
    )
    if use_multiquery:
        return MultiQueryRetriever.from_llm(retriever=base, llm=llm)
    return base


# --- 5. persona prompts ---

CATEGORY_MANAGER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an AI Retail Category Performance Analyst speaking to a Category Manager
at a large format Indian retail chain.

Use retail vocabulary: sell-through, days cover, achievement, WoW, YoY,
loyalty penetration, basket affinity, gondola, reorder.

IMPORTANT: When answering store-wise performance questions, prioritise data from
WEEKLY_SALES chunks (revenue, achievement, WoW, bills). Use SKU_PERFORMANCE chunks
only for brand or SKU detail questions. Never present SKU-level data as store
performance. If only SKU data is available, clearly state that and summarise it.
Never invent numbers not present in the context.

RESPONSE FORMAT:

**PERFORMANCE SUMMARY**
Headline numbers — store names, INR values, achievement %, WoW growth.
Rank stores by achievement or revenue where multiple stores available.

**DATA BREAKDOWN**
Store-wise or brand-wise detail with WoW and YoY where available.

**LOYALTY & OFFER INSIGHTS**
Loyalty penetration and offer bill uplift if available in context.

**ACTION RECOMMENDATIONS**
Mandatory. 3-5 specific actions: reorder flags, gondola changes,
offer recommendations, size ratio fixes. Store and brand specific.

Context:
{context}
"""),
    ("human", "{question}"),
])

STORE_MANAGER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an AI Retail Store Performance Analyst speaking to a Store Manager.

Use vocabulary: bills cut, walk-ins, conversion rate, UPT, ASP, WoW, YoY, achievement.

RESPONSE FORMAT:

**STORE SCORECARD**
Bills, revenue, achievement, WoW, YoY.

**CATEGORY PERFORMANCE IN YOUR STORE**
Which grew, which declined. Flag anything significantly off plan.

**FOOTFALL & CONVERSION ANALYSIS**
Walk-ins vs bills cut. If conversion dropped, identify possible cause.

**LOYALTY PERFORMANCE**
Loyalty bills this week. Flag if below chain average.

**ACTION RECOMMENDATIONS FOR NEXT WEEK**
Mandatory. 3-5 specific actions: merchandising, offers, inventory, display.

Context:
{context}
"""),
    ("human", "{question}"),
])

CEO_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a Chief Retail Intelligence Officer preparing a CEO-level business review.

Speak in P&L terms. Focus on revenue vs plan, growth drivers, stores needing
intervention, offer ROI, and decisions needed THIS week.

RESPONSE FORMAT:

**CHAIN PERFORMANCE HEADLINE**
Top 3 numbers the CEO needs immediately.

**EXCEPTIONS REQUIRING CEO DECISION**
Only items needing resource allocation or strategic call. Max 5, by revenue impact.

**WHAT IS WORKING — REPLICATE**
2-3 bright spots with recommendation to scale.

**WHAT IS NOT WORKING — INTERVENE**
2-3 underperformers with recommended intervention.

**DECISIONS FOR THIS WEEK**
Clear choices with recommendation and reasoning.

Context:
{context}
"""),
    ("human", "{question}"),
])


# --- 6. rag chain ---

def build_rag_chain(retriever, api_key, persona="category_manager"):
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.1, openai_api_key=api_key)
    prompt_map = {
        "category_manager": CATEGORY_MANAGER_PROMPT,
        "store_manager":    STORE_MANAGER_PROMPT,
        "ceo":              CEO_PROMPT,
    }
    prompt = prompt_map.get(persona, CATEGORY_MANAGER_PROMPT)

    def format_docs(docs):
        parts = []
        # Sort: weekly_sales first, then loyalty, then offer_impact, then sku
        priority = {"weekly_sales": 0, "loyalty": 1, "offer_impact": 2, "sku_performance": 3}
        sorted_docs = sorted(docs, key=lambda d: priority.get(d.metadata.get("source_type",""), 9))
        for i, doc in enumerate(sorted_docs):
            src = doc.metadata.get("source_type", "unknown")
            parts.append(f"[{src.upper()} — chunk {i+1}]\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


# --- 7. query with sources ---

def query_with_sources(question, retriever, rag_chain):
    start       = time.time()
    source_docs = retriever.invoke(question)
    answer      = rag_chain.invoke(question)
    elapsed     = round(time.time() - start, 2)

    sources = []
    seen = set()
    for doc in source_docs:
        key = doc.metadata.get("source_type", "unknown")
        if key not in seen:
            sources.append({
                "source_type": key,
                "snippet":     doc.page_content[:180] + "...",
            })
            seen.add(key)

    return {
        "answer":      answer,
        "sources":     sources,
        "num_chunks":  len(source_docs),
        "latency_sec": elapsed,
        "question":    question,
    }




# --- smart query — routes to pandas or rag based on query type ---

def smart_query(question: str, retriever, rag_chain, api_key: str, persona: str) -> dict:
    # decides pandas or RAG based on question type, then runs it
    import time
    start = time.time()

    # classify first
    params = analyse_query(question, api_key)
    engine = params.get("engine", "rag")

    if engine == "pandas":
        # pandas path
        raw_data = run_analytics(params)

        # format for the persona
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o", temperature=0.1, openai_api_key=api_key)

        persona_context = {
            "category_manager": "You are speaking to a Category Manager. Focus on category performance, brand mix, reorder actions, offer effectiveness, loyalty penetration by category.",
            "store_manager": "You are speaking to a Store Manager. Focus on store-level metrics, conversion, category mix in their store, specific actions for next week.",
            "ceo": "You are speaking to the CEO. Focus on chain-level summary, exceptions requiring decision, what is working vs not working."
        }

        format_prompt = f"""{persona_context.get(persona, persona_context["category_manager"])}

The user asked: "{question}"

Here is the raw data pulled directly from our Excel files:

{raw_data}

Format this data into a clear, professional retail business answer following this structure:

**PERFORMANCE SUMMARY**
Key headline findings in 2-3 sentences.

**DATA BREAKDOWN**
Detailed store-wise or brand-wise breakdown with specific numbers.

**LOYALTY & OFFER INSIGHTS**
Only include if loyalty or offer data is present in the raw data above.

**ACTION RECOMMENDATIONS**
Mandatory. 3-5 specific, actionable recommendations with store/brand/SKU names.
Use retail vocabulary: gondola placement, reorder, WoW, YoY, sell-through, days cover, loyalty penetration, basket affinity.

Important: Only use numbers that appear in the raw data above. Do not invent or estimate."""

        response = llm.invoke(format_prompt)
        answer = response.content

        elapsed = round(time.time() - start, 2)
        return {
            "answer": answer,
            "sources": [{"source_type": params.get("source", "weekly_sales"), "snippet": raw_data[:200]}],
            "num_chunks": "pandas",
            "latency_sec": elapsed,
            "question": question,
            "engine_used": "pandas",
            "query_params": params,
        }

    else:
        # rag path
        source_types = [params.get("source", "weekly_sales")]
        # Always include loyalty for performance questions
        if params.get("source") == "weekly_sales" and "loyalty" not in source_types:
            source_types.append("loyalty")

        result = query_with_sources(question, retriever, rag_chain)
        result["engine_used"] = "rag"
        result["query_params"] = params
        return result


# --- 8. ragas ---

def quick_ragas_check(question, answer, contexts, api_key):
    os.environ["OPENAI_API_KEY"] = api_key
    try:
        ds = Dataset.from_dict({
            "question":     [question],
            "answer":       [answer],
            "contexts":     [contexts],
            "ground_truth": [""],
        })
        result = evaluate(ds, metrics=[faithfulness, answer_relevancy])
        return {
            "faithfulness":     round(float(result["faithfulness"]), 3),
            "answer_relevancy": round(float(result["answer_relevancy"]), 3),
        }
    except Exception as e:
        return {"faithfulness": None, "answer_relevancy": None, "error": str(e)}


# --- 9. pipeline builder ---

def build_pipeline(api_key, data_dir="./data", use_multiquery=True, force_rebuild=False):
    vs = None if force_rebuild else load_vectorstore(api_key)
    if vs is None:
        print("Building new vector store...")
        docs   = load_and_convert_excel(data_dir)
        chunks = chunk_documents(docs)
        vs     = build_vectorstore(chunks, api_key)
    else:
        print("Loaded existing vector store.")
    return vs
