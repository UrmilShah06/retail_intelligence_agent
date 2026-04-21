# rag_backend.py
# core pipeline: ingestion, chunking, retrieval, generation
# uses langchain_classic for MultiQueryRetriever (moved out of community in newer versions)
#
# this file went through a lot of changes — started as pure RAG, then added pandas routing,
# then the hybrid path which honestly took the most iteration to get right
# getting each query type to route correctly AND produce acceptable RAGAS scores
# was the hardest part of this whole project — spent two days on routing alone
#
# still not happy with how the format prompts are organized — there are 5 of them now
# inside smart_query() which is too many for one function but splitting them out
# made things worse (import hell + prompt versioning became a nightmare)
# leaving it as is for now
#
# - RETRIEVER_K is set to 8 but 12 works better in practice for store-wise questions
#   where you need all stores in context — bumping this up increases latency though
#   left at 8 for now, flagging for when we tune this properly
#
# - RAGAS evaluation - should move this to async
#   run it as a background job rather than blocking the UI
#
# - the hybrid path (pandas scorecard + RAG context) was the last thing added
#   almost scrapped it twice — first version was returning store totals instead of
#   category breakdown, second version had the loyalty data missing entirely
#   third version works but the WoW in the scorecard header is off by one week sometimes
#   noted, not fixed yet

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
from langchain.retrievers.multi_query import MultiQueryRetriever

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from analytics_engine import analyse_query, run_analytics

CHROMA_PERSIST_DIR = "./chroma_db_v2"
COLLECTION_NAME    = "retail_monday_review"
CHUNK_SIZE         = 600
CHUNK_OVERLAP      = 100
RETRIEVER_K        = 8  # 12 works better in practice but slower — tuning needed
MODEL_NAME         = "gpt-4o"
EMBED_MODEL        = "text-embedding-3-small"

DATA_FILES = {
    "weekly_sales":    "01_Weekly_Sales_Report.xlsx",
    "offer_impact":    "02_Offer_Impact_Report.xlsx",
    "loyalty":         "03_Loyalty_Report.xlsx",
    "sku_performance": "04_SKU_Performance_Report.xlsx",
}


def check_guardrails(question, persona, api_key):
    # relevance + tone + persona scope check before hitting the LLM
    # if guardrail itself fails we let the question through — better to answer than block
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

    return {"pass": True}


def excel_rows_to_documents(df, source_type, file_name, text_template, meta_cols=None):
    docs = []
    for _, row in df.iterrows():
        try:
            text = text_template(row)
            if text:
                meta = {"source_type": source_type, "file_name": file_name}
                if meta_cols:
                    for col in meta_cols:
                        if col in row:
                            meta[col.lower()] = str(row[col]) if pd.notna(row[col]) else ""
                docs.append(Document(page_content=text, metadata=meta))
        except Exception:
            continue
    return docs


def load_and_convert_excel(data_dir="./data"):
    # this is the most important function in the pipeline
    # the text templates here took the most iteration to get right —
    # bad templates = bad embeddings = bad retrieval = bad answers
    all_docs = []
    data_path = Path(data_dir)

    p = data_path / DATA_FILES["weekly_sales"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        # recalculate formula columns that are null in Excel
        df['Achievement_%'] = (df['Actual_INR_L'] / df['Target_INR_L'] * 100).round(1)
        df['WoW_Growth_%'] = ((df['Actual_INR_L'] / df['LW_INR_L'] - 1) * 100).round(1)
        df['YoY_Growth_%'] = ((df['Actual_INR_L'] / df['LYLY_INR_L'] - 1) * 100).round(1)
        def sales_text(row):
            try:
                actual = float(row['Actual_INR_L'])
                target = float(row['Target_INR_L'])
                ach = float(row['Achievement_%'])
                ach_status = "ABOVE TARGET" if ach >= 100 else "BELOW TARGET"
            except:
                actual = row['Actual_INR_L']; target = row['Target_INR_L']
                ach = "N/A"; ach_status = ""
            try:
                wow = float(row['WoW_Growth_%'])
                wow_str = f"+{wow}%" if wow >= 0 else f"{wow}%"
            except:
                wow_str = "N/A"
            try:
                yoy = float(row['YoY_Growth_%'])
                yoy_str = f"+{yoy}%" if yoy >= 0 else f"{yoy}%"
            except:
                yoy_str = "N/A"
            return (
                f"STORE PERFORMANCE DATA — {row['Category']} category, {row['Store']} store, {row['Week']}. "
                f"This is store-wise weekly sales and year-on-year performance data. "
                f"Revenue this week: INR {actual}L. Target: INR {target}L. Achievement: {ach}% ({ach_status}). "
                f"Week-on-Week (WoW) growth: {wow_str}. "
                f"Year-on-Year (YoY) growth: {yoy_str}. "
                f"Bills cut: {row['Bills_Count']}. Units sold: {row['Units_Sold']}. "
                f"Average selling price (ASP): INR {row['ASP_INR']}. "
                f"Footfall: {row['Footfall']}. Conversion rate: {round(row['Conversion_%']*100, 1)}%. UPT: {row['UPT']}."
            )
        docs = excel_rows_to_documents(df, "weekly_sales", DATA_FILES["weekly_sales"], sales_text,
                                        meta_cols=["Store", "Category", "Week"])
        all_docs.extend(docs)
        print(f"  Weekly Sales: {len(docs)} documents")

    p = data_path / DATA_FILES["offer_impact"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        # recalculate formula columns
        df['Offer_Uplift_Bills_%'] = ((df['Bills_With_Offer'] / df['Bills_Without_Offer_Baseline'] - 1) * 100).round(1)
        df['Revenue_Uplift_%'] = ((df['Revenue_With_Offer_L'] / df['Revenue_Baseline_L'] - 1) * 100).round(1)
        df['Margin_Impact_pp'] = (df['Margin_With_Offer_%'] - df['Margin_Without_Offer_%']).round(1)
        def get_effectiveness(row):
            if row['Offer_Uplift_Bills_%'] >= 20 and row['Revenue_Uplift_%'] >= 20:
                return 'High'
            elif row['Offer_Uplift_Bills_%'] >= 10 or row['Revenue_Uplift_%'] >= 10:
                return 'Medium'
            else:
                return 'Low'
        df['Offer_Effectiveness'] = df.apply(get_effectiveness, axis=1)
        def offer_text(row):
            margin_str = f"+{row['Margin_Impact_pp']}pp" if row['Margin_Impact_pp'] >= 0 else f"{row['Margin_Impact_pp']}pp"
            return (
                f"Offer Performance: '{row['Offer_Name']}' ({row['Offer_Type']}) "
                f"for {row['Category']} in {row['Store']}, {row['Run_Week']}. "
                f"Bills with offer: {row['Bills_With_Offer']} vs baseline {row['Bills_Without_Offer_Baseline']} "
                f"(+{row['Offer_Uplift_Bills_%']}% bill uplift). "
                f"Revenue with offer: INR {row['Revenue_With_Offer_L']}L vs baseline INR {row['Revenue_Baseline_L']}L "
                f"(+{row['Revenue_Uplift_%']}% revenue uplift). "
                f"Loyalty bills: {row['Loyalty_Bills_In_Offer']}, New customer bills: {row['New_Customer_Bills']}. "
                f"Margin before offer: {round(row['Margin_Without_Offer_%']*100, 1)}%, after offer: {round(row['Margin_With_Offer_%']*100, 1)}%, "
                f"margin impact: {margin_str}. Offer effectiveness: {row['Offer_Effectiveness']}."
            )
        docs = excel_rows_to_documents(df, "offer_impact", DATA_FILES["offer_impact"], offer_text,
                                        meta_cols=["Store", "Category", "Run_Week"])
        all_docs.extend(docs)
        print(f"  Offer Impact: {len(docs)} documents")

    p = data_path / DATA_FILES["loyalty"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        # recalculate formula columns
        df['Loyalty_Penetration_%'] = (df['Loyalty_Bills'] / df['Total_Bills'] * 100).round(1)
        df['Loyalty_Rev_Share_%'] = (df['Loyalty_Revenue_L'] / df['Total_Revenue_L'] * 100).round(1)
        df['Redemption_Rate_%'] = (df['Points_Redeemed'] / df['Points_Issued'] * 100).round(1)
        df['Loyalty_Basket_Premium_%'] = ((df['Avg_Basket_Loyalty_INR'] / df['Avg_Basket_NonLoyalty_INR'] - 1) * 100).round(1)
        # fix decimal to percent
        df['Loyalty_YoY_Growth_%'] = (df['Loyalty_YoY_Growth_%'] * 100).round(1)
        def loyalty_text(row):
            yoy_str = f"+{row['Loyalty_YoY_Growth_%']}%" if row['Loyalty_YoY_Growth_%'] >= 0 else f"{row['Loyalty_YoY_Growth_%']}%"
            premium_str = f"+{row['Loyalty_Basket_Premium_%']}%" if row['Loyalty_Basket_Premium_%'] >= 0 else f"{row['Loyalty_Basket_Premium_%']}%"
            return (
                f"Loyalty Data: {row['Brand']} brand in {row['Category']} category, {row['Store']} store, {row['Week']}. "
                f"Total bills: {row['Total_Bills']}, Loyalty bills: {row['Loyalty_Bills']}, "
                f"Loyalty penetration: {row['Loyalty_Penetration_%']}%. "
                f"Loyalty revenue: INR {row['Loyalty_Revenue_L']}L of total INR {row['Total_Revenue_L']}L "
                f"({row['Loyalty_Rev_Share_%']}% loyalty revenue share). "
                f"Points issued: {row['Points_Issued']}, redeemed: {row['Points_Redeemed']} "
                f"(redemption rate: {row['Redemption_Rate_%']}%). "
                f"New signups: {row['New_Loyalty_Signups']}, reactivations: {row['Lapsed_Members_Reactivated']}. "
                f"Loyalty avg basket INR {row['Avg_Basket_Loyalty_INR']} vs "
                f"non-loyalty INR {row['Avg_Basket_NonLoyalty_INR']} (basket premium: {premium_str}). "
                f"Top tier member bills: {row['Top_Tier_Members_Bills']}. "
                f"Loyalty YoY growth: {yoy_str}."
            )
        docs = excel_rows_to_documents(df, "loyalty", DATA_FILES["loyalty"], loyalty_text,
                                        meta_cols=["Store", "Category", "Brand", "Week"])
        all_docs.extend(docs)
        print(f"  Loyalty: {len(docs)} documents")

    p = data_path / DATA_FILES["sku_performance"]
    if p.exists():
        df = pd.read_excel(p)
        df.columns = df.columns.str.strip()
        # recalculate formula columns
        df['Margin_%'] = ((df['MRP_INR'] - df['Cost_Price_INR']) / df['MRP_INR'] * 100).round(1)
        df['Reorder_Flag'] = df.apply(lambda r: 'YES' if r['Stock_On_Hand'] <= r['Reorder_Level'] else 'NO', axis=1)
        df['Stock_Status'] = df.apply(lambda r:
            'OOS' if r['Stock_On_Hand'] == 0
            else 'Critical' if r['Days_Cover'] <= 7
            else 'Low' if r['Days_Cover'] <= 14
            else 'OK', axis=1)
        # fix decimal to percent
        df['WoW_Units_Growth_%'] = (df['WoW_Units_Growth_%'] * 100).round(1)
        def sku_text(row):
            wow_str = f"+{row['WoW_Units_Growth_%']}%" if row['WoW_Units_Growth_%'] >= 0 else f"{row['WoW_Units_Growth_%']}%"
            # semantic prefix critical — SKU file has most rows, without prefix RAG defaults to SKU for revenue questions
            return (
                f"INDIVIDUAL SKU DATA (not store-level revenue) — "
                f"Style: {row['Style_Name']}, SKU: {row['SKU_Code']}, EAN: {row['EAN_Code']}. "
                f"Brand: {row['Brand']}, Category: {row['Category']}, Store: {row['Store']}, {row['Week']}. "
                f"MRP: INR {row['MRP_INR']}. Margin: {row['Margin_%']}%. "
                f"Units sold this week: {row['Units_Sold']}. WoW units growth: {wow_str}. "
                f"Stock on hand: {row['Stock_On_Hand']} units. Days cover: {row['Days_Cover']} days. "
                f"Stock status: {row['Stock_Status']}. Reorder needed: {row['Reorder_Flag']} "
                f"(reorder level: {row['Reorder_Level']} units). "
                f"Sell-through rate: {round(row['Sell_Through_%']*100, 1)}%. "
                f"Size mix — S: {round(row['Size_S_%']*100, 1)}%, M: {round(row['Size_M_%']*100, 1)}%, L: {round(row['Size_L_%']*100, 1)}%, XL: {round(row['Size_XL_%']*100, 1)}%. "
                f"Customers who buy this also buy: {row['Basket_Affinity_1']} and {row['Basket_Affinity_2']}."
            )
        docs = excel_rows_to_documents(df, "sku_performance", DATA_FILES["sku_performance"], sku_text,
                                        meta_cols=["Store", "Category", "Brand", "Week"])
        all_docs.extend(docs)
        print(f"  SKU Performance: {len(docs)} documents")

    print(f"\n  Total documents: {len(all_docs)}")
    return all_docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", ", "],
    )
    chunks = splitter.split_documents(docs)
    print(f"  Chunks created: {len(chunks)}")
    return chunks




def build_vectorstore(chunks, api_key):
    import chromadb
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=api_key)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        client=client,
    )
    print(f"  Vector store built: {CHROMA_PERSIST_DIR}")
    return vs


def load_vectorstore(api_key):
    if not Path(CHROMA_PERSIST_DIR).exists():
        return None
    import chromadb
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=api_key)
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        client=client,
    )


def build_retriever(vs, api_key, use_multiquery=True):
    # MMR gives better diversity than pure similarity — tried similarity_score_threshold
    # but it was too aggressive, cutting out relevant chunks
    llm  = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)
    base = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 12, "fetch_k": 40, "lambda_mult": 0.7},
    )
    if use_multiquery:
        return MultiQueryRetriever.from_llm(retriever=base, llm=llm)
    return base


def build_metadata_retriever(vs, api_key, store=None, category=None, brand=None,
                              source_types=None, use_multiquery=False):
    # metadata-filtered retrieval — constrains search space before MMR runs
    # this is the correct pattern for structured retail data in RAG
    # pure semantic similarity retrieves wrong store/category chunks without this
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)

    where_conditions = []
    if source_types and len(source_types) == 1:
        where_conditions.append({"source_type": source_types[0]})
    elif source_types and len(source_types) > 1:
        where_conditions.append({"source_type": {"$in": source_types}})
    if store and store != "all":
        where_conditions.append({"store": store})
    if category:
        where_conditions.append({"category": category})
    if brand:
        where_conditions.append({"brand": brand})

    if len(where_conditions) == 1:
        where_filter = where_conditions[0]
    elif len(where_conditions) > 1:
        where_filter = {"$and": where_conditions}
    else:
        where_filter = None

    search_kwargs = {"k": 12, "fetch_k": 40, "lambda_mult": 0.7}
    if where_filter:
        search_kwargs["filter"] = where_filter

    base = vs.as_retriever(search_type="mmr", search_kwargs=search_kwargs)

    if use_multiquery:
        return MultiQueryRetriever.from_llm(retriever=base, llm=llm)
    return base


def route_question_to_source(question, api_key):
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

    import json, re
    try:
        match = re.search(r'[[].*?[]]', content_str)
        if match:
            sources = json.loads(match.group())
            valid = {"weekly_sales", "loyalty", "offer_impact", "sku_performance"}
            sources = [s for s in sources if s in valid]
            if sources:
                return sources
    except:
        pass

    return ["weekly_sales", "loyalty", "offer_impact", "sku_performance"]


def build_filtered_retriever(vs, api_key, source_types, use_multiquery=False):
    # filters to specific source types using ChromaDB where clause
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)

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
    # wider net for store-wise questions — need all stores in context
    # higher k and fetch_k so we dont miss stores when there are 12 stores in the dataset
    llm  = ChatOpenAI(model=MODEL_NAME, temperature=0, openai_api_key=api_key)
    base = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 15, "fetch_k": 60, "lambda_mult": 0.6},
    )
    if use_multiquery:
        return MultiQueryRetriever.from_llm(retriever=base, llm=llm)
    return base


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

CRITICAL — DATA RECENCY RULE:
The dataset contains multiple weeks. ALWAYS prioritise the most recent weeks: W13_FY25, W12_FY25, W11_FY25, W10_FY25.
Present data in reverse chronological order — W13 first, then W12, W11, W10.
If context contains older weeks (W06, W04, W02 etc), use them only to show YoY comparisons, never as primary performance data.
Never present a week older than W10_FY25 as the current performance.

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

CRITICAL — DATA RECENCY RULE:
The dataset contains multiple weeks. ALWAYS prioritise the most recent weeks: W13_FY25, W12_FY25, W11_FY25, W10_FY25.
Present data in reverse chronological order — W13 first, then W12, W11, W10.
If context contains older weeks (W06, W04, W02 etc), use them only to show YoY comparisons, never as primary performance data.
Never present a week older than W10_FY25 as the current performance.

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

CRITICAL — DATA RECENCY RULE:
The dataset contains multiple weeks. ALWAYS prioritise the most recent weeks: W13_FY25, W12_FY25, W11_FY25, W10_FY25.
Present data in reverse chronological order — W13 first, then W12, W11, W10.
If context contains older weeks (W06, W04, W02 etc), use them only to show YoY comparisons, never as primary performance data.
Never present a week older than W10_FY25 as the current performance.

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
        # sort weekly_sales first so the LLM sees revenue data before SKU data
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


def smart_query(question, retriever, rag_chain, api_key, persona, vectorstore=None):
    # hybrid routing — pandas for aggregation, RAG for contextual and SKU-level queries
    # the two engines complement each other:
    # pandas gives exact numbers from full dataset, no hallucination risk
    # RAG gives contextual retrieval for qualitative questions, style lookups,
    # basket affinity, and questions where semantic understanding matters more than aggregation
    import time
    start = time.time()

    params = analyse_query(question, api_key)
    engine = params.get("engine", "rag")

    if engine == "hybrid":
        # hybrid path — pandas for exact store metrics, RAG for diagnostic reasoning
        # used for "why" questions about a specific store
        #
        # this took the longest to get right out of everything in this file
        # the problem was that the pandas scorecard was returning category-level data
        # but the RAG retriever was also pulling category chunks — so the LLM was
        # seeing duplicate context and hallucinating numbers that were averages of both
        # fix was to pass the full scorecard as structured context and tell the LLM
        # explicitly which part comes from which source
        # RAGAS faithfulness jumped from 0.71 to 0.93 after that change
        import time as _time
        from langchain_openai import ChatOpenAI as _ChatOpenAI
        from analytics_engine import get_store_scorecard

        store = params.get("store")
        if not store or store == "all":
            # fallback to RAG if no store identified
            params["engine"] = "rag"
            engine = "rag"
        else:
            scorecard_data = get_store_scorecard(store)

            # now get RAG context for this store — SKU, offer, loyalty chunks
            try:
                vs_obj = retriever.retriever.vectorstore if hasattr(retriever, 'retriever') else retriever.vectorstore
                diag_retriever = build_metadata_retriever(
                    vs_obj, api_key,
                    store=store,
                    source_types=["weekly_sales", "loyalty", "sku_performance", "offer_impact"],
                    use_multiquery=False
                )
            except Exception:
                diag_retriever = retriever

            rag_docs = diag_retriever.invoke(question)
            rag_context = "\n\n".join([d.page_content for d in rag_docs[:8]])

            llm = _ChatOpenAI(model=MODEL_NAME, temperature=0.1, openai_api_key=api_key)

            hybrid_prompt = f"""You are a Retail Store Performance Analyst answering a Store Manager.

The manager asked: "{question}"

PART 1 — STRUCTURED STORE DATA (from Excel, exact numbers):
{scorecard_data}

PART 2 — CONTEXTUAL INTELLIGENCE (from RAG retrieval — SKU stock, offers, loyalty detail):
{rag_context}

Using BOTH data sources above, answer in this structure:

**STORE SCORECARD**
Store total: Revenue, Target, Achievement%, WoW, YoY, Bills for W13.
Footfall and conversion trend: W13, W12, W11 side by side. Highlight the direction.

**CATEGORY PERFORMANCE**
All categories for W13: Achievement, WoW, Bills. Flag categories with declining conversion or bills.

**DIAGNOSTIC REASONING**
Using the contextual data, explain WHY conversion or performance is dropping.
Look for: stock issues (OOS/Critical SKUs reducing choice), offer expiry (offer ended reducing footfall),
loyalty basket changes, specific category declines pulling store down.
Be specific — name categories, SKUs, offers where evidence exists.

**LOYALTY PERFORMANCE**
Loyalty penetration and basket premium for W13. Flag if below chain average (41%).

**ACTION RECOMMENDATIONS FOR NEXT WEEK**
3-5 specific actions directly addressing the diagnostic findings above.
Name specific categories, SKUs, offer types. Use retail vocabulary.

Important: Only use numbers from the data above. Do not invent."""

            response = llm.invoke(hybrid_prompt)
            answer = response.content

            elapsed = round(_time.time() - start, 2)
            return {
                "answer": answer,
                "sources": [{"source_type": "hybrid", "snippet": f"Pandas scorecard + RAG context for {store}"}],
                "num_chunks": len(rag_docs),
                "latency_sec": elapsed,
                "question": question,
                "engine_used": "hybrid",
                "query_params": params,
            }

    if engine == "pandas":
        raw_data = run_analytics(params)

        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o", temperature=0.1, openai_api_key=api_key)

        persona_context = {
            "category_manager": "You are speaking to a Category Manager. Focus on category performance, brand mix, reorder actions, offer effectiveness, loyalty penetration by category.",
            "store_manager": "You are speaking to a Store Manager. Focus on store-level metrics, conversion, category mix in their store, specific actions for next week.",
            "ceo": "You are speaking to the CEO. Focus on chain-level summary, exceptions requiring decision, what is working vs not working."
        }

        # select prompt based on query type
        is_threshold = params.get("aggregation") == "threshold"
        is_top_bottom = params.get("aggregation") == "top_bottom"
        is_trends = params.get("aggregation") == "trends"

        if is_top_bottom:
            format_prompt = f"""{persona_context.get(persona, persona_context["ceo"])}

The user asked: "{question}"

Here is the raw data pulled directly from our Excel files:

{raw_data}

Format as a CEO exception management brief:

**CHAIN HEADLINE**
One sentence: total revenue, total target, chain achievement%.

**TOP PERFORMING STORES**
For each top store — one line per store:
Store name: Revenue INR XL | Target INR XL | Achievement X% | WoW X% | YoY X% | Bills XXXX | Footfall XXXX | Conversion X% | Loyalty penetration X%
End with: "Recommendation: Continue what is working — [specific action]"

**BOTTOM PERFORMING STORES**
Same format as above for bottom stores.
End with: "Intervention needed: [specific action for each store]"

**LOYALTY EXCEPTIONS**
Top 3 and bottom 3 stores by loyalty penetration with penetration%, revenue, bills, basket premium.

**CEO DECISIONS THIS WEEK**
3-5 specific decisions needed — resource allocation, offer extension, intervention calls.
Name specific stores. Use retail vocabulary.

Important: Only use numbers from the raw data. Do not invent."""

        elif is_trends:
            format_prompt = f"""{persona_context.get(persona, persona_context["ceo"])}

The user asked: "{question}"

Here is the raw data pulled directly from our Excel files:

{raw_data}

Format as a CEO growth trend brief:

**STORE GROWTH TRENDS**
Show all 12 stores. For each store show W13, W12, W11 on separate lines: Achievement% | WoW% | Revenue INR XL
At the end flag: Top 3 improving stores (WoW positive trend) and Bottom 3 declining stores.

**CATEGORY GROWTH TRENDS**
Show all 8 categories with W13, W12, W11: Revenue INR XL | Achievement% | WoW%
Flag categories with consistent WoW decline.

**LOYALTY TRENDS**
Store-wise: show penetration% trend across W13, W12, W11. Flag stores improving vs declining.
Category-wise: show penetration% and revenue trend. Flag strongest and weakest loyalty categories.

**CEO ACTIONS**
3-5 decisions based on trend analysis — which stores/categories need intervention, which to scale.

Important: Only use numbers from the raw data. Do not invent."""

        elif is_threshold:
            format_prompt = f"""{persona_context.get(persona, persona_context["category_manager"])}

The user asked: "{question}"

Here is the raw data pulled directly from our Excel files:

{raw_data}

The data is already grouped by category. Format as follows:

**PERFORMANCE SUMMARY**
2-3 sentences: how many store-category combinations are underperforming, worst and best among them.

**DATA BREAKDOWN**
For each category section in the raw data, create a bold header **[Category Name]** then list each store on one line:
- Store name: Revenue INR XL | Target INR XL | Achievement X% | WoW X% | Bills XXXX
Keep exact same category grouping as the raw data. Show ALL stores listed.

**LOYALTY BREAKDOWN**
Mirror same category sections as DATA BREAKDOWN:
**[Category Name]**
- Store name: Loyalty penetration X% | Loyalty revenue INR XL | Loyalty bills XXXX

**ACTION RECOMMENDATIONS**
3-5 specific actions naming stores and categories that need intervention.
Use retail vocabulary: gondola, reorder, WoW, loyalty penetration, basket affinity.

Important: Only use numbers from the raw data above. Do not invent."""

        else:
            format_prompt = f"""{persona_context.get(persona, persona_context["category_manager"])}

The user asked: "{question}"

Here is the raw data pulled directly from our Excel files:

{raw_data}

Format this data into a clear, professional retail business answer:

**PERFORMANCE SUMMARY**
2-3 sentence headline — chain total or store total, best performer, worst performer.

**DATA BREAKDOWN**
CRITICAL: Show ALL stores or ALL categories in the raw data. Do not truncate or drop any rows.
Each row on one line: Name: Revenue INR XL | Target INR XL | Achievement X% | WoW X% | YoY X% | Bills XXXX
Sort by Achievement% descending.

**LOYALTY BREAKDOWN**
If loyalty data present, show store-wise or category-wise loyalty on separate lines:
Name — Loyalty penetration X% | Loyalty revenue INR XL | Basket premium X%
Show EVERY store/category. Do not collapse into chain summary.

**ACTION RECOMMENDATIONS**
Mandatory. 3-5 specific actions naming stores, categories, brands.
Use retail vocabulary: gondola placement, reorder, WoW, YoY, sell-through, days cover, loyalty penetration.
Actions must reference specific underperformers from DATA BREAKDOWN.

Important: Only use numbers from the raw data above. Do not invent or estimate."""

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
        # RAG path — use metadata-filtered retriever for precise chunk retrieval
        # this ensures store/category/brand specific queries get the right chunks
        store = params.get("store")
        category = params.get("category")
        brand = params.get("brand")
        source_types = [params.get("source", "weekly_sales")]
        if params.get("source") == "weekly_sales" and "loyalty" not in source_types:
            source_types.append("loyalty")

        # enrich query with week context so retrieval prioritises recent weeks
        RECENT_WEEKS = ["W13_FY25", "W12_FY25", "W11_FY25", "W10_FY25"]
        enriched_question = (
            f"{question} "
            f"[Focus on the most recent weeks: {', '.join(RECENT_WEEKS)}. "
            f"Show last 3-4 weeks of trend data in reverse chronological order, most recent first.]"
        )

        vs = st_retriever = retriever  # fallback
        # try to get vectorstore from retriever for metadata filtering
        # TODO: this attribute access is brittle — works with current LangChain version
        # but broke twice during upgrades, need a cleaner way to pass vectorstore through
        try:
            vs_obj = retriever.retriever.vectorstore if hasattr(retriever, 'retriever') else retriever.vectorstore
            filtered_retriever = build_metadata_retriever(
                vs_obj, api_key,
                store=store if store and store != "all" else None,
                category=category,
                brand=brand,
                source_types=source_types,
                use_multiquery=False
            )
            # rebuild rag chain with filtered retriever
            from langchain_openai import ChatOpenAI as _ChatOpenAI
            filtered_chain = build_rag_chain(filtered_retriever, api_key, persona)
            result = query_with_sources(enriched_question, filtered_retriever, filtered_chain)
            result["question"] = question  # show original question to user, not enriched
        except Exception:
            # fallback to standard retriever if metadata filtering fails
            result = query_with_sources(enriched_question, retriever, rag_chain)
            result["question"] = question

        result["engine_used"] = "rag"
        result["query_params"] = params
        return result


def quick_ragas_check(question, answer, contexts, api_key):
    # runs faithfulness + answer relevancy
    os.environ["OPENAI_API_KEY"] = api_key
    try:
        ds = Dataset.from_dict({
            "question":     [question],
            "answer":       [answer],
            "contexts":     [contexts],
            "ground_truth": [""],
        })
        res = evaluate(ds, metrics=[faithfulness, answer_relevancy])
        return {
            "faithfulness":     round(float(res["faithfulness"]), 3),
            "answer_relevancy": round(float(res["answer_relevancy"]), 3),
        }
    except Exception as e:
        # ragas occasionally throws on empty context or malformed dataset
        # not worth crashing the whole query over — just return nulls
        return {"faithfulness": None, "answer_relevancy": None, "error": str(e)}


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
# note: no try/except here deliberately — if the build fails we want it to surface
# wrapping in Exception would hide chromadb errors that are actually useful
