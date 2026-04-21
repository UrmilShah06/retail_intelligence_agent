# analytics_engine.py
# pandas layer for aggregation queries — RAG alone cant handle "all stores this week"
# loads only what it needs per call, results cached per session
#
# this file grew a lot during development — started with just get_weekly_sales_summary
# and get_loyalty_summary, ended up with 8 functions by the time routing was stable
# the routing logic in analyse_query() also changed multiple times as new query types
# were added — each time a new CEO or store manager query didn't route correctly,
# another example had to be added to the prompt
# at some point should consolidate the routing examples into a config file
# but that's a refactor for another day
#
# Few Thoughts
#
# - Add trends over X weeks, so the output shows trend not just snapshot —
#   single week can be noisy especially around festive weeks
#
# - Consider adding a store_group filter (North / South / Metro / Non-Metro)
#   so category managers can slice without naming every store individually
#
# - Basket affinity is currently read from a static column in the SKU file
#   a better approach: run an Apriori-based association rules model on monthly
#   transaction data and feed those affinity pairs back into both the pandas
#   layer and the RAG embeddings so recommendations shift with buying behaviour —
#   festive season baskets are very different from regular weeks and a static
#   column misses that completely
#
# - get_store_ranking() and get_store_scorecard() have some overlapping logic
#   specifically the loyalty aggregation — could be extracted into a helper
#   but the overlap is small enough that it wasn't worth the abstraction yet
#

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional  # was used for type hints, stripped most of them out
import json

DATA_DIR = "./data"

DATA_FILES = {
    "weekly_sales": "01_Weekly_Sales_Report.xlsx",
    "offer_impact": "02_Offer_Impact_Report.xlsx",
    "loyalty": "03_Loyalty_Report.xlsx",
    "sku_performance": "04_SKU_Performance_Report.xlsx",
}

_cache = {}  # cache per session — fine for single user, would use Redis in prod

def _pct(num, denom, decimals=1):
    # tiny helper — wrote this after typing round(x/y*100, 1) for the 10th time
    if not denom or denom == 0:
        return 0.0
    return round(num / denom * 100, decimals)


def load_df(source):
    if source not in _cache:
        path = Path(DATA_DIR) / DATA_FILES[source]
        df = pd.read_excel(path)
        df.columns = df.columns.str.strip()
        _cache[source] = df
    return _cache[source].copy()


def get_latest_week(df):
    weeks = sorted(df['Week'].unique())
    return weeks[-1]


def get_prior_week(df, week):
    weeks = sorted(df['Week'].unique())
    idx = weeks.index(week) if week in weeks else -1
    return weeks[idx - 1] if idx > 0 else None


def get_lyly_week(df, week):
    # same week last year — all data is FY25 so LYLY comes from the column directly
    # this function is here for future use but not actually called anywhere yet
    weeks = sorted(df['Week'].unique())
    return None


def analyse_query(question, api_key):
    # classify the question into structured params before hitting any data
    # tried doing this with keyword matching first — too brittle, LLM is cleaner
    from langchain_openai import ChatOpenAI
    import re

    llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=api_key)

    # This would be read from sales file with unique names to keep it updated
    # Currently new store addition would not be included unless the code is updated with new store names
    # Category names & weeks will also be read from sales file to keep it updated
    # The issue with reading from a seperate config file will be another maintenance overhead
    #
    # spent way too long debugging why "chain total by category" was routing wrong —
    # turns out the LLM was extracting "category" as a literal category name
    # had to add an explicit rule: if question says "by category" without naming one,
    # set category=null. obvious in hindsight, not obvious at 1am
    
    stores = [
        "Mumbai_Thane", "Mumbai_Andheri", "Delhi_VasantKunj", "Delhi_Saket",
        "Bangalore_Koramangala", "Bangalore_Whitefield", "Pune_Kothrud", "Pune_Wakad",
        "Chennai_AnnaNagar", "Hyderabad_Banjara", "Kolkata_SaltLake", "Ahmedabad_SG"
    ]
    categories = [
        "Men Formal", "Men Casual", "Ladies Western", "Ladies Ethnic",
        "Kids", "Men Footwear", "Ladies Footwear", "Sportswear"
    ]

    prompt = f"""You are a retail query analyser. Extract structured parameters from this question.

Question: "{question}"

Available stores: {stores}
Available categories: {categories}
Available weeks: W01_FY25 to W13_FY25 (W13_FY25 is latest/most recent)

Rules:
1. engine: use "pandas" ONLY for pure aggregation questions that need the complete dataset —
   ranking all stores, chain totals, all-store comparisons, top/bottom N across full chain.
   Use "hybrid" for diagnostic questions about a specific store — "why" questions, "what should I do" questions that need both exact metrics AND contextual reasoning.
   Use "rag" for everything else — specific store performance, category analysis,
   brand questions, loyalty analysis, offer insights, contextual questions,
   "why" questions, recommendation questions, "how to improve" questions,
   and any question that needs qualitative intelligence not just a number.
2. source: weekly_sales (store revenue/achievement/bills/footfall), loyalty (loyalty bills/customers/penetration), offer_impact (offers/bill uplift/promotions), sku_performance (SKU stock/brand/reorder/sell-through)
3. category: extract exact category name if mentioned (must match available categories list exactly), else null. IMPORTANT: if question says "by category" or "all categories" without naming a specific one, set category=null not "category"
4. store: extract exact store name if mentioned (must match available stores list), "all" if question implies all stores or no store specified, null if not applicable
5. week: "latest" if no week specified or "this week" or "last week", exact week code if specified (e.g. "W04_FY25"), null if not applicable
6. comparison: "wow_yoy" if asking for WoW AND YoY, "wow_only" if just WoW, "single" if just one week, null if not applicable
7. aggregation: "all_stores" if comparing all stores, "brand" if asking about brands, "sku" if asking about specific SKUs, "category" if category level, "threshold" if filtering by a performance threshold (e.g. below 90%), "top_bottom" if ranking stores and showing top N and bottom N, "trends" if asking for multi-week growth trends across stores/categories/loyalty, null if not applicable
   Also extract: top_n = number if mentioned (e.g. "top 3 and bottom 3" → top_n=3), else default 3
8. brand: extract brand name if mentioned, else null
9. threshold: numeric value if question mentions a % threshold (e.g. "below 90%" → 90, "above 95%" → 95), else null
10. threshold_direction: "below" or "above" if threshold present, else null

ROUTING EXAMPLES:
"Give me all stores revenue ranked by achievement" → pandas (full chain ranking)
"Give me Ladies Western performance store-wise with growth and achievement" → pandas (category + all stores ranking)
"Give me [category] performance store-wise" → pandas (any category store-wise question)
"Show me all category performance for [store] this week" → pandas, aggregation=all_stores, store=[store]
"Which categories in [store] grew and which declined this week?" → pandas, aggregation=all_stores, store=[store]
"What is the conversion rate trend for [store]?" → pandas, aggregation=all_stores, store=[store]
"What is the chain total for Ladies Western?" → pandas (aggregation across all stores)
"What is chain total revenue, target and achievement this week by category?" → pandas, category=null, store=all, aggregation=category
"Chain total by category" → pandas, category=null, store=all, aggregation=category
"Show me growth trends for all stores, categories and loyalty over last 3 weeks" → pandas, aggregation=trends
"Which 3 stores are below target?" → pandas (ranking needs full dataset)
"Which stores are below 90% achievement this week?" → pandas, aggregation=threshold, threshold=90, threshold_direction=below
"Rank all stores by achievement — top 3 and bottom 3" → pandas, aggregation=top_bottom, top_n=3
"Which are the top N and bottom N stores this week?" → pandas, aggregation=top_bottom, top_n=N
"How is Bangalore_Koramangala performing in Men Formal?" → rag (specific store, contextual)
"Why is Delhi_Saket underperforming?" → hybrid (why question needs pandas scorecard + RAG diagnosis)
"Why is conversion dropping in [store]?" → hybrid (trend from pandas + diagnosis from RAG)
"Why is [store] underperforming and what should I do?" → hybrid
"What should I do to improve Ladies Western next week?" → rag (recommendation)
"How many loyalty customers shopped this week?" → rag (loyalty contextual)
"Which offers worked best and why?" → rag (qualitative offer analysis)
"Which offer strategy is working this week and where are we wasting margin?" → pandas, source=offer_impact, store=all
"What is the loyalty health of the chain?" → pandas, source=loyalty, store=all, aggregation=all_stores
"Where is basket premium strong and where is it weak?" → pandas, source=loyalty, store=all
"Which brands are growing in Sportswear?" → rag (brand intelligence, contextual)
"What actions should the store manager take?" → rag (recommendation)

Return ONLY valid JSON, no explanation:
{{
    "engine": "pandas" or "rag" or "hybrid",
    "source": one of the four sources,
    "category": category name or null,
    "store": store name or "all" or null,
    "week": "latest" or week code or null,
    "comparison": "wow_yoy" or "wow_only" or "single" or null,
    "aggregation": "all_stores" or "brand" or "sku" or "category" or "threshold" or "top_bottom" or null,
    "top_n": number or null,
    "brand": brand name or null,
    "threshold": numeric value or null,
    "threshold_direction": "below" or "above" or null
}}"""

    try:
        response = llm.invoke(prompt)
        text = response.content.strip()
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        print(f"Query analyser error: {e}")

    # fallback — if something breaks just send to RAG
    return {
        "engine": "rag",
        "source": "weekly_sales",
        "category": None,
        "store": "all",
        "week": "latest",
        "comparison": "single",
        "aggregation": "all_stores",
        "brand": None
    }


def get_weekly_sales_summary(category=None, store=None, week="latest", comparison="wow_yoy"):
    df = load_df("weekly_sales")

    if week == "latest" or week is None:
        target_week = get_latest_week(df)
    else:
        target_week = week

    prior_week = get_prior_week(df, target_week)

    mask = pd.Series([True] * len(df))
    if category:
        mask &= df['Category'].str.lower() == category.lower()
    if store and store != "all":
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    week_mask = df['Week'] == target_week
    if not week_mask.any():
        week_mask = df['Week'].str.startswith(target_week.split('_')[0])
    current = df[mask & week_mask].copy()

    if current.empty:
        return f"No data found for the specified filters (category={category}, store={store}, week={target_week})."

    lines = []
    lines.append(f"DATA SOURCE: Weekly Sales Excel — {target_week}")
    lines.append("")

    # when no category and no specific store — show category-level chain totals
    if not category and (not store or store == "all"):
        lines.append("CHAIN PERFORMANCE BY CATEGORY:")
        cat_agg = current.groupby('Category').agg(
            Target=('Target_INR_L', 'sum'),
            Actual=('Actual_INR_L', 'sum'),
            Bills=('Bills_Count', 'sum'),
        ).reset_index()
        cat_agg['Achievement_%'] = (cat_agg['Actual'] / cat_agg['Target'] * 100).round(1)
        cat_agg = cat_agg.sort_values('Achievement_%', ascending=False)
        for _, row in cat_agg.iterrows():
            ach_flag = "✅ ABOVE" if row['Achievement_%'] >= 100 else "⚠️ BELOW"
            lines.append(f"\n{row['Category']}:")
            lines.append(f"  Target: INR {round(row['Target'],2)}L | Actual: INR {round(row['Actual'],2)}L | Achievement: {row['Achievement_%']}% {ach_flag}")
            lines.append(f"  Total Bills: {int(row['Bills'])}")
        chain_target = cat_agg['Target'].sum()
        chain_actual = cat_agg['Actual'].sum()
        chain_ach = round(chain_actual / chain_target * 100, 1) if chain_target > 0 else 0
        lines.append(f"\nCHAIN TOTAL (All Categories):")
        lines.append(f"  Target: INR {round(chain_target,2)}L | Actual: INR {round(chain_actual,2)}L | Achievement: {chain_ach}%")
        lines.append(f"  Total Bills: {int(cat_agg['Bills'].sum())}")
        return "\n".join(lines)

    # specific category or store — show store-wise detail
    if category:
        lines.append(f"Category: {category}")
    lines.append(f"Stores in report: {len(current)}")
    lines.append("")

    try:
        current['_ach'] = pd.to_numeric(current['Actual_INR_L'], errors='coerce') / pd.to_numeric(current['Target_INR_L'], errors='coerce') * 100
        current = current.sort_values('_ach', ascending=False)
    except:
        pass

    lines.append("STORE-WISE PERFORMANCE:")
    for _, row in current.iterrows():
        try:
            actual = float(row['Actual_INR_L'])
            target = float(row['Target_INR_L'])
            ach = round(actual / target * 100, 1) if target > 0 else 0
            ach_flag = "✅ ABOVE" if ach >= 100 else "⚠️ BELOW"
        except:
            actual = row['Actual_INR_L']; target = row['Target_INR_L']; ach = "N/A"; ach_flag = ""

        try:
            lw = float(row['LW_INR_L'])
            wow = round((float(actual) / lw - 1) * 100, 1) if lw > 0 else 0
            wow_str = f"+{wow}%" if wow >= 0 else f"{wow}%"
        except:
            wow_str = "N/A"

        try:
            lyly = float(row['LYLY_INR_L'])
            yoy = round((float(actual) / lyly - 1) * 100, 1) if lyly > 0 else 0
            yoy_str = f"+{yoy}%" if yoy >= 0 else f"{yoy}%"
        except:
            yoy_str = "N/A"

        lines.append(f"\n{row['Store']} ({target_week}):")
        lines.append(f"  Revenue: INR {actual}L | Target: INR {target}L | Achievement: {ach}% {ach_flag}")
        lines.append(f"  WoW Growth: {wow_str} | YoY Growth: {yoy_str}")
        try:
            conv = float(row['Conversion_%'])
            # fixed files store as raw number (23.4 = 23.4%) — display directly
            # detect decimal form (0.234) and multiply — safe threshold at 1
            conv_display = round(conv * 100, 1) if conv < 1 else round(conv, 1)
        except:
            conv_display = row['Conversion_%']
        lines.append(f"  Bills: {row['Bills_Count']} | Footfall: {row['Footfall']} | Conversion: {conv_display}% | ASP: INR {row['ASP_INR']}")

    try:
        total_actual = current['Actual_INR_L'].astype(float).sum()
        total_target = current['Target_INR_L'].astype(float).sum()
        total_ach = round(total_actual / total_target * 100, 1) if total_target > 0 else 0
        total_bills = current['Bills_Count'].astype(float).sum()
        lines.append(f"\nCHAIN TOTAL ({category or 'All Categories'}):")
        lines.append(f"  Revenue: INR {round(total_actual,2)}L | Target: INR {round(total_target,2)}L | Achievement: {total_ach}%")
        lines.append(f"  Total Bills: {int(total_bills)}")
    except:
        pass

    return "\n".join(lines)


def get_loyalty_summary(category=None, store=None, week="latest"):
    # loyalty file has brand-level rows — need to aggregate to store level
    df = load_df("loyalty")

    if week == "latest" or week is None:
        target_week = get_latest_week(df)
    else:
        target_week = week

    mask = pd.Series([True] * len(df))
    if category:
        mask &= df['Category'].str.lower() == category.lower()
    if store and store != "all":
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    filtered = df[mask & (df['Week'] == target_week)].copy()

    if filtered.empty:
        return f"No loyalty data found for category={category}, store={store}, week={target_week}."

    agg = filtered.groupby('Store').agg(
        Total_Bills=('Total_Bills', 'sum'),
        Loyalty_Bills=('Loyalty_Bills', 'sum'),
        Loyalty_Revenue=('Loyalty_Revenue_L', 'sum'),
        Total_Revenue=('Total_Revenue_L', 'sum'),
        New_Signups=('New_Loyalty_Signups', 'sum'),
        Reactivations=('Lapsed_Members_Reactivated', 'sum'),
        Points_Issued=('Points_Issued', 'sum'),
        Points_Redeemed=('Points_Redeemed', 'sum'),
    ).reset_index()

    agg['Loyalty_Penetration'] = (agg['Loyalty_Bills'] / agg['Total_Bills'] * 100).round(1)
    agg = agg.sort_values('Loyalty_Penetration', ascending=False)

    lines = []
    lines.append(f"DATA SOURCE: Loyalty Excel — {target_week}")
    if category:
        lines.append(f"Category: {category}")
    lines.append(f"Stores in report: {len(agg)}")
    lines.append("")
    lines.append("LOYALTY PERFORMANCE BY STORE:")

    for _, row in agg.iterrows():
        lines.append(f"\n{row['Store']}:")
        lines.append(f"  Loyalty Bills: {int(row['Loyalty_Bills'])} of {int(row['Total_Bills'])} total ({row['Loyalty_Penetration']}% penetration)")
        lines.append(f"  Loyalty Revenue: INR {round(row['Loyalty_Revenue'],2)}L of INR {round(row['Total_Revenue'],2)}L total")
        lines.append(f"  New Signups: {int(row['New_Signups'])} | Reactivations: {int(row['Reactivations'])}")
        lines.append(f"  Points Issued: {int(row['Points_Issued'])} | Redeemed: {int(row['Points_Redeemed'])}")

    chain_loy = agg['Loyalty_Bills'].sum()
    chain_total = agg['Total_Bills'].sum()
    chain_pct = round(chain_loy / chain_total * 100, 1) if chain_total > 0 else 0
    lines.append(f"\nCHAIN LOYALTY TOTAL:")
    lines.append(f"  {int(chain_loy)} loyalty bills of {int(chain_total)} total ({chain_pct}% chain penetration)")
    lines.append(f"  New signups: {int(agg['New_Signups'].sum())} | Reactivations: {int(agg['Reactivations'].sum())}")

    return "\n".join(lines)


def get_brand_summary(category=None, store=None, week="latest"):
    df = load_df("sku_performance")

    if week == "latest" or week is None:
        target_week = get_latest_week(df)
    else:
        target_week = week

    prior_week = get_prior_week(df, target_week)

    mask = pd.Series([True] * len(df))
    if category:
        mask &= df['Category'].str.lower() == category.lower()
    if store and store != "all":
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    week_mask = df['Week'] == target_week
    if not week_mask.any():
        week_mask = df['Week'].str.startswith(target_week.split('_')[0])
    current = df[mask & week_mask].copy()
    prior_df = df[mask & (df['Week'] == prior_week)].copy() if prior_week else pd.DataFrame()

    if current.empty:
        return f"No SKU data found for category={category}, store={store}, week={target_week}."

    brand_cur = current.groupby('Brand').agg(
        Units_Sold=('Units_Sold', 'sum'),
        Revenue_INR=('Revenue_INR', 'sum'),
        Avg_Sell_Through=('Sell_Through_%', 'mean'),
        SKU_Count=('SKU_Code', 'nunique'),
    ).reset_index()
    brand_cur['Revenue_L'] = (brand_cur['Revenue_INR'] / 100000).round(2)
    brand_cur['Avg_Sell_Through'] = (brand_cur['Avg_Sell_Through'] * 100).round(1)

    if not prior_df.empty:
        brand_prior = prior_df.groupby('Brand').agg(
            Units_Prior=('Units_Sold', 'sum'),
        ).reset_index()
        brand_cur = brand_cur.merge(brand_prior, on='Brand', how='left')
        brand_cur['WoW_Units'] = ((brand_cur['Units_Sold'] / brand_cur['Units_Prior'] - 1) * 100).round(1)
    else:
        brand_cur['WoW_Units'] = None

    # tried sorting by revenue here but units_sold gives better brand story
    # revenue inflates brands with high MRP even if they move few units
    brand_cur = brand_cur.sort_values('Units_Sold', ascending=False)

    lines = []
    lines.append(f"DATA SOURCE: SKU Performance Excel — {target_week}")
    if category:
        lines.append(f"Category: {category}")
    lines.append(f"Brands in report: {len(brand_cur)}")
    lines.append("")
    lines.append("BRAND PERFORMANCE (ranked by units sold):")

    for _, row in brand_cur.iterrows():
        wow_str = ""
        if pd.notna(row.get('WoW_Units')):
            w = row['WoW_Units']
            wow_str = f" | WoW: +{w}%" if w >= 0 else f" | WoW: {w}%"
            trend = "📈 GROWING" if w > 0 else "📉 DECLINING"
            wow_str += f" ({trend})"
        lines.append(f"\n{row['Brand']}:")
        lines.append(f"  Units Sold: {int(row['Units_Sold'])} | Revenue: INR {row['Revenue_L']}L{wow_str}")
        lines.append(f"  Avg Sell-Through: {row['Avg_Sell_Through']}% | SKUs tracked: {int(row['SKU_Count'])}")

    return "\n".join(lines)


def get_offer_summary(category=None, store=None, week="latest"):
    df = load_df("offer_impact")

    # default to latest week for offer summary
    if week == "latest" or week is None:
        target_week = df['Run_Week'].max() if 'Run_Week' in df.columns else None
    else:
        target_week = week

    mask = pd.Series([True] * len(df))
    if target_week:
        mask &= df['Run_Week'] == target_week
    if category and category.lower() != "all":
        mask &= (df['Category'].str.lower() == category.lower()) | (df['Category'] == 'All')
    if store and store != "all":
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    filtered = df[mask].copy()

    if filtered.empty:
        return f"No offer data found for category={category}, store={store}."

    filtered['Bill_Uplift_Pct'] = ((filtered['Bills_With_Offer'] / filtered['Bills_Without_Offer_Baseline'] - 1) * 100).round(1)
    filtered['Rev_Uplift_Pct'] = ((filtered['Revenue_With_Offer_L'] / filtered['Revenue_Baseline_L'] - 1) * 100).round(1)
    filtered = filtered.sort_values('Bill_Uplift_Pct', ascending=False)

    lines = []
    lines.append(f"DATA SOURCE: Offer Impact Excel")
    if category:
        lines.append(f"Category filter: {category}")
    lines.append(f"Offers in report: {len(filtered)}")
    lines.append("")
    lines.append("OFFER PERFORMANCE (ranked by bill uplift):")

    for _, row in filtered.head(10).iterrows():
        margin_impact = float(row['Margin_With_Offer_%']) - float(row['Margin_Without_Offer_%'])
        margin_str = f"+{margin_impact:.1f}pp" if margin_impact >= 0 else f"{margin_impact:.1f}pp"
        lines.append(f"\n{row['Offer_Name']} ({row['Offer_Type']}) — {row['Store']}, {row['Run_Week']}:")
        lines.append(f"  Bills: {row['Bills_With_Offer']} vs baseline {row['Bills_Without_Offer_Baseline']} (+{row['Bill_Uplift_Pct']}% uplift)")
        lines.append(f"  Revenue: INR {row['Revenue_With_Offer_L']}L vs baseline INR {row['Revenue_Baseline_L']}L (+{row['Rev_Uplift_Pct']}%)")
        lines.append(f"  Loyalty bills in offer: {row['Loyalty_Bills_In_Offer']} | New customers: {row['New_Customer_Bills']}")
        lines.append(f"  Margin impact: {margin_str} | Effectiveness: {row['Offer_Effectiveness']}")

    return "\n".join(lines)


def get_sku_critical_stock(category=None, store=None, week="latest"):
    # Stock_Status column had Excel formula values that didnt evaluate properly
    # recalculating from Days_Cover directly — more reliable
    df = load_df("sku_performance")

    if week == "latest" or week is None:
        target_week = get_latest_week(df)
    else:
        target_week = week

    mask = df['Week'] == target_week
    if category:
        mask &= df['Category'].str.lower() == category.lower()
    if store and store != "all":
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    filtered = df[mask].copy()

    # OOS = 0 units, Critical = 1-7 days, Low = 8-14 days
    filtered['_status'] = filtered.apply(lambda r:
        'OOS' if float(r['Stock_On_Hand']) == 0
        else 'Critical' if float(r['Days_Cover']) <= 7
        else 'Low' if float(r['Days_Cover']) <= 14
        else 'OK', axis=1)

    critical = filtered[filtered['_status'].isin(['OOS', 'Critical', 'Low'])].copy()
    critical = critical.sort_values('Days_Cover')

    if critical.empty:
        return f"No critical/low stock SKUs found in {target_week}. All SKUs have >14 days cover."

    lines = []
    lines.append(f"DATA SOURCE: SKU Performance Excel — {target_week}")
    lines.append(f"Critical/OOS SKUs found: {len(critical)}")
    lines.append("")
    lines.append("CRITICAL STOCK SKUs (sorted by days cover, lowest first):")

    for _, row in critical.iterrows():
        lines.append(f"\n{row['SKU_Code']} — {row['Style_Name']} ({row['Brand']}, {row['Category']}):")
        lines.append(f"  Store: {row['Store']} | Status: {row.get('_status', row['Stock_Status'])}")
        lines.append(f"  Stock on Hand: {row['Stock_On_Hand']} units | Days Cover: {row['Days_Cover']} days")
        try:
            st_val = float(row['Sell_Through_%'])
            st_display = round(st_val * 100, 1) if st_val < 2 else round(st_val, 1)
        except:
            st_display = row['Sell_Through_%']
        try:
            wow_val = float(row['WoW_Units_Growth_%'])
            wow_display = round(wow_val * 100, 1) if abs(wow_val) < 2 else round(wow_val, 1)
            wow_str = f"+{wow_display}%" if wow_display >= 0 else f"{wow_display}%"
        except:
            wow_str = "N/A"
        # OOS and Critical always need urgent reorder regardless of reorder flag calculation
        status = row.get('_status', row.get('Stock_Status', 'OK'))
        reorder_urgency = "URGENT — YES" if status in ['OOS', 'Critical'] else row['Reorder_Flag']
        lines.append(f"  Units Sold this week: {row['Units_Sold']} | Sell-through: {st_display}% | WoW: {wow_str}")
        lines.append(f"  Reorder needed: {reorder_urgency} (reorder level: {row['Reorder_Level']} units) | MRP: INR {row['MRP_INR']}")
        lines.append(f"  Customers also buy: {row['Basket_Affinity_1']} and {row['Basket_Affinity_2']}")

    return "\n".join(lines)



# old version of store summary — returned a flat dict, LLM formatting was inconsistent
# replaced with get_store_scorecard which builds the text directly
# keeping this in case we need the dict format for something else later
#
# def _store_summary_dict(store, week):
#     df = load_df("weekly_sales")
#     rows = df[(df['Store'] == store) & (df['Week'] == week)]
#     return {
#         'store': store, 'week': week,
#         'revenue': rows['Actual_INR_L'].sum(),
#         'target': rows['Target_INR_L'].sum(),
#         'bills': rows['Bills_Count'].sum(),
#     }

def get_store_scorecard(store, weeks=None):
    # pulls all categories for a specific store across recent weeks
    # used for store manager queries — need complete picture not partial RAG retrieval
    df_sales = load_df("weekly_sales")
    df_loyalty = load_df("loyalty")

    if weeks is None:
        latest = get_latest_week(df_sales)
        all_weeks = sorted(df_sales['Week'].unique())
        idx = all_weeks.index(latest) if latest in all_weeks else -1
        weeks = all_weeks[max(0, idx-2):idx+1]  # W13, W12, W11

    store_sales = df_sales[df_sales['Store'].str.lower() == store.lower()].copy()
    store_loyalty = df_loyalty[df_loyalty['Store'].str.lower() == store.lower()].copy()

    if store_sales.empty:
        return f"No data found for store: {store}"

    # recalculate derived columns
    store_sales['Achievement_%'] = (store_sales['Actual_INR_L'] / store_sales['Target_INR_L'] * 100).round(1)
    store_sales['WoW_Growth_%'] = ((store_sales['Actual_INR_L'] / store_sales['LW_INR_L'] - 1) * 100).round(1)
    store_sales['YoY_Growth_%'] = ((store_sales['Actual_INR_L'] / store_sales['LYLY_INR_L'] - 1) * 100).round(1)
    store_sales['Conversion_display'] = (store_sales['Conversion_%'] * 100).round(1)

    # loyalty derived
    store_loyalty['Loyalty_Penetration_%'] = (store_loyalty['Loyalty_Bills'] / store_loyalty['Total_Bills'] * 100).round(1)

    lines = []
    lines.append(f"STORE SCORECARD: {store}")
    lines.append(f"Weeks covered: {', '.join(reversed(weeks))}")
    lines.append("")

    for week in reversed(weeks):
        week_data = store_sales[store_sales['Week'] == week]
        if week_data.empty:
            continue

        lines.append(f"=== {week} ===")

        # store total for this week
        total_actual = week_data['Actual_INR_L'].sum().round(2)
        total_target = week_data['Target_INR_L'].sum().round(2)
        total_ach = round(total_actual / total_target * 100, 1) if total_target > 0 else 0
        total_bills = int(week_data['Bills_Count'].sum())
        total_footfall = int(week_data['Footfall'].sum())
        avg_conversion = week_data['Conversion_display'].mean().round(1)
        avg_upt = week_data['UPT'].mean().round(2)
        avg_asp = int(week_data['ASP_INR'].mean().round(0))

        lines.append(f"Store Total: Revenue INR {total_actual}L | Target INR {total_target}L | Achievement {total_ach}%")
        lines.append(f"Bills: {total_bills} | Footfall: {total_footfall} | Conversion: {avg_conversion}% | UPT: {avg_upt} | ASP: INR {avg_asp}")
        lines.append("")
        lines.append("CATEGORY PERFORMANCE (sorted by achievement):")

        for _, row in week_data.sort_values('Achievement_%', ascending=False).iterrows():
            wow_str = f"+{row['WoW_Growth_%']}%" if row['WoW_Growth_%'] >= 0 else f"{row['WoW_Growth_%']}%"
            yoy_str = f"+{row['YoY_Growth_%']}%" if row['YoY_Growth_%'] >= 0 else f"{row['YoY_Growth_%']}%"
            conv = round(row['Conversion_%'] * 100, 1)
            ach_flag = "ABOVE TARGET" if row['Achievement_%'] >= 100 else "BELOW TARGET"
            lines.append(f"  {row['Category']}: Revenue INR {row['Actual_INR_L']}L | Target INR {row['Target_INR_L']}L | Ach {row['Achievement_%']}% ({ach_flag}) | WoW {wow_str} | YoY {yoy_str} | Bills {int(row['Bills_Count'])} | Footfall {int(row['Footfall'])} | Conversion {conv}%")

        lines.append("")
        lines.append("LOYALTY BY CATEGORY:")

        week_loyalty = store_loyalty[store_loyalty['Week'] == week]
        if not week_loyalty.empty:
            # group loyalty by category
            loy_cat = week_loyalty.groupby('Category').agg(
                Loyalty_Bills=('Loyalty_Bills', 'sum'),
                Total_Bills=('Total_Bills', 'sum'),
                Loyalty_Revenue_L=('Loyalty_Revenue_L', 'sum'),
                Avg_Basket_Loyalty=('Avg_Basket_Loyalty_INR', 'mean'),
                Avg_Basket_NonLoyalty=('Avg_Basket_NonLoyalty_INR', 'mean'),
            ).reset_index()
            loy_cat['Penetration_%'] = (loy_cat['Loyalty_Bills'] / loy_cat['Total_Bills'] * 100).round(1)
            loy_cat['Basket_Premium_%'] = ((loy_cat['Avg_Basket_Loyalty'] / loy_cat['Avg_Basket_NonLoyalty'] - 1) * 100).round(1)
            loy_cat = loy_cat.sort_values('Penetration_%', ascending=False)
            for _, lrow in loy_cat.iterrows():
                lines.append(f"  {lrow['Category']}: Loyalty bills {int(lrow['Loyalty_Bills'])} ({lrow['Penetration_%']}% penetration) | Revenue INR {round(lrow['Loyalty_Revenue_L'],2)}L | Basket premium {lrow['Basket_Premium_%']}%")
        else:
            lines.append("  No loyalty data available for this week.")

        lines.append("")

    return "\n".join(lines)



def get_underperforming_stores(threshold=90, direction="below", week="latest"):
    # returns store+category combos that breach the achievement threshold
    # used for "which stores are below X%" queries — needs full dataset not RAG
    # first version of this grouped by store not by category — output was confusing
    # because the same store appeared 6 times. regrouped by category, much cleaner
    df_sales = load_df("weekly_sales")
    df_loyalty = load_df("loyalty")

    if week == "latest" or week is None:
        target_week = get_latest_week(df_sales)
    else:
        target_week = week

    df_w = df_sales[df_sales['Week'] == target_week].copy()
    df_w['Achievement_%'] = (df_w['Actual_INR_L'] / df_w['Target_INR_L'] * 100).round(1)
    df_w['WoW_Growth_%'] = ((df_w['Actual_INR_L'] / df_w['LW_INR_L'] - 1) * 100).round(1)

    if direction == "below":
        filtered = df_w[df_w['Achievement_%'] < threshold].copy()
    else:
        filtered = df_w[df_w['Achievement_%'] > threshold].copy()

    if filtered.empty:
        return f"No stores found {'below' if direction == 'below' else 'above'} {threshold}% achievement in {target_week}."

    filtered = filtered.sort_values(['Category', 'Achievement_%'], ascending=[True, direction == "below"])

    # get loyalty for same store+category+week combos
    df_loy = df_loyalty[df_loyalty['Week'] == target_week].copy()
    df_loy['Loyalty_Penetration_%'] = (df_loy['Loyalty_Bills'] / df_loy['Total_Bills'] * 100).round(1)

    lines = []
    lines.append(f"DATA SOURCE: Weekly Sales + Loyalty — {target_week}")
    lines.append(f"Stores {'below' if direction == 'below' else 'above'} {threshold}% achievement: {len(filtered)} store-category combinations")
    lines.append("")

    current_cat = None
    for _, row in filtered.iterrows():
        if row['Category'] != current_cat:
            current_cat = row['Category']
            lines.append(f"\n{current_cat}:")

        wow_str = f"+{row['WoW_Growth_%']}%" if row['WoW_Growth_%'] >= 0 else f"{row['WoW_Growth_%']}%"
        lines.append(f"  {row['Store']}: Revenue INR {row['Actual_INR_L']}L | Target INR {row['Target_INR_L']}L | Achievement {row['Achievement_%']}% | WoW {wow_str} | Bills {int(row['Bills_Count'])}")

        # loyalty for this store+category
        loy_row = df_loy[(df_loy['Store'] == row['Store']) & (df_loy['Category'] == row['Category'])]
        if not loy_row.empty:
            loy = loy_row.iloc[0]
            loy_pen = round(loy['Loyalty_Bills'] / loy['Total_Bills'] * 100, 1) if loy['Total_Bills'] > 0 else 0
            lines.append(f"    Loyalty: {int(loy['Loyalty_Bills'])} bills ({loy_pen}% penetration) | Revenue INR {loy['Loyalty_Revenue_L']}L")

    return "\n".join(lines)



def get_store_ranking(top_n=3, week="latest"):
    # aggregates all categories per store to get store-level totals
    # used for CEO top/bottom N queries — exception management view
    df_sales = load_df("weekly_sales")
    df_loyalty = load_df("loyalty")
    df_offer = load_df("offer_impact")

    if week == "latest" or week is None:
        target_week = get_latest_week(df_sales)
    else:
        target_week = week

    prior_week = get_prior_week(df_sales, target_week)

    df_w = df_sales[df_sales['Week'] == target_week].copy()

    # aggregate to store level
    store_cur = df_w.groupby('Store').agg(
        Actual_INR_L=('Actual_INR_L', 'sum'),
        Target_INR_L=('Target_INR_L', 'sum'),
        LW_INR_L=('LW_INR_L', 'sum'),
        LYLY_INR_L=('LYLY_INR_L', 'sum'),
        Bills_Count=('Bills_Count', 'sum'),
        Footfall=('Footfall', 'sum'),
        Units_Sold=('Units_Sold', 'sum'),
    ).reset_index()

    store_cur['Achievement_%'] = (store_cur['Actual_INR_L'] / store_cur['Target_INR_L'] * 100).round(1)
    store_cur['WoW_%'] = ((store_cur['Actual_INR_L'] / store_cur['LW_INR_L'] - 1) * 100).round(1)
    store_cur['YoY_%'] = ((store_cur['Actual_INR_L'] / store_cur['LYLY_INR_L'] - 1) * 100).round(1)
    store_cur['Conversion_%'] = (store_cur['Bills_Count'] / store_cur['Footfall'] * 100).round(1)
    store_cur = store_cur.sort_values('Achievement_%', ascending=False)

    top_stores = store_cur.head(top_n)
    bottom_stores = store_cur.tail(top_n).sort_values('Achievement_%')

    # loyalty aggregated to store level
    df_loy_w = df_loyalty[df_loyalty['Week'] == target_week].copy()
    store_loyalty = df_loy_w.groupby('Store').agg(
        Loyalty_Bills=('Loyalty_Bills', 'sum'),
        Total_Bills=('Total_Bills', 'sum'),
        Loyalty_Revenue_L=('Loyalty_Revenue_L', 'sum'),
        Avg_Basket_Loyalty=('Avg_Basket_Loyalty_INR', 'mean'),
        Avg_Basket_NonLoyalty=('Avg_Basket_NonLoyalty_INR', 'mean'),
    ).reset_index()
    store_loyalty['Penetration_%'] = (store_loyalty['Loyalty_Bills'] / store_loyalty['Total_Bills'] * 100).round(1)
    store_loyalty['Basket_Premium_%'] = ((store_loyalty['Avg_Basket_Loyalty'] / store_loyalty['Avg_Basket_NonLoyalty'] - 1) * 100).round(1)
    store_loyalty = store_loyalty.sort_values('Penetration_%', ascending=False)

    # offer data for the week
    df_offer_w = df_offer[df_offer['Run_Week'] == target_week].copy() if 'Run_Week' in df_offer.columns else pd.DataFrame()

    lines = []
    lines.append(f"DATA SOURCE: Weekly Sales + Loyalty + Offer — {target_week}")
    lines.append(f"Chain total: {len(store_cur)} stores | Total revenue INR {store_cur['Actual_INR_L'].sum().round(2)}L | Total target INR {store_cur['Target_INR_L'].sum().round(2)}L")
    lines.append("")

    def store_row(row):
        wow = f"+{row['WoW_%']}%" if row['WoW_%'] >= 0 else f"{row['WoW_%']}%"
        yoy = f"+{row['YoY_%']}%" if row['YoY_%'] >= 0 else f"{row['YoY_%']}%"
        loy = store_loyalty[store_loyalty['Store'] == row['Store']]
        loy_str = ""
        if not loy.empty:
            l = loy.iloc[0]
            loy_str = f" | Loyalty: {l['Penetration_%']}% penetration | Loyalty revenue INR {round(l['Loyalty_Revenue_L'],2)}L | Loyalty bills {int(l['Loyalty_Bills'])}"
        offer_str = ""
        if not df_offer_w.empty:
            store_offers = df_offer_w[df_offer_w['Store'] == row['Store']]
            if not store_offers.empty:
                offer_names = ", ".join(store_offers['Offer_Name'].unique())
                offer_str = f" | Active offers: {offer_names}"
        lines.append(f"  {row['Store']}: Revenue INR {row['Actual_INR_L']}L | Target INR {row['Target_INR_L']}L | Achievement {row['Achievement_%']}% | WoW {wow} | YoY {yoy} | Bills {int(row['Bills_Count'])} | Footfall {int(row['Footfall'])} | Conversion {row['Conversion_%']}%{loy_str}{offer_str}")

    lines.append(f"TOP {top_n} STORES BY ACHIEVEMENT:")
    for _, row in top_stores.iterrows():
        store_row(row)

    lines.append("")
    lines.append(f"BOTTOM {top_n} STORES BY ACHIEVEMENT:")
    for _, row in bottom_stores.iterrows():
        store_row(row)

    lines.append("")
    lines.append("LOYALTY RANKING — TOP 3 AND BOTTOM 3 BY PENETRATION:")
    loy_top = store_loyalty.head(3)
    loy_bot = store_loyalty.tail(3).sort_values('Penetration_%')
    lines.append("Top 3 by loyalty penetration:")
    for _, row in loy_top.iterrows():
        lines.append(f"  {row['Store']}: Penetration {row['Penetration_%']}% | Revenue INR {round(row['Loyalty_Revenue_L'],2)}L | Bills {int(row['Loyalty_Bills'])} | Basket premium {row['Basket_Premium_%']}%")
    lines.append("Bottom 3 by loyalty penetration:")
    for _, row in loy_bot.iterrows():
        lines.append(f"  {row['Store']}: Penetration {row['Penetration_%']}% | Revenue INR {round(row['Loyalty_Revenue_L'],2)}L | Bills {int(row['Loyalty_Bills'])} | Basket premium {row['Basket_Premium_%']}%")

    return "\n".join(lines)



def get_growth_trends(weeks=None):
    # pulls 3-week trend for all stores, all categories, and loyalty
    # CEO query — full chain pulse in one view
    df_sales = load_df("weekly_sales")
    df_loyalty = load_df("loyalty")

    if weeks is None:
        latest = get_latest_week(df_sales)
        all_weeks = sorted(df_sales['Week'].unique())
        idx = all_weeks.index(latest) if latest in all_weeks else -1
        weeks = all_weeks[max(0, idx-2):idx+1]  # W13, W12, W11

    weeks_desc = list(reversed(weeks))  # most recent first
    # TODO: weeks derived from sales file but loyalty file might have different weeks
    # if loyalty data lags by a week this will show blank for W13 loyalty — check this

    lines = []
    lines.append(f"DATA SOURCE: Weekly Sales + Loyalty — {', '.join(weeks_desc)}")
    lines.append("")

    # stores first — they tell the clearest performance story
    lines.append("STORE GROWTH TRENDS:")
    store_rows = []
    for store in df_sales['Store'].unique():
        store_data = df_sales[df_sales['Store'] == store]
        row_parts = [store]
        for week in weeks_desc:
            w = store_data[store_data['Week'] == week]
            if not w.empty:
                actual = w['Actual_INR_L'].sum()
                target = w['Target_INR_L'].sum()
                lw = w['LW_INR_L'].sum()
                ach = round(actual / target * 100, 1) if target > 0 else 0
                wow = round((actual / lw - 1) * 100, 1) if lw > 0 else 0
                wow_str = f"+{wow}%" if wow >= 0 else f"{wow}%"
                row_parts.append(f"{week}: Ach {ach}% | WoW {wow_str} | INR {round(actual,2)}L")
            else:
                row_parts.append(f"{week}: No data")
        store_rows.append(row_parts)

    # sort by latest week achievement
    def latest_ach(row_parts):
        try:
            return float(row_parts[1].split("Ach ")[1].split("%")[0])
        except:
            return 0
    store_rows.sort(key=latest_ach, reverse=True)

    for row_parts in store_rows:
        lines.append(f"  {row_parts[0]}:")
        for part in row_parts[1:]:
            lines.append(f"    {part}")

    lines.append("")

    lines.append("CATEGORY GROWTH TRENDS:")
    for cat in sorted(df_sales['Category'].unique()):
        cat_data = df_sales[df_sales['Category'] == cat]
        lines.append(f"  {cat}:")
        for week in weeks_desc:
            w = cat_data[cat_data['Week'] == week]
            if not w.empty:
                actual = w['Actual_INR_L'].sum()
                target = w['Target_INR_L'].sum()
                lw = w['LW_INR_L'].sum()
                ach = round(actual / target * 100, 1) if target > 0 else 0
                wow = round((actual / lw - 1) * 100, 1) if lw > 0 else 0
                wow_str = f"+{wow}%" if wow >= 0 else f"{wow}%"
                lines.append(f"    {week}: Revenue INR {round(actual,2)}L | Ach {ach}% | WoW {wow_str}")

    lines.append("")

    lines.append("LOYALTY TRENDS BY STORE:")
    for store in df_sales['Store'].unique():
        loy_data = df_loyalty[df_loyalty['Store'] == store]
        lines.append(f"  {store}:")
        for week in weeks_desc:
            w = loy_data[loy_data['Week'] == week]
            if not w.empty:
                loy_bills = w['Loyalty_Bills'].sum()
                total_bills = w['Total_Bills'].sum()
                loy_rev = w['Loyalty_Revenue_L'].sum()
                pen = round(loy_bills / total_bills * 100, 1) if total_bills > 0 else 0
                lines.append(f"    {week}: Penetration {pen}% | Loyalty bills {int(loy_bills)} | Revenue INR {round(loy_rev,2)}L")

    lines.append("")
    lines.append("LOYALTY TRENDS BY CATEGORY:")
    for cat in sorted(df_loyalty['Category'].unique()):
        cat_loy = df_loyalty[df_loyalty['Category'] == cat]
        lines.append(f"  {cat}:")
        for week in weeks_desc:
            w = cat_loy[cat_loy['Week'] == week]
            if not w.empty:
                loy_bills = w['Loyalty_Bills'].sum()
                total_bills = w['Total_Bills'].sum()
                loy_rev = w['Loyalty_Revenue_L'].sum()
                pen = round(loy_bills / total_bills * 100, 1) if total_bills > 0 else 0
                lines.append(f"    {week}: Penetration {pen}% | Loyalty bills {int(loy_bills)} | Revenue INR {round(loy_rev,2)}L")

    return "\n".join(lines)


def run_analytics(query_params):
    # routes to the right function based on what the query analyser classified
    source = query_params.get("source", "weekly_sales")
    category = query_params.get("category")
    store = query_params.get("store", "all")
    week = query_params.get("week", "latest")
    aggregation = query_params.get("aggregation")

    if source == "loyalty":
        return get_loyalty_summary(category, store, week)

    elif source == "offer_impact":
        return get_offer_summary(category, store)

    elif source == "sku_performance":
        if aggregation == "brand":
            brand_data = get_brand_summary(category, store, week)
            loyalty_data = get_loyalty_summary(category, store, week)
            return brand_data + "\n\n" + loyalty_data
        else:
            sku_data = get_sku_critical_stock(category, store, week)
            if category:
                loyalty_data = get_loyalty_summary(category, store, week)
                return sku_data + "\n\n" + loyalty_data
            return sku_data

    else:
        # threshold query — which stores are above/below X% achievement
        if aggregation == "threshold":
            threshold = query_params.get("threshold", 90)
            direction = query_params.get("threshold_direction", "below")
            return get_underperforming_stores(threshold, direction, week)

        # top/bottom N stores ranking — CEO exception management
        if aggregation == "top_bottom":
            top_n = query_params.get("top_n", 3)
            return get_store_ranking(top_n, week)

        # growth trends — multi-week store + category + loyalty view
        if aggregation == "trends":
            return get_growth_trends()

        # weekly_sales — if specific store with no category, use store scorecard
        # gives complete all-category view which RAG cant guarantee
        if store and store != "all" and not category and aggregation == "all_stores":
            return get_store_scorecard(store)

        sales_data = get_weekly_sales_summary(category, store, week,
                                              query_params.get("comparison", "wow_yoy"))
        loyalty_data = get_loyalty_summary(category, store, week)
        sep = "\n\n" + "=" * 60 + "\n"
        return sales_data + sep + loyalty_data
