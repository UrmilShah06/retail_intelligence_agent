# analytics_engine.py
# pandas layer for aggregation queries — RAG alone cant do "all stores this week"
# each function loads only what it needs, results cached per session

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import json

DATA_DIR = "./data"

DATA_FILES = {
    "weekly_sales":    "01_Weekly_Sales_Report.xlsx",
    "offer_impact":    "02_Offer_Impact_Report.xlsx",
    "loyalty":         "03_Loyalty_Report.xlsx",
    "sku_performance": "04_SKU_Performance_Report.xlsx",
}

# cache per session — fine for single user, would use Redis in prod
_cache = {}  # TODO: swap for Redis when scaling

def load_df(source):
    if source not in _cache:
        path = Path(DATA_DIR) / DATA_FILES[source]
        df = pd.read_excel(path)
        df.columns = df.columns.str.strip()
        _cache[source] = df
    return _cache[source].copy()


def get_latest_week(df):
    # highest week = latest data
    weeks = sorted(df['Week'].unique())
    return weeks[-1]


def get_prior_week(df, week):
    # one week back
    weeks = sorted(df['Week'].unique())
    idx = weeks.index(week) if week in weeks else -1
    return weeks[idx - 1] if idx > 0 else None


def get_lyly_week(df, week):
    # same week last year — all data is FY25 so LYLY comes from the column directly
    weeks = sorted(df['Week'].unique())
    # Since all data is FY25, LYLY data is in LYLY_INR_L column directly
    return None


# --- query analyser — classifies question and extracts parameters ---

def analyse_query(question, api_key):
    # classify the question into structured params before hitting any data
    # returns engine type, source, filters etc.
    from langchain_openai import ChatOpenAI
    import re

    llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=api_key)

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
1. engine: use "pandas" for ALL performance questions — whether all stores or a specific store, whether latest week or a specific week like W13. Always use pandas for sales, loyalty, brand questions. Only use "rag" for very specific SKU detail lookups (basket affinity, style name, EAN code).
2. source: weekly_sales (store revenue/achievement/bills/footfall), loyalty (loyalty bills/customers/penetration), offer_impact (offers/bill uplift/promotions), sku_performance (SKU stock/brand/reorder/sell-through)
3. category: extract exact category name if mentioned, else null
4. store: extract exact store name if mentioned (must match available stores list), "all" if question implies all stores or no store specified, null if not applicable
5. week: "latest" if no week specified or "this week" or "last week", exact week code if specified (e.g. "W04_FY25"), null if not applicable
6. comparison: "wow_yoy" if asking for WoW AND YoY, "wow_only" if just WoW, "single" if just one week, null if not applicable
7. aggregation: "all_stores" if comparing all stores, "brand" if asking about brands, "sku" if asking about specific SKUs, "category" if category level, null if not applicable
8. brand: extract brand name if mentioned, else null

Return ONLY valid JSON, no explanation:
{{
    "engine": "pandas" or "rag",
    "source": one of the four sources,
    "category": category name or null,
    "store": store name or "all" or null,
    "week": "latest" or week code or null,
    "comparison": "wow_yoy" or "wow_only" or "single" or null,
    "aggregation": "all_stores" or "brand" or "sku" or "category" or null,
    "brand": brand name or null
}}"""

    try:
        response = llm.invoke(prompt)
        text = response.content.strip()
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        print(f"Query analyser error: {e}")
    
    # Safe fallback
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


# --- pandas analytics functions ---

def get_weekly_sales_summary(
    category: Optional[str] = None,
    store: Optional[str] = None,
    week: Optional[str] = "latest",
    comparison: Optional[str] = "wow_yoy"
) -> str:
    # reads weekly sales directly from Excel and filters as needed
    df = load_df("weekly_sales")

    # Resolve week
    if week == "latest" or week is None:
        target_week = get_latest_week(df)
    else:
        target_week = week

    prior_week = get_prior_week(df, target_week)

    # Apply filters
    mask = pd.Series([True] * len(df))
    if category:
        mask &= df['Category'].str.lower() == category.lower()
    if store and store != "all":
        # try exact match first, fall back to partial match
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    # handle short form like "W13" matching "W13_FY25"
    week_mask = df['Week'] == target_week
    if not week_mask.any():
        week_mask = df['Week'].str.startswith(target_week.split('_')[0])
    current = df[mask & week_mask].copy()

    if current.empty:
        return f"No data found for the specified filters (category={category}, store={store}, week={target_week})."

    # Build output
    lines = []
    lines.append(f"DATA SOURCE: Weekly Sales Excel — {target_week}")
    if category:
        lines.append(f"Category: {category}")
    lines.append(f"Stores in report: {len(current)}")
    lines.append("")

    # Sort by achievement descending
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
        lines.append(f"  Bills: {row['Bills_Count']} | Footfall: {row['Footfall']} | Conversion: {row['Conversion_%']}% | ASP: INR {row['ASP_INR']}")

    # Chain totals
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


def get_loyalty_summary(
    category: Optional[str] = None,
    store: Optional[str] = None,
    week: Optional[str] = "latest"
) -> str:
    # loyalty summary — aggregates brand-level rows up to store level
    df = load_df("loyalty")

    if week == "latest" or week is None:
        target_week = get_latest_week(df)
    else:
        target_week = week

    mask = pd.Series([True] * len(df))
    if category:
        mask &= df['Category'].str.lower() == category.lower()
    if store and store != "all":
        # try exact match first, fall back to partial match
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    filtered = df[mask & (df['Week'] == target_week)].copy()

    if filtered.empty:
        return f"No loyalty data found for category={category}, store={store}, week={target_week}."

    # Aggregate by store (loyalty file has brand-level rows, sum to store level)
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

    # Chain totals
    chain_loy = agg['Loyalty_Bills'].sum()
    chain_total = agg['Total_Bills'].sum()
    chain_pct = round(chain_loy / chain_total * 100, 1) if chain_total > 0 else 0
    lines.append(f"\nCHAIN LOYALTY TOTAL:")
    lines.append(f"  {int(chain_loy)} loyalty bills of {int(chain_total)} total ({chain_pct}% chain penetration)")
    lines.append(f"  New signups: {int(agg['New_Signups'].sum())} | Reactivations: {int(agg['Reactivations'].sum())}")

    return "\n".join(lines)


def get_brand_summary(
    category: Optional[str] = None,
    store: Optional[str] = None,
    week: Optional[str] = "latest"
) -> str:
    # brand performance from SKU file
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
        # try exact match first, fall back to partial match
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    # handle short form like "W13" matching "W13_FY25"
    week_mask = df['Week'] == target_week
    if not week_mask.any():
        week_mask = df['Week'].str.startswith(target_week.split('_')[0])
    current = df[mask & week_mask].copy()
    prior_df = df[mask & (df['Week'] == prior_week)].copy() if prior_week else pd.DataFrame()

    if current.empty:
        return f"No SKU data found for category={category}, store={store}, week={target_week}."

    # Aggregate by brand
    brand_cur = current.groupby('Brand').agg(
        Units_Sold=('Units_Sold', 'sum'),
        Revenue_INR=('Revenue_INR', 'sum'),
        Avg_Sell_Through=('Sell_Through_%', 'mean'),
        SKU_Count=('SKU_Code', 'nunique'),
    ).reset_index()
    brand_cur['Revenue_L'] = (brand_cur['Revenue_INR'] / 100000).round(2)
    brand_cur['Avg_Sell_Through'] = brand_cur['Avg_Sell_Through'].round(1)

    # Prior week for WoW
    if not prior_df.empty:
        brand_prior = prior_df.groupby('Brand').agg(
            Units_Prior=('Units_Sold', 'sum'),
        ).reset_index()
        brand_cur = brand_cur.merge(brand_prior, on='Brand', how='left')
        brand_cur['WoW_Units'] = ((brand_cur['Units_Sold'] / brand_cur['Units_Prior'] - 1) * 100).round(1)
    else:
        brand_cur['WoW_Units'] = None

    # tried sorting by revenue here but units_sold gives better brand story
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


def get_offer_summary(
    category: Optional[str] = None,
    store: Optional[str] = None
) -> str:
    # offer impact — bill uplift and revenue vs baseline
    df = load_df("offer_impact")

    mask = pd.Series([True] * len(df))
    if category and category.lower() != "all":
        mask &= (df['Category'].str.lower() == category.lower()) | (df['Category'] == 'All')
    if store and store != "all":
        # try exact match first, fall back to partial match
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    filtered = df[mask].copy()

    if filtered.empty:
        return f"No offer data found for category={category}, store={store}."

    # Calculate uplift percentages
    filtered['Bill_Uplift_Pct'] = ((filtered['Bills_With_Offer'] / filtered['Bills_Without_Offer_Baseline'] - 1) * 100).round(1)
    filtered['Rev_Uplift_Pct'] = ((filtered['Revenue_With_Offer_L'] / filtered['Revenue_Baseline_L'] - 1) * 100).round(1)

    # Sort by bill uplift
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


def get_sku_critical_stock(
    category: Optional[str] = None,
    store: Optional[str] = None,
    week: Optional[str] = "latest"
) -> str:
    # find critical/OOS SKUs — recalculates status from Days_Cover since Stock_Status is a formula column
    df = load_df("sku_performance")

    if week == "latest" or week is None:
        target_week = get_latest_week(df)
    else:
        target_week = week

    mask = df['Week'] == target_week
    if category:
        mask &= df['Category'].str.lower() == category.lower()
    if store and store != "all":
        # try exact match first, fall back to partial match
        exact = df['Store'].str.lower() == store.lower()
        if exact.any():
            mask &= exact
        else:
            mask &= df['Store'].str.lower().str.contains(store.lower(), na=False)

    filtered = df[mask].copy()
    # Stock_Status column contains Excel formulas that didn't evaluate
    # Recalculate from Days_Cover directly:
    # OOS = 0 units stock, Critical = 1-7 days cover, Low = 8-14 days cover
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
        lines.append(f"  Units Sold this week: {row['Units_Sold']} | Sell-through: {row['Sell_Through_%']}%")
        lines.append(f"  Reorder Flag: {row['Reorder_Flag']} | MRP: INR {row['MRP_INR']}")
        lines.append(f"  Customers also buy: {row['Basket_Affinity_1']} and {row['Basket_Affinity_2']}")

    return "\n".join(lines)


# --- main analytics dispatcher ---

def run_analytics(query_params):
    # route to the right function based on what was classified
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
            # For brand questions, get both brand SKU data AND loyalty
            brand_data = get_brand_summary(category, store, week)
            loyalty_data = get_loyalty_summary(category, store, week)
            sep = "\n\n"
            return brand_data + sep + loyalty_data
        else:
            # For critical stock, get SKU data AND loyalty
            sku_data = get_sku_critical_stock(category, store, week)
            if category:
                loyalty_data = get_loyalty_summary(category, store, week)
                sep = "\n\n"
                return sku_data + sep + loyalty_data
            return sku_data

    else:  # weekly_sales (default) - ALWAYS include loyalty
        sales_data = get_weekly_sales_summary(category, store, week,
                                              query_params.get("comparison", "wow_yoy"))
        loyalty_data = get_loyalty_summary(category, store, week)
        sep = "\n\n" + "=" * 60 + "\n"
        return sales_data + sep + loyalty_data
