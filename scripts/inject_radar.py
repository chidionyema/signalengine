import re
from pathlib import Path

app_path = Path("dashboard/app.py")
content = app_path.read_text()

# 1. Update Tabs definition to include Structure
content = content.replace(
    'tab1, tab2, tab3, tab4, tab5 = st.tabs([',
    'tab1, tab_radar, tab2, tab3, tab4, tab5 = st.tabs(['
)
content = content.replace(
    '"🏢 Portfolio", "🧠 Worldview", "📈 Incubator", "📋 Execution", "⚙️ Config"',
    '"🏢 Portfolio", "📡 Structure Radar", "🧠 Worldview", "📈 Incubator", "📋 Execution", "⚙️ Config"'
)

# 2. Inject Structure Radar Tab content
radar_code = """
# =====================================================================
# TAB: STRUCTURE RADAR
# =====================================================================
with tab_radar:
    st.subheader("📡 Multi-Dimensional Structure Radar")
    st.caption("Fractal analysis of market memory (Hurst) and trend strength (ADX).")
    
    from signal_engine.features.structure import classify_structure, timeframe_fusion
    from signal_engine.data.store import read_ohlcv
    from signal_engine.portfolio.profiles import identify_market_state, get_profile_params
    
    # We use BTC/USDT as the institutional anchor for global structure
    symbol = "BTC/USDT"
    
    # 1. Fetch multi-timeframe data
    try:
        m1_df = read_ohlcv(symbol, timeframe="1m")
        h1_df = read_ohlcv(symbol, timeframe="1h")
        d1_df = read_ohlcv(symbol, timeframe="1d")
        
        fusion = timeframe_fusion(m1_df, h1_df, d1_df)
        
        # 2. Risk Profile Logic
        wv_df = load_worldview()
        llm_conf = 0.5
        llm_sent = 0.0
        if not wv_df.empty:
            llm_conf = wv_df.iloc[0].get("confidence", 0.5)
            llm_sent = wv_df.iloc[0].get("sentiment", 0.0)
            
        current_profile = identify_market_state(h1_df, llm_conf, llm_sent)
        profile_meta = get_profile_params(current_profile)
        
        # 3. Top-level Status
        c_p1, c_p2, c_p3 = st.columns(3)
        with c_p1:
            st.metric("Institutional State", fusion["dominant_state"])
        with c_p2:
            st.metric("Active Risk Profile", current_profile)
        with c_p3:
            alignment_str = "🟢 ALIGNED" if fusion["aligned"] else "🟡 MIXED"
            st.metric("Fractal Alignment", alignment_str)
            
        st.info(f"**Profile Description:** {profile_meta['description']} (Vol Target: {profile_meta['target_vol']:.0%})")
        
        # 4. Detail Table
        st.markdown("#### Timeframe Fingerprints")
        radar_data = []
        for tf in ["m1", "h1", "d1"]:
            stats = fusion[tf]
            radar_data.append({
                "Timeframe": tf.upper(),
                "Structural State": stats["state"],
                "Hurst (Memory)": stats["hurst"],
                "Trend Strength": stats["strength"],
                "Vol State": stats["vol_regime"]
            })
        st.table(pd.DataFrame(radar_data))
        
    except Exception as e:
        st.error(f"Structure Radar offline: {e}")
"""

# Find the end of Tab 1 (Portfolio) to inject the new tab
tab1_end_pattern = r'Cumulative realized P&L is in the Session P&L tile above\."\)\s*'
content = re.sub(tab1_end_pattern, r'\g<0>\n' + radar_code, content)

app_path.write_text(content)
