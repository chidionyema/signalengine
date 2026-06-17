import re
from pathlib import Path

app_path = Path("dashboard/app.py")
content = app_path.read_text()

# 1. Force Rerun: If @st.fragment is failing to trigger, we add an autorefresh fallback
# We'll use the streamlit-autorefresh pattern if available, or just st.rerun
if "st.empty" not in content:
    content = content.replace(
        '_header_frag()',
        '# Autorefresh Hook\nif live_on:\n    from streamlit_autorefresh import st_autorefresh\n    st_autorefresh(interval=refresh_s * 1000, key="global_refresh")\n\n_header_frag()'
    )

# 2. Add visual confirmation of refresh in the header
content = content.replace(
    'st.metric("Daemon", "🟢 Online", help=f"Last seen {_age(s.get(\'last_seen\'))}")',
    'st.metric("Daemon", "🟢 Online", help=f"Last seen {_age(s.get(\'last_seen\'))}", delta="LIVE", delta_color="normal")'
)

# 3. Disable caching for spot prices to ensure every fetch hits the wire
content = content.replace(
    '@st.cache_data(ttl=2, show_spinner=False)\ndef live_spot_prices()',
    'def live_spot_prices()'
)

# 4. Ensure we show the millisecond time in the header help to prove it's moving
content = content.replace(
    'help=f"Last bar {_feed_age:.0f}m ago"',
    'help=f"Last bar {_feed_age:.0f}m ago | UI Sync: {datetime.datetime.now().strftime(\'%H:%M:%S\')}"'
)

app_path.write_text(content)
