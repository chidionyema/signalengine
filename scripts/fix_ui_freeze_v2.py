import datetime
from pathlib import Path
import re

app_path = Path("dashboard/app.py")
content = app_path.read_text()

# 1. Disable caching for spot prices to force real-time fetch
content = content.replace(
    "@st.cache_data(ttl=2, show_spinner=False)\ndef live_spot_prices()",
    "def live_spot_prices()"
)

# 2. Add visual confirmation of the exact time the UI was rendered
content = content.replace(
    'st.metric("Daemon", "🟢 Online", help=f"Last seen {_age(s.get(\'last_seen\'))}")',
    'st.metric("Daemon", "🟢 Online", help=f"Last seen {_age(s.get(\'last_seen\'))} | UI Sync: {datetime.datetime.now(datetime.UTC).strftime(\'%H:%M:%S\')}")'
)

# 3. Use st_autorefresh for a GUARANTEED reload of the entire script if live_on
if "st_autorefresh" not in content:
    header_call = "_header_frag()"
    refresh_block = """
# GUARANTEED REFRESH HOOK (Forces whole-page re-run to ensure spot prices tick)
if live_on:
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=refresh_s * 1000, key="global_refresh_hook")

_header_frag()
"""
    content = content.replace(header_call, refresh_block, 1) # Only replace the first call

app_path.write_text(content)
