import re
from pathlib import Path

app_path = Path("dashboard/app.py")
content = app_path.read_text()

# 1. High-Precision Metrics (Cents matter in real-time)
content = content.replace('f"${total_equity:,.0f}"', 'f"${total_equity:,.2f}"')
content = content.replace('f"${session_pnl:,.0f}"', 'f"${session_pnl:,.2f}"')
content = content.replace('f"${available_cash:,.0f}"', 'f"${available_cash:,.2f}"')
content = content.replace('f"${btc_price:,.0f}"', 'f"${btc_price:,.2f}"')

# 2. Optimize Plotly (Disable persistent animation during fragments)
# We add layout settings to charts to prevent "re-drawing jump"
content = content.replace(
    'config={"displayModeBar": False},',
    'config={"displayModeBar": False, "staticPlot": False},'
)

# 3. Increase Default Refresh Sensitivity
content = content.replace('value=5, step=1,', 'value=2, step=1,')

app_path.write_text(content)
