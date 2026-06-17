import re
from pathlib import Path

app_path = Path("dashboard/app.py")
content = app_path.read_text()

sse_js = """
import streamlit.components.v1 as components

# =====================================================================
# REAL-TIME SSE UI INJECTION
# =====================================================================
def inject_sse_listener():
    components.html(
        '''
        <div id="sse-status" style="font-family: sans-serif; font-size: 12px; color: #666; padding: 5px;">
            📡 SSE Connection: <span id="status-indicator">Connecting...</span>
        </div>
        
        <script>
            // Target elements in the Streamlit DOM by finding text nodes that contain our placeholders
            function updateMetric(label, newValue, newDelta, isPositive) {
                const elements = window.parent.document.querySelectorAll('[data-testid="stMetricValue"]');
                const labels = window.parent.document.querySelectorAll('[data-testid="stMetricLabel"]');
                
                for(let i=0; i < labels.length; i++) {
                    if(labels[i].innerText.includes(label)) {
                        elements[i].innerText = newValue;
                        
                        // Update Delta if exists
                        const deltaElements = window.parent.document.querySelectorAll('[data-testid="stMetricDelta"]');
                        if (deltaElements[i] && newDelta) {
                             deltaElements[i].innerHTML = `
                                <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="currentColor" xmlns="http://www.w3.org/2000/svg" color="${isPositive ? 'rgb(9, 171, 59)' : 'rgb(255, 43, 43)'}" class="eyeqlp51 st-emotion-cache-1n1j0e6 ex0cdmw0"><path fill="none" d="M0 0h24v24H0V0z"></path><path d="${isPositive ? 'M4 12l1.41 1.41L11 7.83V20h2V7.83l5.58 5.59L20 12l-8-8-8 8z' : 'M20 12l-1.41-1.41L13 16.17V4h-2v12.17l-5.58-5.59L4 12l8 8 8-8z'}"></path></svg>
                                <div data-testid="stMetricDeltaText" class="st-emotion-cache-11r0fvh e1129bhe0">${newDelta}</div>
                             `;
                        }
                    }
                }
            }

            const evtSource = new EventSource("http://localhost:8000/stream");
            
            evtSource.onopen = function() {
                document.getElementById("status-indicator").innerText = "LIVE 🟢";
                document.getElementById("status-indicator").style.color = "green";
            };
            
            evtSource.onmessage = function(event) {
                const data = JSON.parse(event.data);
                
                const formatMoney = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' });
                
                updateMetric("Portfolio Equity", formatMoney.format(data.equity), null, true);
                
                const isPos = data.session_pnl >= 0;
                const sign = isPos ? '+' : '';
                // Delta calculation assumes $10k start for now
                const pct = (data.session_pnl / 10000.0) * 100;
                
                updateMetric("Session P&L", formatMoney.format(data.session_pnl), `${sign}${pct.toFixed(2)}% since start`, isPos);
                updateMetric("BTC (live)", formatMoney.format(data.btc_price), null, true);
            };
            
            evtSource.onerror = function() {
                document.getElementById("status-indicator").innerText = "DISCONNECTED 🔴";
                document.getElementById("status-indicator").style.color = "red";
            };
        </script>
        ''',
        height=40,
    )
"""

if "inject_sse_listener" not in content:
    content = content.replace(
        "import streamlit as st",
        "import streamlit as st\n" + sse_js
    )
    
    # Inject it right at the top of the body
    content = content.replace(
        "st.title(\"Signal Engine — Command Center\")",
        "st.title(\"Signal Engine — Command Center\")\n    inject_sse_listener()"
    )

app_path.write_text(content)
