import re

for filename in ["signal_engine/strategies/library/bollinger_breakout.py", "signal_engine/strategies/library/mean_reversion.py"]:
    with open(filename, "r") as f:
        content = f.read()
        
    if "bollinger_breakout.py" in filename:
        content = re.sub(r'            variance = sum\(\(x - mean\) \*\* 2 for x in state\.closes\) / window\n', '', content)
        
    content = re.sub(r'            std = math\.sqrt\(sum\(\(x - mean\) \*\* 2 for x in state\.closes\) / \(window - 1\)\) if window > 1 else 0\n', 
                     '            variance = sum((x - mean) ** 2 for x in state.closes) / (window - 1) if window > 1 else 0\n            std = math.sqrt(variance)\n', content)
                     
    with open(filename, "w") as f:
        f.write(content)
