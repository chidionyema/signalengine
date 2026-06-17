import numpy as np
import time
from signal_engine.portfolio.risk import correlation_combine

def test_hrp_hang():
    print("Testing HRP...")
    t0 = time.time()
    
    # 50 strategies, 200 observations
    mat = np.random.randn(200, 50)
    strategy_returns = {f"s_{i}": mat[:, i].tolist() for i in range(50)}
    
    res = correlation_combine(strategy_returns)
    print(f"HRP done in {time.time() - t0:.2f}s")
    
if __name__ == "__main__":
    test_hrp_hang()
