import sys
import logging
from signal_engine.scheduler.run_basket import run_basket

logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
    print("Running basket...")
    run_basket()
    print("Done")
