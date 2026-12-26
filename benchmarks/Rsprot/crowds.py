"""Run just the packed and resizing scenes using the shared runner."""
import sys
from benchmark import main

if __name__ == "__main__":
    sys.argv.append("--crowds")
    main()
