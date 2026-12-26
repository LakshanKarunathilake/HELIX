"""Step 2: per-index concept types (python types.py [umls] [mesh])."""
import sys
import time

from common import Net, build_types

net = Net()
for kb in sys.argv[1:] or ["mesh", "umls"]:
    t = time.time()
    build_types(kb, net)
    print(f"  {time.time() - t:.0f}s", flush=True)
