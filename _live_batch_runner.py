#!/usr/bin/env python
"""Live batch runner: 2040 stocks in 4 batches for main_v2.py"""
import sys, os
from datetime import datetime
import config

from mypool_3000 import SELECTED_POOL
POOL_2040 = SELECTED_POOL[:2040]
BATCH_SIZE = len(POOL_2040) // 4
LOG_DIR = 'live_batch_logs'
os.makedirs(LOG_DIR, exist_ok=True)

for batch in range(4):
    start = batch * BATCH_SIZE
    end = start + BATCH_SIZE if batch < 3 else len(POOL_2040)
    batch_pool = POOL_2040[start:end]

    print(f"\n{'='*70}")
    print(f"  LIVE BATCH {batch+1}/4: # {start+1}-{end} ({len(batch_pool)} stocks)")
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")

    # Patch stock pool
    config.STOCK_POOL = batch_pool

    # Run main_v2
    from main_v2 import run
    run(local_only=True)

    # Move report
    import glob
    reports = sorted(glob.glob('reports/report_*.html'))
    if reports:
        latest = reports[-1]
        dst = f'{LOG_DIR}/report_batch{batch+1}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html'
        os.rename(latest, dst)
        print(f"  Report saved: {dst}")

    print(f"  Batch {batch+1} DONE at {datetime.now().strftime('%H:%M:%S')}")

print(f"\n{'='*70}\n  ALL 4 LIVE BATCHES COMPLETE\n{'='*70}")
