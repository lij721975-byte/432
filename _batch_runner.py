#!/usr/bin/env python
"""Batch runner: 2040 stocks in 4 batches × 510 stocks each."""
import sys, os, shutil
from datetime import date, timedelta, datetime

from mypool_3000 import SELECTED_POOL as MASTER_POOL
POOL_2040 = MASTER_POOL[:2040]
BATCH_SIZE = len(POOL_2040) // 4  # 510
TOTAL_DAYS = 400

for batch in range(4):
    start = batch * BATCH_SIZE
    end = start + BATCH_SIZE if batch < 3 else len(POOL_2040)
    batch_pool = POOL_2040[start:end]

    print(f"\n{'='*70}")
    print(f"  BATCH {batch+1}/4: #{start+1}-{end} ({len(batch_pool)} stocks)")
    print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}")

    for f in ['data/trades.duckdb', 'data/trades.duckdb.wal',
              'skills-lock.json', 'pure_alpha_trades_final.csv']:
        if os.path.exists(f): os.remove(f)

    import config
    config.STOCK_POOL = batch_pool

    from run_iterative_backtest import IterativeBacktestRunner
    end_d = date.today()
    start_d = end_d - timedelta(days=TOTAL_DAYS)

    runner = IterativeBacktestRunner(
        stock_pool=batch_pool, start_date=start_d, end_date=end_d,
        confidence_threshold=0.10, clear_learned_before_start=True, workers=6,
    )
    runner.run()

    for src, dst in [('wf_300_final.log', f'wf_batch{batch+1}.log'),
                      ('pure_alpha_trades_final.csv', f'pure_alpha_trades_batch{batch+1}.csv')]:
        if os.path.exists(src): shutil.move(src, dst)

    print(f"  Batch {batch+1} DONE at {datetime.now().strftime('%H:%M:%S')}")

print(f"\n{'='*70}\n  ALL 4 BATCHES COMPLETE\n{'='*70}")
