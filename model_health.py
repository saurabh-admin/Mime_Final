#!/usr/bin/env python3
"""
STEP 3: model_health.py — Run anytime to check model status
Quick diagnostic: are models trained? Are they collapsed? Feature importance?

Usage:
    python model_health.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
from datetime import datetime

def main():
    print("=" * 60)
    print("  MIME V8 — MODEL HEALTH CHECK")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    checks_passed = 0
    checks_total = 0

    # 1. Check models exist
    checks_total += 1
    model_dir = 'models_ensemble'
    models_exist = all(os.path.exists(f'{model_dir}/{n}.pt')
                       for n in ['momentum', 'mean_rev', 'risk_adj'])
    if models_exist:
        print(f"\n  ✅ Models found in {model_dir}/")
        checks_passed += 1
        for n in ['momentum', 'mean_rev', 'risk_adj']:
            path = f'{model_dir}/{n}.pt'
            size = os.path.getsize(path) / 1024
            mtime = datetime.fromtimestamp(os.path.getmtime(path))
            age = (datetime.now() - mtime).days
            status = "✅" if age < 14 else "⚠️ STALE" if age < 30 else "❌ OLD"
            print(f"     {n:12s}  {size:6.1f} KB  |  {mtime.strftime('%Y-%m-%d')}  ({age}d ago) {status}")
    else:
        print(f"\n  ❌ Models NOT found — run: python weekly_retrain.py")

    # 2. Check normalizer
    checks_total += 1
    norm_path = f'{model_dir}/normalizer.npz'
    if os.path.exists(norm_path):
        d = np.load(norm_path)
        print(f"\n  ✅ Normalizer found ({d['n']} samples seen)")
        checks_passed += 1
        means = d['mean']
        # Check for degenerate normalizer
        if np.all(means == 0):
            print(f"     ⚠️ Normalizer appears untrained (all zeros)")
    else:
        print(f"\n  ❌ Normalizer NOT found — models may be unnormalized")

    # 3. Check training history
    checks_total += 1
    hist_file = 'data_cache/training_history.json'
    if os.path.exists(hist_file):
        with open(hist_file) as f:
            history = json.load(f)
        latest = history[-1] if history else None
        print(f"\n  ✅ Training history: {len(history)} entries")
        checks_passed += 1
        if latest:
            print(f"     Last train: {latest.get('date', 'unknown')}")
            print(f"     WR: {latest.get('wr', 0):.1f}%  |  PF: {latest.get('pf', 0):.2f}  |  "
                  f"Trades: {latest.get('trades', 0)}  |  Deployed: {latest.get('deployed', False)}")

            # Trend check
            if len(history) >= 3:
                recent_wr = [h['wr'] for h in history[-3:]]
                if all(w < 48 for w in recent_wr):
                    print(f"     ❌ Last 3 retrains all below 48% WR — features may need update")
                elif recent_wr[-1] > recent_wr[0]:
                    print(f"     ✅ Performance improving ({recent_wr[0]:.1f}% → {recent_wr[-1]:.1f}%)")
                else:
                    print(f"     ⚠️ Performance declining ({recent_wr[0]:.1f}% → {recent_wr[-1]:.1f}%)")
    else:
        print(f"\n  ⚠️ No training history — run: python weekly_retrain.py")

    # 4. Check data cache
    checks_total += 1
    if os.path.exists('data_cache'):
        files = os.listdir('data_cache')
        print(f"\n  ✅ Data cache: {len(files)} files")
        checks_passed += 1
        for f_name in sorted(files)[:5]:
            fp = f'data_cache/{f_name}'
            size = os.path.getsize(fp) / 1024
            print(f"     {f_name:40s}  {size:8.1f} KB")
    else:
        print(f"\n  ⚠️ No data cache — run: python elite_training_roadmap.py phase1-data")

    # 5. Check daily output
    checks_total += 1
    if os.path.exists('daily_output'):
        signals = sorted([f for f in os.listdir('daily_output') if f.startswith('signals_')])
        if signals:
            latest_signal = signals[-1]
            print(f"\n  ✅ Daily signals: {len(signals)} files (latest: {latest_signal})")
            checks_passed += 1
        else:
            print(f"\n  ⚠️ Daily output folder exists but empty")
    else:
        print(f"\n  ⚠️ No daily signals yet — run: python daily_signals.py")

    # 6. Model weight analysis (if models exist)
    if models_exist:
        checks_total += 1
        try:
            # Quick check: load one model and check if weights are degenerate
            state = torch.load(f'{model_dir}/momentum.pt', map_location='cpu', weights_only=True)
            actor_weight = None
            for k, v in state.items():
                if 'actor' in k and 'weight' in k:
                    actor_weight = v
                    break

            if actor_weight is not None:
                w_std = actor_weight.std().item()
                w_mean = actor_weight.abs().mean().item()
                if w_std < 0.01:
                    print(f"\n  ❌ Model weights collapsed (std={w_std:.4f}) — retrain needed")
                else:
                    print(f"\n  ✅ Model weights healthy (std={w_std:.4f}, mean_abs={w_mean:.4f})")
                    checks_passed += 1
        except Exception as e:
            print(f"\n  ⚠️ Could not analyze model weights: {e}")

    # Summary
    print(f"\n{'='*60}")
    pct = checks_passed / max(checks_total, 1) * 100
    status = "✅ HEALTHY" if pct > 80 else "⚠️ NEEDS ATTENTION" if pct > 50 else "❌ ACTION REQUIRED"
    print(f"  {status}  ({checks_passed}/{checks_total} checks passed)")

    if not models_exist:
        print(f"\n  NEXT STEP: python train_v3.py")
    elif checks_passed < checks_total:
        print(f"\n  NEXT STEP: python weekly_retrain.py")
    else:
        print(f"\n  NEXT STEP: python daily_signals.py")

    print(f"{'='*60}")


if __name__ == '__main__':
    main()
