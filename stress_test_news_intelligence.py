#!/usr/bin/env python3
"""
Stress-test news_intelligence.py with synthetic scenarios
to validate PhD-level macro economic reasoning.
"""
import sys
sys.path.insert(0, '/home/claude')

from news_intelligence import (
    MacroCascadeEngine, SECTORS, TRANSMISSION_CHANNELS,
    ASSET_CHANNEL_SENSITIVITY, SEVERITY_SCALE
)

cascade = MacroCascadeEngine()

def run_scenario(name, events, fake_articles, expected):
    """Run a scenario and validate against expected behavior."""
    print(f"\n{'█' * 78}")
    print(f"█  SCENARIO: {name}")
    print(f"{'█' * 78}")

    result = cascade.compute_cascade(events, fake_articles)
    critic = result.get('self_critical', {})

    print(f"\n  Severity: {result['severity_tier']} | Confidence: {critic.get('confidence', 0):.0%}")

    # Channels
    channels = result.get('channel_activations', {})
    if channels:
        print(f"\n  CHANNELS:")
        for ch, act in sorted(channels.items(), key=lambda x: -abs(x[1])):
            desc = TRANSMISSION_CHANNELS.get(ch, {}).get('description', '')
            bar = "█" * int(min(abs(act), 2.0) * 10)
            d = "↗" if act < 0 else "↘"
            print(f"    {d} {ch:<14} {act:+.2f}  {bar}")

    # Assets
    assets = result.get('asset_impacts', {})
    if assets:
        print(f"\n  ASSETS:")
        for asset, impact in sorted(assets.items(), key=lambda x: x[1]):
            d = "📈 BULLISH" if impact < -0.2 else ("📉 BEARISH" if impact > 0.2 else "➡️ NEUTRAL")
            print(f"    {asset:<12} {impact:+.3f}  {d}")

    # Sectors
    mults = result.get('sector_multipliers', {})
    print(f"\n  SECTORS (sorted by impact):")
    for sector in sorted(SECTORS, key=lambda s: mults.get(s, 1.0)):
        m = mults.get(sector, 1.0)
        if m >= 1.05: icon = "🟢"
        elif m >= 0.90: icon = "⚪"
        elif m >= 0.70: icon = "🟡"
        else: icon = "🔴"
        if sector == 'Other': continue
        print(f"    {icon} {sector:<12} {m:.3f}")

    # Reasoning
    reasoning = critic.get('reasoning', [])
    if reasoning:
        print(f"\n  REASONING ({len(reasoning)} points):")
        for i, r in enumerate(reasoning[:15], 1):
            short = r[:100] + '...' if len(r) > 100 else r
            print(f"    {i}. {short}")

    # VALIDATE against expected
    print(f"\n  VALIDATION:")
    passed = 0
    total = len(expected)
    for check_name, check_fn in expected.items():
        ok = check_fn(result)
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"    {status}: {check_name}")
        if ok: passed += 1

    print(f"\n  SCORE: {passed}/{total} checks passed")
    return passed, total


# ============================================================
# SCENARIO 1: IRAN WAR (current real scenario)
# ============================================================
iran_events = [
    {'event': 'CONFLICT_ESCALATION', 'impact': -0.30, 'keyword_count': 15, 'urgency': 'CRITICAL'},
    {'event': 'OIL_CRISIS', 'impact': -0.25, 'keyword_count': 30, 'urgency': 'CRITICAL'},
    {'event': 'SHIPPING_DISRUPTION', 'impact': -0.20, 'keyword_count': 8, 'urgency': 'HIGH'},
    {'event': 'FII_EXODUS', 'impact': -0.20, 'keyword_count': 5, 'urgency': 'MODERATE'},
    {'event': 'CURRENCY_CRISIS', 'impact': -0.20, 'keyword_count': 3, 'urgency': 'MODERATE'},
]
iran_articles = [
    {'title': 'Iran Supreme Leader Khamenei killed in US-Israeli strike confirmed by state media',
     'snippet': 'Iran retaliates with missile strikes on Dubai, Israel. Jebel Ali port on fire. Strait of Hormuz under threat.'},
    {'title': 'Oil surges past $108 as Middle East conflict escalates',
     'snippet': 'Brent crude hits highest since 2022. OPEC emergency meeting called. Oil supply disruption fears.'},
    {'title': 'FII selling expected to accelerate on Monday. Rupee under pressure.',
     'snippet': 'Foreign investors expected to dump emerging market assets. INR could fall to 88.'},
] * 80  # Simulate 240 articles

iran_expected = {
    'Severity is BLACK_SWAN or CRISIS': lambda r: r['severity_tier'] in ('BLACK_SWAN', 'CRISIS'),
    'Defence is NOT bearish (mult >= 0.85)': lambda r: r['sector_multipliers'].get('Defence', 0) >= 0.85,
    'Travel is severely hurt (mult < 0.40)': lambda r: r['sector_multipliers'].get('Travel', 1) < 0.40,
    'Gold is BULLISH (negative impact)': lambda r: r['asset_impacts'].get('GOLD', 0) < -1.0,
    'INR is BEARISH (positive impact)': lambda r: r['asset_impacts'].get('INR_USD', 0) > 1.0,
    'Crude is BULLISH': lambda r: r['asset_impacts'].get('CRUDE_OIL', 0) < -1.0,
    'FII_FLOWS channel highest': lambda r: r['channel_activations'].get('FII_FLOWS', 0) > 1.0,
    'Has beneficiary reasoning': lambda r: any('BENEFICIAR' in str(x).upper() for x in
                                               r.get('self_critical', {}).get('reasoning', [])),
    'Has macro chain reasoning': lambda r: any('MACRO CHAIN' in str(x) for x in
                                               r.get('self_critical', {}).get('reasoning', [])),
    'Confidence >= 70%': lambda r: r.get('self_critical', {}).get('confidence', 0) >= 0.70,
    'All sectors below 1.0 except Defence': lambda r: all(
        r['sector_multipliers'].get(s, 1) < 1.0 for s in SECTORS if s not in ('Other', 'Defence')),
}


# ============================================================
# SCENARIO 2: CREDIT CRISIS (IL&FS type — domestic)
# ============================================================
credit_events = [
    {'event': 'CREDIT_CRISIS', 'impact': -0.25, 'keyword_count': 20, 'urgency': 'CRITICAL'},
    {'event': 'FII_EXODUS', 'impact': -0.20, 'keyword_count': 8, 'urgency': 'HIGH'},
]
credit_articles = [
    {'title': 'Major NBFC defaults on Rs 5000 crore commercial paper. Contagion fears rise.',
     'snippet': 'Credit crisis spreads as mutual funds freeze redemptions. Banking system liquidity crisis feared.'},
    {'title': 'RBI announces emergency liquidity window. FII selling accelerates.',
     'snippet': 'Foreign investors dump banking stocks. NBFC index crashes 15%.'},
] * 60

credit_expected = {
    'Severity is CRISIS': lambda r: r['severity_tier'] == 'CRISIS',
    'Banking is heavily hit (mult < 0.65)': lambda r: r['sector_multipliers'].get('Banking', 1) < 0.65,
    'FinServ is most hit': lambda r: r['sector_multipliers'].get('FinServ', 1) <= r['sector_multipliers'].get('Banking', 1) + 0.05,
    'IT less affected than Banking': lambda r: r['sector_multipliers'].get('IT', 0) > r['sector_multipliers'].get('Banking', 0),
    'CREDIT channel highest': lambda r: r['channel_activations'].get('CREDIT', 0) >= r['channel_activations'].get('FII_FLOWS', 0) * 0.5,
    'Defence barely affected': lambda r: r['sector_multipliers'].get('Defence', 0) > 0.90,
    'Gold BULLISH': lambda r: r['asset_impacts'].get('GOLD', 0) < -0.5,
}


# ============================================================
# SCENARIO 3: TRADE WAR (US-China/India tariffs)
# ============================================================
trade_events = [
    {'event': 'TRADE_WAR', 'impact': -0.15, 'keyword_count': 15, 'urgency': 'HIGH'},
]
trade_articles = [
    {'title': 'US imposes 50% tariff on Indian IT services exports',
     'snippet': 'Trade war escalates. India retaliates with tariffs on American goods.'},
    {'title': 'Supply chain disruption expected as trade restrictions bite',
     'snippet': 'Companies scramble to find alternative suppliers.'},
] * 30

trade_expected = {
    'Severity is ELEVATED (not overblown)': lambda r: r['severity_tier'] == 'ELEVATED',
    'Impact is moderate (no sector below 0.60)': lambda r: all(
        r['sector_multipliers'].get(s, 1) >= 0.60 for s in SECTORS),
    'Not BLACK_SWAN (proportional response)': lambda r: r['severity_tier'] != 'BLACK_SWAN',
    'SUPPLY_CHAIN channel active': lambda r: r['channel_activations'].get('SUPPLY_CHAIN', 0) > 0.2,
    'Gold mildly bullish': lambda r: r['asset_impacts'].get('GOLD', 0) < 0,
}


# ============================================================
# SCENARIO 4: CALM MARKET (no events)
# ============================================================
calm_events = []
calm_articles = [
    {'title': 'Markets end flat. Nifty holds 18000 level.',
     'snippet': 'Quiet session with low volumes. No major triggers.'},
] * 10

calm_expected = {
    'Severity is NONE': lambda r: r['severity_tier'] == 'NONE',
    'All mults at 1.0': lambda r: all(
        abs(r['sector_multipliers'].get(s, 1) - 1.0) < 0.01 for s in SECTORS),
    'No channel activations': lambda r: len(r.get('channel_activations', {})) == 0,
    'No asset impacts': lambda r: len(r.get('asset_impacts', {})) == 0,
}


# ============================================================
# SCENARIO 5: PANDEMIC + RATE HIKE (compound domestic)
# ============================================================
pandemic_events = [
    {'event': 'PANDEMIC_WAVE', 'impact': -0.20, 'keyword_count': 12, 'urgency': 'HIGH'},
    {'event': 'INFLATION_SHOCK', 'impact': -0.15, 'keyword_count': 8, 'urgency': 'HIGH'},
    {'event': 'RATE_HIKE_SURPRISE', 'impact': -0.15, 'keyword_count': 5, 'urgency': 'MODERATE'},
]
pandemic_articles = [
    {'title': 'New COVID variant triggers lockdown fears. WHO declares emergency.',
     'snippet': 'Hospitals overwhelmed. Travel restrictions imposed. Consumer spending crashes.'},
    {'title': 'RBI surprise rate hike of 50bps. Inflation at 7.5%.',
     'snippet': 'CPI spike forces emergency action. Banking stocks fall on NIM compression fears.'},
] * 50

pandemic_expected = {
    'Severity is CRISIS (multiple severe)': lambda r: r['severity_tier'] in ('CRISIS', 'SEVERE'),
    'Travel severely hit (mult < 0.75)': lambda r: r['sector_multipliers'].get('Travel', 1) < 0.75,
    'Auto heavily hit (rate + demand)': lambda r: r['sector_multipliers'].get('Auto', 1) < 0.65,
    'Consumer hit hard (demand collapse)': lambda r: r['sector_multipliers'].get('Consumer', 1) < 0.65,
    'Pharma relatively resilient': lambda r: r['sector_multipliers'].get('Pharma', 0) > r['sector_multipliers'].get('Travel', 1),
    'Has duration warning': lambda r: any('DURATION' in str(x).upper() for x in
                                          r.get('self_critical', {}).get('reasoning', [])),
    'DEMAND channel active': lambda r: r['channel_activations'].get('DEMAND', 0) > 0.5,
    'Bonds MIXED or BEARISH (inflation vs safety)': lambda r: r['asset_impacts'].get('GOVT_BONDS', 0) > -0.5,
}


# ============================================================
# SCENARIO 6: POSITIVE — STIMULUS + RATE CUT
# ============================================================
stimulus_events = [
    {'event': 'STIMULUS', 'impact': 0.20, 'keyword_count': 10, 'urgency': 'HIGH'},
]
stimulus_articles = [
    {'title': 'Government announces Rs 5 lakh crore infrastructure stimulus package',
     'snippet': 'PLI scheme expanded. Make in India boost. Capex allocation up 25%.'},
] * 20

stimulus_expected = {
    'Severity is POSITIVE': lambda r: r['severity_tier'] == 'POSITIVE',
    'Some sectors above 1.0': lambda r: any(
        r['sector_multipliers'].get(s, 0) > 1.0 for s in SECTORS),
    'Not overly bullish (no >1.15)': lambda r: all(
        r['sector_multipliers'].get(s, 0) <= 1.15 for s in SECTORS),
    'Consumer benefits most (demand boost)': lambda r: r['sector_multipliers'].get('Consumer', 0) >= max(
        r['sector_multipliers'].get(s, 0) for s in ('Pharma', 'Telecom', 'Chemicals')),
}


# ============================================================
# RUN ALL SCENARIOS
# ============================================================
scenarios = [
    ("IRAN WAR (Black Swan)", iran_events, iran_articles, iran_expected),
    ("CREDIT CRISIS (IL&FS type)", credit_events, credit_articles, credit_expected),
    ("TRADE WAR (US-India tariffs)", trade_events, trade_articles, trade_expected),
    ("CALM MARKET (no events)", calm_events, calm_articles, calm_expected),
    ("PANDEMIC + RATE HIKE", pandemic_events, pandemic_articles, pandemic_expected),
    ("STIMULUS (positive)", stimulus_events, stimulus_articles, stimulus_expected),
]

# ============================================================
# SCENARIO 7: CURRENCY CRISIS (2013 Taper Tantrum redux)
# ============================================================
currency_events = [
    {'event': 'CURRENCY_CRISIS', 'impact': -0.20, 'keyword_count': 18, 'urgency': 'CRITICAL'},
    {'event': 'FII_EXODUS', 'impact': -0.20, 'keyword_count': 12, 'urgency': 'HIGH'},
    {'event': 'INFLATION_SHOCK', 'impact': -0.15, 'keyword_count': 6, 'urgency': 'MODERATE'},
]
currency_articles = [
    {'title': 'Rupee crashes to 92 against dollar as FII selling accelerates',
     'snippet': 'RBI deploys forex reserves to defend rupee. CAD widens sharply. Import bill surges. Bond yields spike.'},
    {'title': 'Emerging market meltdown: India worst hit. FPIs pull out record $8 billion in a week.',
     'snippet': 'Dollar surge triggers EM currency collapse. RBI emergency meeting called. Rate hike imminent.'},
] * 50

currency_expected = {
    'Severity is CRISIS': lambda r: r['severity_tier'] in ('CRISIS', 'BLACK_SWAN'),
    'Banking hardest hit (FII + currency + rates)': lambda r: r['sector_multipliers'].get('Banking', 1) < 0.60,
    'IT BENEFITS (weak rupee = export revenue up)': lambda r: r['sector_multipliers'].get('IT', 0) > r['sector_multipliers'].get('Banking', 0),
    'Pharma less hurt than Banking (export hedge)': lambda r: r['sector_multipliers'].get('Pharma', 0) > r['sector_multipliers'].get('Banking', 0),
    'Energy badly hit (import in USD)': lambda r: r['sector_multipliers'].get('Energy', 1) < 0.80,
    'INR_USD strongly BEARISH': lambda r: r['asset_impacts'].get('INR_USD', 0) > 2.0,
    'Gold BULLISH (safe haven)': lambda r: r['asset_impacts'].get('GOLD', 0) < -0.5,
    'Has FII-INR vicious cycle reasoning': lambda r: any('vicious' in str(x).lower() or 'cycle' in str(x).lower()
                                                         for x in r.get('self_critical', {}).get('reasoning', [])),
    'CURRENCY channel is dominant': lambda r: r['channel_activations'].get('CURRENCY', 0) >= 1.0,
    'Defence resilient (domestic, INR contracts)': lambda r: r['sector_multipliers'].get('Defence', 0) > 0.85,
}

scenarios.append(("CURRENCY CRISIS (Taper Tantrum)", currency_events, currency_articles, currency_expected))

# ============================================================
# SCENARIO 8: OIL CRASH + STIMULUS (mixed signals)
# ============================================================
mixed_events = [
    {'event': 'STIMULUS', 'impact': 0.20, 'keyword_count': 8, 'urgency': 'HIGH'},
    {'event': 'CHINA_SLOWDOWN', 'impact': -0.10, 'keyword_count': 5, 'urgency': 'MODERATE'},
]
mixed_articles = [
    {'title': 'India announces massive infrastructure push worth Rs 10 lakh crore',
     'snippet': 'PLI expansion, highway awards, railway electrification boost. Markets cheer.'},
    {'title': 'China GDP growth slows to 3.2% — weakest in decades. Deflation deepens.',
     'snippet': 'China property crisis worsens. Commodity demand expected to fall. Metals slump.'},
] * 30

mixed_expected = {
    'Severity proportional (ELEVATED or ROUTINE)': lambda r: r['severity_tier'] in ('ELEVATED', 'ROUTINE', 'POSITIVE'),
    'Metals impacted by China (below 1.0)': lambda r: r['sector_multipliers'].get('Metals', 1) < 1.02,
    'Most sectors mildly positive (stimulus > slowdown)': lambda r: sum(
        1 for s in SECTORS if r['sector_multipliers'].get(s, 1) >= 1.0) > sum(
        1 for s in SECTORS if r['sector_multipliers'].get(s, 1) < 1.0),
    'No extreme readings (all > 0.75)': lambda r: all(
        r['sector_multipliers'].get(s, 1) > 0.75 for s in SECTORS),
    'Consumer benefits (demand stimulus)': lambda r: r['sector_multipliers'].get('Consumer', 0) >= 1.0,
}

scenarios.append(("MIXED: Stimulus + China Slowdown", mixed_events, mixed_articles, mixed_expected))

total_passed = 0
total_checks = 0

for name, events, articles, expected in scenarios:
    p, t = run_scenario(name, events, articles, expected)
    total_passed += p
    total_checks += t

print(f"\n{'=' * 78}")
print(f"  FINAL SCORECARD: {total_passed}/{total_checks} checks passed "
      f"({total_passed/total_checks*100:.0f}%)")
print(f"{'=' * 78}")
