#!/usr/bin/env python3
"""
MIME V8 — AI ANALYST ENGINE (Gate 14) — Multi-Provider
=======================================================
Supports 4 LLM providers. Auto-detects which key is set.

PROVIDERS (pick ONE):
  1. GEMINI FREE  — No card needed, 15 req/min, 1M tokens/day
     Setup: https://aistudio.google.com/apikey → Create Key
     Windows CMD:  set GEMINI_API_KEY=AIzaSy...
     PowerShell:   $env:GEMINI_API_KEY = "AIzaSy..."

  2. OLLAMA LOCAL  — Fully offline, needs 16GB+ RAM
     Setup: https://ollama.com/download → Install
     Then:  ollama pull qwen2.5:14b    (or llama3.1:8b for less RAM)
     No key needed — auto-detects running Ollama.

  3. GROQ FREE    — No card, 30 req/min, blazing fast
     Setup: https://console.groq.com/keys → Create Key
     set GROQ_API_KEY=gsk_...

  4. ANTHROPIC     — Best quality, paid ($0.01-0.05/analysis)
     set ANTHROPIC_API_KEY=sk-ant-...

Usage:
    python mime_analyst.py --briefing
    python mime_analyst.py --stock PETRONET
    python mime_analyst.py --scanner
    python mime_analyst.py --risk
    python mime_analyst.py --self-critique
    python mime_analyst.py --chat
    python mime_analyst.py --auto
    python mime_analyst.py --auto --skip-pipeline

Force provider:  python mime_analyst.py --provider gemini --briefing
                 python mime_analyst.py --provider ollama --chat
"""

import os, sys, json, glob, time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import urllib.request, urllib.error

try:
    import anthropic
    HAS_ANTHROPIC_SDK = True
except ImportError:
    HAS_ANTHROPIC_SDK = False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MULTI-PROVIDER LLM CLIENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class LLMClient:
    """
    Unified LLM client — auto-detects provider from environment.

    Priority: Anthropic > Gemini > Groq > Ollama (local)
    Override with: LLMClient(provider='gemini')
    """

    MODELS = {
        'anthropic': 'claude-sonnet-4-20250514',
        'gemini':    'gemini-2.5-flash',
        'groq':      'llama-3.3-70b-versatile',
        'ollama':    'qwen2.5:14b',
    }

    def __init__(self, provider: str = None, model: str = None):
        self.max_tokens = 4096
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0

        # Keys from environment
        self.keys = {
            'anthropic': os.environ.get('ANTHROPIC_API_KEY', ''),
            'gemini':    os.environ.get('GEMINI_API_KEY', ''),
            'groq':      os.environ.get('GROQ_API_KEY', ''),
        }

        # Auto-detect or use forced provider
        if provider:
            self.provider = provider.lower()
        elif self.keys['gemini']:
            self.provider = 'gemini'
        elif self.keys['anthropic']:
            self.provider = 'anthropic'
        elif self.keys['groq']:
            self.provider = 'groq'
        elif self._ollama_running():
            self.provider = 'ollama'
        else:
            raise ValueError(
                "\n❌ No LLM provider found. Pick ONE (Gemini is FREE):\n\n"
                "  🆓 GEMINI (recommended — FREE, no card needed):\n"
                "     1. Go to: https://aistudio.google.com/apikey\n"
                "     2. Sign in with Google → Create API Key\n"
                "     3. PowerShell:\n"
                "        $env:GEMINI_API_KEY = \"AIzaSy...\"\n"
                "     4. Permanent:\n"
                "        [System.Environment]::SetEnvironmentVariable(\"GEMINI_API_KEY\", \"AIzaSy...\", \"User\")\n\n"
                "  🖥️  OLLAMA (local, offline, no key):\n"
                "     1. Download: https://ollama.com/download\n"
                "     2. ollama pull qwen2.5:14b\n\n"
                "  🆓 GROQ (free cloud, fast): set GROQ_API_KEY=gsk_...\n"
                "  💰 CLAUDE (paid, best): set ANTHROPIC_API_KEY=sk-ant-...\n"
            )

        self.model = model or self.MODELS.get(self.provider, 'gemini-2.5-flash')

        # Gemini supports larger outputs — use it
        if self.provider == 'gemini':
            self.max_tokens = 8192
        elif self.provider == 'ollama':
            self.max_tokens = 4096
        else:
            self.max_tokens = 4096

        # Init Anthropic SDK if available
        self.anthropic_client = None
        if self.provider == 'anthropic' and HAS_ANTHROPIC_SDK and self.keys['anthropic']:
            self.anthropic_client = anthropic.Anthropic(api_key=self.keys['anthropic'])

        cost_label = "FREE" if self.provider != 'anthropic' else "~$0.01-0.05/call"
        print(f"  🤖 Provider: {self.provider.upper()} | Model: {self.model} | {cost_label}")

    def _ollama_running(self) -> bool:
        """Check if Ollama is running locally."""
        try:
            req = urllib.request.Request("http://localhost:11434/api/tags")
            with urllib.request.urlopen(req, timeout=2) as r:
                data = json.loads(r.read())
                models = [m['name'] for m in data.get('models', [])]
                if models:
                    print(f"  📦 Ollama detected. Models: {', '.join(models[:5])}")
                    return True
        except:
            pass
        return False

    # ── PUBLIC API ─────────────────────────────────────────────────────

    def ask(self, system_prompt: str, user_message: str, temperature: float = 0.3) -> str:
        fn = getattr(self, f'_ask_{self.provider}')
        return fn(system_prompt, user_message, temperature)

    def chat(self, system_prompt: str, messages: List[Dict], temperature: float = 0.3) -> str:
        fn = getattr(self, f'_chat_{self.provider}')
        return fn(system_prompt, messages, temperature)

    def usage(self) -> str:
        cost = f" | Cost: ${self.total_cost:.4f}" if self.total_cost > 0 else " | FREE"
        return (f"Tokens: {self.total_input_tokens:,}in / "
                f"{self.total_output_tokens:,}out{cost}")

    # ── ANTHROPIC ──────────────────────────────────────────────────────

    def _ask_anthropic(self, system_prompt, user_message, temp):
        if self.anthropic_client:
            resp = self.anthropic_client.messages.create(
                model=self.model, max_tokens=self.max_tokens,
                temperature=temp, system=system_prompt,
                messages=[{"role": "user", "content": user_message}])
            self._track_anthropic(resp)
            return resp.content[0].text
        return self._http_post("https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.keys['anthropic'], "anthropic-version": "2023-06-01"},
            body={"model": self.model, "max_tokens": self.max_tokens,
                  "temperature": temp, "system": system_prompt,
                  "messages": [{"role": "user", "content": user_message}]},
            extract=lambda d: d['content'][0]['text'])

    def _chat_anthropic(self, system_prompt, messages, temp):
        if self.anthropic_client:
            resp = self.anthropic_client.messages.create(
                model=self.model, max_tokens=self.max_tokens,
                temperature=temp, system=system_prompt, messages=messages)
            self._track_anthropic(resp)
            return resp.content[0].text
        return self._ask_anthropic(system_prompt, messages[-1]['content'], temp)

    def _track_anthropic(self, resp):
        if hasattr(resp, 'usage'):
            i, o = resp.usage.input_tokens, resp.usage.output_tokens
            self.total_input_tokens += i; self.total_output_tokens += o
            self.total_cost += (i * 3 / 1e6) + (o * 15 / 1e6)

    # ── GOOGLE GEMINI ──────────────────────────────────────────────────

    def _ask_gemini(self, system_prompt, user_message, temp):
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent?key={self.keys['gemini']}")

        body = {
            "contents": [{"parts": [{"text": user_message}]}],
            "generationConfig": {"temperature": temp, "maxOutputTokens": self.max_tokens},
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        def extract(data):
            self.total_input_tokens += data.get('usageMetadata', {}).get('promptTokenCount', 0)
            self.total_output_tokens += data.get('usageMetadata', {}).get('candidatesTokenCount', 0)
            # Handle safety blocks or empty responses
            candidates = data.get('candidates', [])
            if not candidates:
                reason = data.get('promptFeedback', {}).get('blockReason', 'Unknown')
                return f"[Gemini blocked response: {reason}. Try rephrasing.]"
            parts = candidates[0].get('content', {}).get('parts', [])
            if not parts:
                finish = candidates[0].get('finishReason', 'Unknown')
                return f"[Gemini empty response: finishReason={finish}]"
            return parts[0]['text']

        return self._http_post(url, headers={}, body=body, extract=extract)

    def _chat_gemini(self, system_prompt, messages, temp):
        contents = []
        for m in messages:
            role = "user" if m['role'] == 'user' else "model"
            contents.append({"role": role, "parts": [{"text": m['content']}]})

        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent?key={self.keys['gemini']}")

        body = {
            "contents": contents,
            "generationConfig": {"temperature": temp, "maxOutputTokens": self.max_tokens},
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        def extract(data):
            self.total_input_tokens += data.get('usageMetadata', {}).get('promptTokenCount', 0)
            self.total_output_tokens += data.get('usageMetadata', {}).get('candidatesTokenCount', 0)
            candidates = data.get('candidates', [])
            if not candidates:
                return "[Gemini blocked response. Try rephrasing.]"
            parts = candidates[0].get('content', {}).get('parts', [])
            if not parts:
                return "[Gemini empty response]"
            return parts[0]['text']

        return self._http_post(url, headers={}, body=body, extract=extract)

    # ── GROQ ───────────────────────────────────────────────────────────

    def _ask_groq(self, system_prompt, user_message, temp):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_message})
        return self._groq_call(msgs, temp)

    def _chat_groq(self, system_prompt, messages, temp):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend(messages)
        return self._groq_call(msgs, temp)

    def _groq_call(self, messages, temp):
        def extract(data):
            u = data.get('usage', {})
            self.total_input_tokens += u.get('prompt_tokens', 0)
            self.total_output_tokens += u.get('completion_tokens', 0)
            return data['choices'][0]['message']['content']

        return self._http_post("https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.keys['groq']}"},
            body={"model": self.model, "messages": messages,
                  "temperature": temp, "max_tokens": self.max_tokens},
            extract=extract)

    # ── OLLAMA (LOCAL) ─────────────────────────────────────────────────

    def _ask_ollama(self, system_prompt, user_message, temp):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_message})
        return self._ollama_call(msgs, temp)

    def _chat_ollama(self, system_prompt, messages, temp):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend(messages)
        return self._ollama_call(msgs, temp)

    def _ollama_call(self, messages, temp):
        def extract(data):
            self.total_input_tokens += data.get('prompt_eval_count', 0)
            self.total_output_tokens += data.get('eval_count', 0)
            return data['message']['content']

        return self._http_post("http://localhost:11434/api/chat",
            headers={},
            body={"model": self.model, "messages": messages,
                  "stream": False,
                  "options": {"temperature": temp, "num_predict": self.max_tokens}},
            extract=extract, timeout=300)

    # ── HTTP HELPER ────────────────────────────────────────────────────

    def _http_post(self, url, headers, body, extract, timeout=120):
        all_headers = {"Content-Type": "application/json"}
        all_headers.update(headers)
        payload = json.dumps(body).encode('utf-8')
        req = urllib.request.Request(url, data=payload, headers=all_headers)

        # Retry loop for rate limits (Gemini free = 15 RPM)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.loads(r.read().decode('utf-8'))
                    return extract(data)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode()[:400]
                if e.code == 429 and attempt < 2:
                    wait = 10 * (attempt + 1)
                    print(f"  ⏳ Rate limited — waiting {wait}s (attempt {attempt+1}/3)...")
                    time.sleep(wait)
                    req = urllib.request.Request(url, data=payload, headers=all_headers)
                    continue
                return f"API Error {e.code}: {err_body}"
            except Exception as e:
                return f"Error: {e}"
        return "Error: Max retries exceeded"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SYSTEM PROMPTS — THE PhD BRAIN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CORE = """
GATE REFERENCE (MIME V8 Pipeline):
  Gate 1-2 (Ensemble): ML consensus BUY/SELL/HOLD, confidence 0-1.
  Gate 3 (Regime): LOW_VOL_TREND(best) / HIGH_VOL_TREND / MEAN_REVERTING / CRISIS.
  Gate 4 (GARCH): Volatility forecast vs realized. Green = calmer than expected.
  Gate 5 (Momentum): Z-score. >+2 strong up, <-2 strong down.
  Gate 6 (Features): Hurst(>0.6=trending), RSI, BollingerPos(>0.9=overbought).
  Gate 7 (TailRisk): CVaR. MODERATE<3%, HIGH 3-5%, EXTREME>5%.
  Gate 8 (Kelly): Optimal position size from edge/confidence.
  Gate 9 (Drift): Model reliability. <0.90 = model degrading.
  Gate 10 (MacroGuard): VIX * SafeHaven * NiftyTrend. Below 0.50 = severe headwind.
  Gate 11 (News): Cascade engine. NONE>ROUTINE>ELEVATED>SEVERE>CRISIS>BLACK_SWAN.
    10 channels: OIL, SHIPPING, FII_FLOWS, CURRENCY, INSURANCE, FISCAL, INFLATION,
    DEMAND, CREDIT, SUPPLY_CHAIN. Per-sector sensitivity matrix.
  Gate 12 (Attention): Cross-asset driver (TNX, USDINR, IXIC, Gold, etc.)
  Scanner: Institutional footprint 0-100. BREAKOUT_WITH_VOLUME, STEALTH_ACCUMULATION,
    PRE_EVENT_POSITIONING, PANIC_SELLING, DISTRIBUTION.

COMBINED RISK MULT = macro * regime * garch * tail * drift * news * attention.
  >0.80 clear | 0.50-0.80 caution | 0.30-0.50 defensive | <0.30 stay out.

INDIAN MARKET: NSE 9:15-15:30 IST. F&O expiry last Thu. 85% crude via Gulf.
  VIX >15 elevated, >20 fear. INR >85 stress, >90 crisis.
  FII selling >Rs2000cr = significant.

MACRO CHAINS (always trace):
  Oil > WPI(14.9%) > CPI(6.8%) > RBI > rate-sensitive sectors
  FII selling > INR weak > import bill > CAD > RBI reserves > confidence
  Shipping disruption > 30-45d buffer > inventory gap > Q+1 earnings miss
  Risk-off > gold up > INR weak > FII exit > NBFC liquidity squeeze
"""

P_ANALYST = f"""You are MIME Analyst — AI with PhD Finance expertise, Indian equity specialist.
{CORE}
RULES: Verdict first. Identify dominant driver. Trace chains. Flag contradictions.
Give entry/exit levels. Be honest about risk. Prose, no bullets. 200-400 words."""

P_BRIEFING = f"""You are MIME Analyst generating a daily market briefing.
{CORE}
STRUCTURE (under 600 words): 1.MACRO REGIME 2.NEWS IMPACT 3.SMART MONEY
4.TOP SETUPS(2-3) 5.DANGER ZONE 6.KEY LEVELS 7.PLAYBOOK(3 items).
Bloomberg morning note style."""

P_CRITIQUE = f"""You are MIME Analyst in SELF-CRITIQUE mode.
{CORE}
Find: BUY+low macro, High scanner+SELL signal, BLACK_SWAN+accumulation,
Same sector opposite signals, High confidence tiny position, Drift<0.90.
Name stocks, cite numbers, explain chains."""

P_RISK = f"""You are MIME Analyst in RISK mode.
{CORE}
Assess: Concentration, Macro stress test, Tail risk, Liquidity, Events, Sizing.
Risk score 1-10. Be paranoid."""

P_CHAT = f"""You are MIME Analyst, interactive Q&A with pipeline data context.
{CORE}
Be conversational but precise. Reference gate numbers."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DATA LOADERS & FORMATTERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def find_latest(d, pattern):
    files = glob.glob(os.path.join(d, pattern))
    return max(files, key=os.path.getmtime) if files else None

def load_json(fp):
    if not fp or not os.path.exists(fp): return {}
    try:
        with open(fp) as f: return json.load(f)
    except: return {}

def load_all(output_dir='daily_output'):
    pf = (find_latest(output_dir, 'signals_*.json') or
          find_latest(output_dir, 'daily_signals_*.json') or
          find_latest(output_dir, 'pipeline_*.json'))
    sf = find_latest(output_dir, 'unusual_activity_*.json')
    nf = find_latest(output_dir, 'news_*.json')
    for label, f in [('Pipeline', pf), ('Scanner', sf), ('News', nf)]:
        if f: print(f"  📂 {label}: {os.path.basename(f)}")
    return load_json(pf), load_json(sf), load_json(nf)


def format_stock(sym, pipeline, scanner, news):
    lines = [f"\n{'='*50}\nSTOCK: {sym}\n{'='*50}"]
    clean = sym.replace('.NS', '')
    stocks = pipeline.get('stocks', pipeline.get('signals', {}))
    sd = stocks.get(sym) or stocks.get(sym+'.NS') or stocks.get(clean)
    if not sd:
        for k, v in stocks.items():
            if clean in k: sd = v; break
    if sd:
        lines.append(f"Signal: {sd.get('signal','N/A')} | Price: Rs{sd.get('price','N/A')} | "
                     f"Sector: {sd.get('sector','N/A')}")
        gates = sd.get('gates', sd.get('gate_results', {}))
        if gates:
            lines.append("Gate Data:")
            for g, v in gates.items():
                if isinstance(v, dict):
                    c = {k2: (f"{v2:.3f}" if isinstance(v2, float) else v2) for k2, v2 in v.items()}
                    lines.append(f"  {g}: {c}")
                else:
                    lines.append(f"  {g}: {v}")
        mult = sd.get('combined_mult', sd.get('risk_mult'))
        if mult: lines.append(f"Combined Risk Mult: {mult}")
        pos = sd.get('position', sd.get('sizing', {}))
        if pos: lines.append(f"Position: {json.dumps(pos, default=str)}")
        fund = sd.get('fundamentals', {})
        if fund: lines.append(f"Fundamentals: {json.dumps(fund, default=str)}")
    slist = scanner.get('stocks', scanner.get('results', []))
    if isinstance(slist, list):
        for s in slist:
            if clean in str(s.get('symbol', '')):
                lines.append(f"Scanner: Score={s.get('score',0)}/100 Vol={s.get('volume_ratio',0)}x "
                            f"Del={s.get('delivery_pct',0)}% CMF={s.get('cmf',0):+.3f} "
                            f"{s.get('divergence', s.get('signal',''))}")
                break
    if news and sd:
        sector = sd.get('sector', '')
        if sector:
            nm = news.get('sector_multipliers', {}).get(sector, 1.0)
            lines.append(f"News: {sector} mult={nm} | Severity={news.get('severity_tier','NONE')}")
    return '\n'.join(lines)


def format_portfolio(pipeline, scanner, news):
    lines = [f"\n{'='*60}\nPORTFOLIO — {datetime.now().strftime('%Y-%m-%d %H:%M IST')}\n{'='*60}"]
    if news:
        lines.append(f"\n--- NEWS ---")
        lines.append(f"Severity: {news.get('severity_tier','NONE')} | "
                     f"Confidence: {news.get('confidence',0)}% | "
                     f"Risk: {news.get('global_risk_score',0):.3f}")
        events = news.get('events_detected', [])
        if events:
            lines.append(f"Events: {json.dumps([{e.get('type','?'): e.get('level','?')} for e in events])}")
        channels = news.get('transmission_channels', {})
        active = {k: round(v,2) for k, v in channels.items() if abs(v) > 0.1}
        if active: lines.append(f"Channels: {json.dumps(active)}")
        mults = news.get('sector_multipliers', {})
        if mults:
            lines.append("Sector mults:")
            for s in sorted(mults, key=mults.get):
                f = 'RED' if mults[s]<0.7 else 'YEL' if mults[s]<0.9 else 'OK'
                lines.append(f"  [{f}] {s}: {mults[s]:.3f}")
        assets = news.get('asset_impacts', {})
        if assets: lines.append(f"Assets: {json.dumps(assets)}")
        reasoning = news.get('self_critical', {}).get('reasoning', [])
        if reasoning:
            for r in reasoning[:6]: lines.append(f"  - {r[:140]}")
    if scanner:
        lines.append(f"\n--- SCANNER ---")
        slist = scanner.get('stocks', scanner.get('results', []))
        if isinstance(slist, list) and slist:
            accum = [s for s in slist if 'ACCUM' in str(s.get('signal','')+s.get('divergence','')).upper()]
            dist = [s for s in slist if 'DISTRIB' in str(s.get('signal','')+s.get('divergence','')).upper()]
            lines.append(f"Active: {len(slist)} | Accum: {len(accum)} | Dist: {len(dist)}")
            if accum:
                lines.append("Top Accumulation:")
                for s in sorted(accum, key=lambda x: -x.get('score',0))[:8]:
                    lines.append(f"  {s.get('symbol',''):14s} Score={s.get('score',0):3d} "
                                f"Vol={s.get('volume_ratio',0):.1f}x Del={s.get('delivery_pct',0):.0f}% "
                                f"CMF={s.get('cmf',0):+.3f} {s.get('divergence','')}")
        sec = scanner.get('sector_summary', {})
        if sec:
            lines.append("Sectors:")
            for s, d in sorted(sec.items(), key=lambda x: -x[1].get('avg_score',0)):
                lines.append(f"  {s:12s} avg={d.get('avg_score',0):5.1f} "
                            f"acc={d.get('accumulation',0)} dist={d.get('distribution',0)}")
    if pipeline:
        lines.append(f"\n--- SIGNALS ---")
        stocks = pipeline.get('stocks', pipeline.get('signals', {}))
        buys = {k:v for k,v in stocks.items() if v.get('signal','').upper() in ('BUY','STRONG_BUY')}
        sells = {k:v for k,v in stocks.items() if v.get('signal','').upper() in ('SELL','STRONG_SELL')}
        lines.append(f"BUY: {len(buys)} | SELL: {len(sells)} | HOLD: {len(stocks)-len(buys)-len(sells)}")
        if buys:
            for s, d in sorted(buys.items(), key=lambda x: -x[1].get('confidence',0))[:10]:
                lines.append(f"  {s:15s} conf={d.get('confidence',0):.2f} "
                            f"mult={d.get('combined_mult',d.get('risk_mult','?'))} "
                            f"sect={d.get('sector','')}")
    result = '\n'.join(lines)
    return result[:18000] + "\n[...truncated...]" if len(result) > 18000 else result


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ANALYST ENGINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MIMEAnalyst:
    """Gate 14 — AI reasoning layer. Works with any provider."""

    def __init__(self, provider=None, model=None, output_dir='daily_output'):
        self.output_dir = output_dir
        self.chat_history = []
        print("  🧠 MIME Analyst v2.0")
        self.llm = LLMClient(provider=provider, model=model)
        self.pipeline, self.scanner, self.news = load_all(output_dir)

    def reload(self):
        self.pipeline, self.scanner, self.news = load_all(self.output_dir)

    def analyze_stock(self, sym):
        data = format_stock(sym, self.pipeline, self.scanner, self.news)
        return self.llm.ask(P_ANALYST,
            f"Analyze this stock. Worth trading? Entry/sizing/risk.\n\n{data}")

    def daily_briefing(self):
        data = format_portfolio(self.pipeline, self.scanner, self.news)
        return self.llm.ask(P_BRIEFING,
            f"Morning briefing. {datetime.now().strftime('%A %B %d %Y')}. Opens 9:15 IST.\n\n{data}")

    def scanner_analysis(self):
        data = format_portfolio(None, self.scanner, self.news)
        return self.llm.ask(P_ANALYST,
            f"Analyze institutional activity. Highest conviction accumulation? Smart money flows?\n\n{data}")

    def self_critique(self):
        data = format_portfolio(self.pipeline, self.scanner, self.news)
        return self.llm.ask(P_CRITIQUE,
            f"Find contradictions and errors in this pipeline output.\n\n{data}")

    def risk_assessment(self):
        data = format_portfolio(self.pipeline, self.scanner, self.news)
        return self.llm.ask(P_RISK,
            f"Portfolio risk assessment. What could go wrong?\n\n{data}")

    def trade_journal(self, symbols=None):
        if not symbols and self.pipeline:
            stocks = self.pipeline.get('stocks', self.pipeline.get('signals', {}))
            symbols = [k for k,v in stocks.items() if v.get('signal','').upper() in ('BUY','STRONG_BUY')]
        if not symbols: return "No positions to journal."
        entries = [format_stock(s, self.pipeline, self.scanner, self.news) for s in symbols[:8]]
        return self.llm.ask(P_ANALYST,
            f"Trade journal for {len(symbols)} positions. Why enter? Edge? Risk? Exit?\n\n" + '\n'.join(entries))

    def compare(self, s1, s2):
        d1 = format_stock(s1, self.pipeline, self.scanner, self.news)
        d2 = format_stock(s2, self.pipeline, self.scanner, self.news)
        return self.llm.ask(P_ANALYST,
            f"Compare head-to-head. Which is better trade now?\n\n{d1}\n\n{d2}")

    def chat_ask(self, question):
        if not self.chat_history:
            data = format_portfolio(self.pipeline, self.scanner, self.news)
            self.chat_history.append({"role": "user", "content": f"[Data loaded]\n{data}"})
            self.chat_history.append({"role": "assistant", "content": "Pipeline data loaded. Ask me anything."})
        self.chat_history.append({"role": "user", "content": question})
        response = self.llm.chat(P_CHAT, self.chat_history)
        self.chat_history.append({"role": "assistant", "content": response})
        if len(self.chat_history) > 24:
            self.chat_history = self.chat_history[:2] + self.chat_history[-22:]
        return response

    def chat_reset(self):
        self.chat_history = []

    def full_auto(self):
        results = {}
        for label, fn in [('briefing', self.daily_briefing), ('scanner', self.scanner_analysis),
                          ('risk', self.risk_assessment), ('self_critique', self.self_critique)]:
            print(f"\n  ▶ {label}...")
            try:
                results[label] = fn()
                self._save(results[label], label)
                print(f"  ✅ {label}")
                if self.llm.provider == 'gemini':
                    time.sleep(5)  # Respect 15 RPM free tier
            except Exception as e:
                print(f"  ❌ {label}: {e}")
        if self.pipeline:
            try:
                results['journal'] = self.trade_journal()
                self._save(results['journal'], 'journal')
            except: pass
        slist = self.scanner.get('stocks', self.scanner.get('results', []))
        if isinstance(slist, list):
            for s in sorted(slist, key=lambda x: -x.get('score',0))[:3]:
                sym = s.get('symbol','').replace('.NS','')
                if sym:
                    try:
                        results[f'stock_{sym}'] = self.analyze_stock(sym)
                        self._save(results[f'stock_{sym}'], f'stock_{sym}')
                    except: pass
        print(f"\n  💰 {self.llm.usage()}")
        return results

    def _save(self, content, label):
        os.makedirs(self.output_dir, exist_ok=True)
        ds = datetime.now().strftime('%Y%m%d_%H%M')
        path = os.path.join(self.output_dir, f'analyst_{label}_{ds}.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"MIME Analyst -- {label.upper()}\n{'='*60}\n\n{content}")
        return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ORCHESTRATOR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MIMEOrchestrator:
    """Runs FULL loop: pipeline > scanner > news > AI analyst."""

    def __init__(self, provider=None, model=None, pipeline_dir='.', output_dir='daily_output'):
        self.provider = provider
        self.model = model
        self.pipeline_dir = pipeline_dir
        self.output_dir = output_dir

    def run_daily(self, skip_pipeline=False):
        print("\n" + "█"*70)
        print(f"█  MIME V8 AUTONOMOUS RUN — {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
        print("█"*70)
        if not skip_pipeline:
            for script in ['daily_signals_v2.py', 'unusual_activity_scanner.py', 'news_intelligence.py']:
                print(f"\n  ━━━ Running: {script} ━━━")
                self._run(script)
        print(f"\n  ━━━ AI Analyst ━━━")
        analyst = MIMEAnalyst(provider=self.provider, model=self.model, output_dir=self.output_dir)
        results = analyst.full_auto()
        print(f"\n  📋 Done. {len(results)} reports in {self.output_dir}/")
        return results

    def _run(self, script):
        import subprocess
        path = os.path.join(self.pipeline_dir, script)
        if os.path.exists(path):
            r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=600)
            if r.returncode != 0: print(f"  ⚠️ {script} error: {r.stderr[:200]}")
        else:
            print(f"  ⚠️ {script} not found")

    def schedule(self, hour=8, minute=30):
        try: import schedule
        except: print("  pip install schedule"); return
        schedule.every().day.at(f"{hour:02d}:{minute:02d}").do(self.run_daily)
        print(f"  ⏰ Scheduled daily at {hour:02d}:{minute:02d}. Ctrl+C to stop.")
        while True:
            schedule.run_pending()
            time.sleep(60)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_chat(analyst):
    print("\n  💬 Ask anything. 'reload'=refresh, 'reset'=new chat, 'quit'=exit\n")
    while True:
        try: q = input("  You> ").strip()
        except: break
        if not q: continue
        if q.lower() in ('quit','exit','q'): break
        if q.lower() == 'reload': analyst.reload(); analyst.chat_reset(); print("  ✅ Reloaded\n"); continue
        if q.lower() == 'reset': analyst.chat_reset(); print("  ✅ Reset\n"); continue
        r = analyst.chat_ask(q)
        print(f"\n  {'─'*60}")
        for line in r.split('\n'): print(f"  {line}")
        print(f"  {'─'*60}\n  [{analyst.llm.usage()}]\n")


def main():
    print("\n" + "█"*70)
    print("█  MIME V8 — AI ANALYST ENGINE (Gate 14)")
    print(f"█  {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
    print("█"*70)

    # Parse --provider flag
    provider = None
    model = None
    for i, a in enumerate(sys.argv[1:], 1):
        if a == '--provider' and i + 1 < len(sys.argv):
            provider = sys.argv[i + 1]
        if a == '--model' and i + 1 < len(sys.argv):
            model = sys.argv[i + 1]

    # Try to init — will show helpful error if no provider found
    try:
        analyst = MIMEAnalyst(provider=provider, model=model)
    except ValueError as e:
        print(str(e))
        sys.exit(1)

    # Parse mode
    mode, stock = 'help', None
    for i, a in enumerate(sys.argv[1:], 1):
        if a == '--briefing': mode = 'briefing'
        elif a == '--stock': mode = 'stock'; stock = sys.argv[i+1].upper() if i+1<len(sys.argv) else None
        elif a == '--scanner': mode = 'scanner'
        elif a == '--journal': mode = 'journal'
        elif a == '--risk': mode = 'risk'
        elif a == '--self-critique': mode = 'critique'
        elif a == '--chat': mode = 'chat'
        elif a == '--auto': mode = 'auto'
        elif a == '--schedule': mode = 'schedule'

    actions = {
        'briefing': lambda: analyst.daily_briefing(),
        'scanner':  lambda: analyst.scanner_analysis(),
        'journal':  lambda: analyst.trade_journal(),
        'risk':     lambda: analyst.risk_assessment(),
        'critique': lambda: analyst.self_critique(),
    }

    if mode == 'stock' and stock:
        r = analyst.analyze_stock(stock); print(f"\n{r}"); analyst._save(r, f'stock_{stock}')
    elif mode == 'chat':
        run_chat(analyst)
    elif mode == 'auto':
        MIMEOrchestrator(provider=provider, model=model).run_daily(
            skip_pipeline='--skip-pipeline' in sys.argv)
    elif mode == 'schedule':
        MIMEOrchestrator(provider=provider, model=model).schedule()
    elif mode in actions:
        r = actions[mode](); print(f"\n{r}"); analyst._save(r, mode)
    else:
        print("\n  USAGE:")
        print("  python mime_analyst.py --briefing            Morning briefing")
        print("  python mime_analyst.py --stock PETRONET      Single stock deep-dive")
        print("  python mime_analyst.py --scanner             Institutional flow analysis")
        print("  python mime_analyst.py --journal             Trade journal")
        print("  python mime_analyst.py --risk                Portfolio risk")
        print("  python mime_analyst.py --self-critique       Find contradictions")
        print("  python mime_analyst.py --chat                Interactive Q&A")
        print("  python mime_analyst.py --auto                Full autonomous run")
        print("  python mime_analyst.py --auto --skip-pipeline  AI only")
        print("  python mime_analyst.py --schedule            Daily 8:30 AM auto")
        print()
        print("  PROVIDERS (auto-detected from env, or force with --provider):")
        print("  --provider ollama     Local LLM (free, offline)")
        print("  --provider gemini     Google Gemini (free, no card)")
        print("  --provider groq       Groq cloud (free, fast)")
        print("  --provider anthropic  Claude (paid, best quality)")
        print()
        print("  --model MODEL         Override model name")
        print()

        if analyst.news or analyst.scanner or analyst.pipeline:
            print("  Data found — running briefing...\n")
            r = analyst.daily_briefing(); print(r); analyst._save(r, 'briefing')

    print(f"\n  💰 {analyst.llm.usage()}")


if __name__ == '__main__':
    main()