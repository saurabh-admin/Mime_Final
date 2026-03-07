#!/usr/bin/env python3
"""
news_intelligence.py — MIME V8 Gate 12: Global News Intelligence Engine

Scans world news for:
  1. POLICY:    Tariffs, safeguard duties, interest rates, regulations, subsidies
  2. TRADE:     Import/export shifts, supply chain disruption, FTA deals, sanctions
  3. CONFLICT:  Wars, military ops, regional tensions, oil route threats
  4. SENTIMENT: Institutional flows, analyst upgrades/downgrades, risk-on/risk-off
  5. MACRO:     GDP, inflation, employment, central bank actions, currency moves

Outputs per-sector risk multipliers that feed into MacroGuard v3.5.

Usage:
    # Standalone
    python news_intelligence.py

    # Integration with daily_signals_v2.py
    from news_intelligence import NewsIntelligenceEngine
    engine = NewsIntelligenceEngine()
    report = engine.run()
    sector_mult = report['sector_multipliers']['IT']  # 0.0 to 1.0
"""

import re
import math
import json
import os
import time
import hashlib
from datetime import datetime, timedelta
from collections import defaultdict
from urllib.request import urlopen, Request
from urllib.error import URLError
import warnings
warnings.filterwarnings('ignore')

# Optional: better sentiment
try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False

try:
    import xml.etree.ElementTree as ET
    HAS_XML = True
except:
    HAS_XML = False


# ============================================================
# CONFIGURATION
# ============================================================

CACHE_DIR = 'data_cache/news'
CACHE_TTL = 3600  # 1 hour cache

# Sector definitions (must match daily_signals_v2.py SECTORS)
SECTORS = [
    'Banking', 'IT', 'Energy', 'Metals', 'Auto', 'Pharma',
    'FMCG', 'FinServ', 'Infra', 'Consumer', 'Chemicals',
    'Defence', 'Telecom', 'Travel',
]

# ============================================================
# NEWS SOURCES — RSS feeds (no API keys needed)
# ============================================================

RSS_FEEDS = {
    # ── Tier 1: PRIMARY SOURCES (high credibility, weight 2.0) ──
    # These are direct institutional/exchange feeds — most reliable
    'investing_markets': 'https://www.investing.com/rss/news_25.rss',       # Stock markets
    'investing_economy': 'https://www.investing.com/rss/news_14.rss',       # Economy
    'investing_commodities': 'https://www.investing.com/rss/news_11.rss',   # Commodities
    'investing_forex': 'https://www.investing.com/rss/news_1.rss',          # Forex/Currency
    'investing_analysis': 'https://www.investing.com/rss/news_1061.rss',    # Analyst ratings
    'investing_all': 'https://www.investing.com/rss/news.rss',              # All news

    # ── Tier 2: INDIA FINANCIAL (credibility weight 1.5) ──
    'et_default': 'https://economictimes.indiatimes.com/rssfeedsdefault.cms',
    'et_markets': 'https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms',
    'et_economy': 'https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms',
    'mc_latest': 'https://www.moneycontrol.com/rss/latestnews.xml',
    'mc_markets': 'https://www.moneycontrol.com/rss/marketreports.xml',
    'mc_business': 'https://www.moneycontrol.com/rss/business.xml',
    'bs_home': 'https://www.business-standard.com/rss/home_page_top_stories.rss',
    'bs_markets': 'https://www.business-standard.com/rss/markets-106.rss',
    'bs_economy': 'https://www.business-standard.com/rss/economy-102.rss',

    # ── Tier 3: SUPPLEMENTARY (credibility weight 1.0) ──
    'livemint': 'https://www.livemint.com/rss/markets',
    'ndtv_business': 'https://feeds.feedburner.com/ndtvprofit-latest',
    'seekingalpha': 'https://seekingalpha.com/market_currents.xml',
    'finviz': 'https://finviz.com/news_feed.ashx',

    # ── REMOVED (dead/unreliable in 2026): ──
    # reuters_world/business — discontinued RSS in 2024
    # reuters_commodities — dead endpoint
    # wto_news — last update 2023
}

# Source credibility tiers (weight multiplier for sentiment scoring)
SOURCE_CREDIBILITY = {
    # Tier 1: Institutional / Exchange / Wire services
    'investing_markets': 2.0, 'investing_economy': 2.0, 'investing_commodities': 2.0,
    'investing_forex': 2.0, 'investing_analysis': 2.0, 'investing_all': 1.8,
    # Tier 2: Major Indian financial media
    'et_default': 1.5, 'et_markets': 1.5, 'et_economy': 1.5,
    'mc_latest': 1.5, 'mc_markets': 1.5, 'mc_business': 1.5,
    'bs_home': 1.5, 'bs_markets': 1.5, 'bs_economy': 1.5,
    # Tier 3: Supplementary
    'livemint': 1.0, 'ndtv_business': 1.0, 'seekingalpha': 1.2, 'finviz': 1.0,
    # Google News (mixed quality)
    'default': 0.8,
}

# Targeted Google News queries (backup — rate-limited, use with delay)
GOOGLE_NEWS_QUERIES = {
    'india_markets':   'india+stock+market+nifty',
    'rbi_policy':      'RBI+monetary+policy+rate',
    'trade_war':       'trade+war+tariff+2026',
    'oil_crisis':      'oil+price+crude+OPEC',
    'fii_flows':       'FII+FPI+flows+India',
    'conflict':        'military+conflict+war+escalation',
    'it_sector':       'india+IT+sector+technology',
    'commodities':     'commodity+prices+metals+oil',
}

# ============================================================
# SECTOR-KEYWORD MAPPING
# ============================================================

SECTOR_KEYWORDS = {
    'Banking': {
        'positive': [
            'credit growth', 'loan growth', 'rate cut', 'RBI easing', 'NPA decline',
            'bank profit', 'deposit growth', 'CASA ratio', 'rate hike pause',
            'banking reform', 'digital banking', 'UPI growth', 'bank upgrade',
        ],
        'negative': [
            'NPA spike', 'bad loans', 'rate hike', 'banking crisis', 'credit crunch',
            'bank fraud', 'RBI penalty', 'liquidity crisis', 'NBFC stress',
            'deposit flight', 'bank downgrade', 'moratorium', 'bank run',
        ],
        'entities': [
            'HDFC', 'ICICI', 'SBI', 'Kotak', 'Axis', 'RBI', 'bank', 'banking',
            'loan', 'credit', 'NPA', 'deposit', 'NBFC', 'fintech',
        ],
    },
    'IT': {
        'positive': [
            'tech spending', 'digital transformation', 'AI demand', 'cloud growth',
            'IT hiring', 'outsourcing deal', 'tech deal', 'AI investment',
            'rupee weakening', 'dollar strengthening', 'IT upgrade', 'tech rally',
        ],
        'negative': [
            'tech layoffs', 'IT recession', 'spending cuts', 'client downturn',
            'visa restrictions', 'H-1B', 'rupee strengthening', 'AI replacement',
            'tech selloff', 'NASDAQ crash', 'deal cancellation', 'margin pressure',
        ],
        'entities': [
            'TCS', 'Infosys', 'Wipro', 'HCL', 'Tech Mahindra', 'LTIM',
            'technology', 'software', 'IT services', 'NASDAQ', 'cloud',
            'artificial intelligence', 'outsourcing', 'digital',
        ],
    },
    'Energy': {
        'positive': [
            'oil price rise', 'gas price up', 'OPEC cut', 'energy demand',
            'refinery margin', 'GRM improve', 'fuel price hike', 'power demand',
            'renewable subsidy', 'solar growth', 'green energy', 'coal demand',
        ],
        'negative': [
            'oil price crash', 'OPEC increase', 'demand destruction', 'subsidy burden',
            'crude oversupply', 'refinery shutdown', 'energy crisis', 'power surplus',
            'coal import', 'gas glut', 'windfall tax', 'price cap',
        ],
        'entities': [
            'oil', 'crude', 'Brent', 'WTI', 'OPEC', 'gas', 'LNG', 'coal',
            'Reliance', 'ONGC', 'NTPC', 'power', 'energy', 'refinery',
            'petroleum', 'fuel', 'solar', 'wind', 'renewable',
        ],
    },
    'Metals': {
        'positive': [
            'steel price rise', 'metal demand', 'infrastructure spending',
            'safeguard duty', 'anti-dumping', 'import restriction', 'capacity cut',
            'China production cut', 'construction boom', 'metal rally',
            'copper demand', 'aluminium shortage', 'domestic steel demand',
        ],
        'negative': [
            'China dumping', 'steel oversupply', 'metal price crash', 'demand slowdown',
            'import surge', 'export restriction', 'carbon tax', 'CBAM',
            'mining ban', 'environmental regulation', 'commodity crash',
        ],
        'entities': [
            'steel', 'metal', 'JSW', 'Tata Steel', 'Jindal', 'SAIL',
            'aluminium', 'copper', 'zinc', 'iron ore', 'coking coal',
            'Hindalco', 'Vedanta', 'mining', 'smelter',
        ],
    },
    'Auto': {
        'positive': [
            'auto sales up', 'EV growth', 'vehicle demand', 'festive demand',
            'auto expo', 'new model launch', 'PLI auto', 'export order',
            'fuel efficiency', 'electric vehicle subsidy', 'scrappage policy',
        ],
        'negative': [
            'auto sales down', 'chip shortage', 'semiconductor shortage',
            'raw material cost', 'steel price hike', 'fuel price', 'emission norms',
            'auto recall', 'demand slowdown', 'inventory pile', 'EV fire',
        ],
        'entities': [
            'Maruti', 'Tata Motors', 'M&M', 'Mahindra', 'Hyundai', 'Eicher',
            'Hero', 'auto', 'car', 'vehicle', 'EV', 'electric vehicle',
            'two-wheeler', 'commercial vehicle', 'SUV',
        ],
    },
    'Pharma': {
        'positive': [
            'FDA approval', 'drug launch', 'patent win', 'pharma deal',
            'healthcare spending', 'generic demand', 'API export', 'CDMO growth',
            'clinical trial success', 'pharma upgrade', 'hospital expansion',
        ],
        'negative': [
            'FDA warning', 'drug recall', 'price control', 'DPCO',
            'patent cliff', 'clinical trial failure', 'import alert',
            'pharma fraud', 'generic competition', 'pricing pressure',
        ],
        'entities': [
            'pharma', 'drug', 'FDA', 'Sun Pharma', 'Dr Reddy', 'Cipla',
            'Apollo Hospital', 'Lupin', 'healthcare', 'hospital', 'API',
            'generic', 'vaccine', 'biotech', 'CDMO',
        ],
    },
    'FMCG': {
        'positive': [
            'consumption recovery', 'rural demand', 'monsoon good', 'festive demand',
            'premiumization', 'price hike pass', 'market share gain', 'distribution expand',
        ],
        'negative': [
            'rural slowdown', 'inflation', 'raw material cost', 'palm oil price',
            'demand weakness', 'FMCG downgrade', 'market share loss', 'monsoon deficit',
        ],
        'entities': [
            'FMCG', 'HUL', 'Hindustan Unilever', 'ITC', 'Nestle', 'Britannia',
            'Dabur', 'consumer goods', 'packaged food', 'personal care',
        ],
    },
    'FinServ': {
        'positive': [
            'AUM growth', 'insurance penetration', 'mutual fund inflow', 'SIP record',
            'market rally', 'wealth creation', 'credit growth', 'fintech adoption',
        ],
        'negative': [
            'market crash', 'AUM decline', 'redemption pressure', 'mis-selling',
            'regulatory tightening', 'SEBI crackdown', 'insurance claim',
        ],
        'entities': [
            'Bajaj Finance', 'Bajaj Finserv', 'mutual fund', 'insurance',
            'AMC', 'HDFC AMC', 'SBI Life', 'ICICI Prudential', 'SIP',
            'wealth management', 'microfinance', 'NBFC',
        ],
    },
    'Infra': {
        'positive': [
            'infrastructure spending', 'capex', 'highway award', 'railway expansion',
            'smart city', 'real estate boom', 'cement demand', 'housing demand',
            'government spending', 'PLI scheme', 'construction boom',
        ],
        'negative': [
            'capex cut', 'project delay', 'land acquisition', 'environmental clearance',
            'cement oversupply', 'real estate slowdown', 'infrastructure bottleneck',
        ],
        'entities': [
            'L&T', 'Ultratech', 'DLF', 'Adani', 'infrastructure', 'cement',
            'construction', 'real estate', 'highway', 'railway', 'metro',
            'housing', 'smart city', 'port', 'airport',
        ],
    },
    'Consumer': {
        'positive': [
            'consumer spending', 'retail growth', 'lifestyle upgrade',
            'luxury demand', 'wedding season', 'gold demand', 'jewellery',
        ],
        'negative': [
            'consumer slowdown', 'discretionary cut', 'inflation pressure',
            'luxury tax', 'gold import duty', 'retail closure',
        ],
        'entities': [
            'Titan', 'Asian Paints', 'Pidilite', 'Havells', 'Dixon',
            'Trent', 'Polycab', 'consumer', 'retail', 'lifestyle',
            'jewellery', 'paint', 'electronics',
        ],
    },
    'Chemicals': {
        'positive': [
            'chemical demand', 'specialty chemical', 'agrochemical export',
            'China+1 sourcing', 'plant commissioning', 'API demand',
        ],
        'negative': [
            'China dumping chemicals', 'oversupply', 'margin compression',
            'environmental penalty', 'plant accident', 'chemical spill',
        ],
        'entities': [
            'chemical', 'SRF', 'PI Industries', 'Deepak Nitrite', 'Navin Fluorine',
            'agrochemical', 'specialty chemical', 'fluorine', 'dye',
        ],
    },
    'Defence': {
        'positive': [
            'defence order', 'military spending', 'make in India defence',
            'export order', 'weapon deal', 'HAL order', 'BEL order',
            'border tension', 'defence budget hike', 'indigenization',
        ],
        'negative': [
            'defence cut', 'order cancellation', 'import alternative',
            'peace treaty', 'de-escalation',
        ],
        'entities': [
            'HAL', 'BEL', 'defence', 'military', 'army', 'navy', 'air force',
            'missile', 'aircraft', 'radar', 'weapon', 'ammunition',
        ],
    },
    'Telecom': {
        'positive': [
            'tariff hike', 'ARPU increase', '5G rollout', 'subscriber growth',
            'spectrum allocation', 'data consumption', 'tower revenue',
        ],
        'negative': [
            'price war', 'ARPU decline', 'AGR dues', 'spectrum cost',
            'TRAI regulation', 'competition pressure', 'churn increase',
        ],
        'entities': [
            'Bharti Airtel', 'Jio', 'Vodafone', 'telecom', '5G',
            'spectrum', 'tower', 'ARPU', 'broadband',
        ],
    },
    'Travel': {
        'positive': [
            'tourism boom', 'air travel demand', 'hotel occupancy',
            'travel recovery', 'international flights', 'visa relaxation',
        ],
        'negative': [
            'flight cancellation', 'travel ban', 'pandemic', 'lockdown',
            'fuel surcharge', 'aviation crisis', 'travel restriction',
        ],
        'entities': [
            'IRCTC', 'IndiGo', 'Air India', 'hotel', 'tourism', 'airline',
            'travel', 'aviation', 'flight', 'railway', 'cruise',
        ],
    },
}

# ============================================================
# GLOBAL MACRO EVENT PATTERNS
# ============================================================

GLOBAL_EVENTS = {
    'CONFLICT_ESCALATION': {
        'keywords': [
            'military strike', 'war escalat', 'missile', 'invasion',
            'troops deployed', 'airstrikes', 'naval blockade', 'nuclear threat',
            'bombing', 'armed conflict', 'military operation', 'ceasefire breach',
            'military action', 'joint strike', 'retaliatory strike',
        ],
        'impact': -0.30,  # Severe bearish for broad market
        'sectors_amplified': ['Energy', 'Defence', 'Travel'],
        'sectors_benefited': ['Defence'],  # Conflict benefits defence
    },
    'TRADE_WAR': {
        'keywords': [
            'tariff impos', 'trade war', 'trade sanction', 'import ban',
            'export restriction', 'trade retali', 'dumping duty',
            'countervailing duty', 'trade dispute', 'protectionism',
        ],
        'impact': -0.15,
        'sectors_amplified': ['IT', 'Metals', 'Chemicals', 'Auto'],
        'sectors_benefited': [],
    },
    'RATE_CUT': {
        'keywords': [
            'rate cut', 'monetary easing', 'dovish', 'lower interest',
            'RBI cut', 'Fed cut', 'ECB cut', 'accommodative stance',
        ],
        'impact': +0.15,
        'sectors_amplified': ['Banking', 'FinServ', 'Infra', 'Auto'],
        'sectors_benefited': ['Banking', 'FinServ', 'Infra', 'Auto'],
    },
    'RATE_HIKE': {
        'keywords': [
            'rate hike', 'monetary tightening', 'hawkish', 'higher interest',
            'RBI hike', 'Fed hike', 'inflation concern', 'restrictive policy',
        ],
        'impact': -0.15,
        'sectors_amplified': ['Banking', 'FinServ', 'Infra', 'Auto'],
        'sectors_benefited': [],
    },
    'OIL_CRISIS': {
        'keywords': [
            'oil price surge', 'crude spike', 'oil supply disruption',
            'OPEC emergency', 'strait of hormuz', 'oil embargo', 'energy crisis',
            'oil shortage', 'fuel crisis', 'pipeline attack',
        ],
        'impact': -0.25,
        'sectors_amplified': ['Energy', 'Auto', 'FMCG', 'Travel'],
        'sectors_benefited': ['Energy'],  # Oil companies benefit
    },
    'STIMULUS': {
        'keywords': [
            'stimulus package', 'fiscal stimulus', 'infrastructure bill',
            'government spending', 'budget allocation', 'PLI scheme',
            'Make in India', 'economic package', 'relief package',
        ],
        'impact': +0.20,
        'sectors_amplified': ['Infra', 'Metals', 'Auto', 'Consumer'],
        'sectors_benefited': ['Infra', 'Metals', 'Auto', 'Consumer'],
    },
    'CHINA_SLOWDOWN': {
        'keywords': [
            'china slowdown', 'china recession', 'china property crisis',
            'evergrande', 'china deflation', 'china unemployment',
            'china export decline', 'china manufacturing pmi',
        ],
        'impact': -0.10,  # Mixed — bad for global demand, good for India
        'sectors_amplified': ['Metals', 'Chemicals'],
        'sectors_benefited': ['IT', 'Pharma'],  # China+1 beneficiaries
    },
    'FII_EXODUS': {
        'keywords': [
            'FII selling', 'FPI outflow', 'foreign selling', 'capital flight',
            'emerging market selloff', 'risk-off', 'dollar strengthening',
            'carry trade unwind',
        ],
        'impact': -0.20,
        'sectors_amplified': ['Banking', 'FinServ', 'IT'],
        'sectors_benefited': [],
    },
    'PANDEMIC_RISK': {
        'keywords': [
            'pandemic', 'new variant', 'lockdown', 'quarantine',
            'health emergency', 'WHO emergency', 'travel ban',
        ],
        'impact': -0.30,
        'sectors_amplified': ['Travel', 'Auto', 'Consumer'],
        'sectors_benefited': ['Pharma', 'IT'],
    },
}


# ============================================================
# FINANCIAL SENTIMENT LEXICON (domain-specific)
# ============================================================

BULLISH_WORDS = {
    'upgrade': 2, 'outperform': 2, 'buy': 1.5, 'bullish': 2,
    'rally': 1.5, 'surge': 1.5, 'soar': 2, 'record high': 2,
    'breakout': 1.5, 'growth': 1, 'expansion': 1, 'profit': 1,
    'recovery': 1.5, 'beat estimates': 2, 'above expectations': 2,
    'strong demand': 1.5, 'robust': 1, 'accelerat': 1.5,
    'all-time high': 2, 'positive': 1, 'optimistic': 1.5,
    'boom': 1.5, 'tailwind': 1, 'support': 0.5,
    'easing': 1, 'stimulus': 1.5, 'inflow': 1,
}

BEARISH_WORDS = {
    'downgrade': -2, 'underperform': -2, 'sell': -1.5, 'bearish': -2,
    'crash': -2, 'plunge': -2, 'tumble': -1.5, 'slump': -1.5,
    'crisis': -2, 'recession': -2, 'war': -1.5, 'conflict': -1.5,
    'sanction': -1.5, 'tariff': -1, 'dumping': -1, 'default': -2,
    'bankruptcy': -2, 'layoff': -1.5, 'shutdown': -1.5, 'ban': -1,
    'restriction': -1, 'penalty': -1.5, 'fraud': -2, 'scam': -2,
    'miss estimates': -2, 'below expectations': -2,
    'weak demand': -1.5, 'slowdown': -1.5, 'contraction': -1.5,
    'decline': -1, 'fall': -0.5, 'drop': -0.5, 'risk': -0.5,
    'tension': -1, 'escalat': -1.5, 'strike': -1,
    'outflow': -1, 'selling': -1, 'dumping': -1,
}


# ============================================================
# NEWS FETCHER
# ============================================================

class NewsFetcher:
    """Fetch news from RSS feeds and Google News"""

    def __init__(self, cache_dir=CACHE_DIR, cache_ttl=CACHE_TTL):
        self.cache_dir = cache_dir
        self.cache_ttl = cache_ttl
        os.makedirs(cache_dir, exist_ok=True)

    def _cache_key(self, url):
        return os.path.join(self.cache_dir, hashlib.md5(url.encode()).hexdigest() + '.json')

    def _get_cached(self, url):
        path = self._cache_key(url)
        if os.path.exists(path):
            age = time.time() - os.path.getmtime(path)
            if age < self.cache_ttl:
                with open(path) as f:
                    return json.load(f)
        return None

    def _set_cache(self, url, data):
        path = self._cache_key(url)
        with open(path, 'w') as f:
            json.dump(data, f)

    def fetch_rss(self, url, source_name='unknown'):
        """Fetch and parse RSS feed, returns list of article dicts"""
        cached = self._get_cached(url)
        if cached:
            return cached

        articles = []
        try:
            req = Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'application/rss+xml, application/xml, text/xml',
            })
            with urlopen(req, timeout=10) as resp:
                raw = resp.read().decode('utf-8', errors='replace')

            root = ET.fromstring(raw)
            # Handle both RSS 2.0 and Atom
            ns = {'atom': 'http://www.w3.org/2005/Atom'}

            items = root.findall('.//item') or root.findall('.//atom:entry', ns)
            for item in items[:20]:  # Max 20 per feed
                title = ''
                desc = ''
                pub_date = ''

                # RSS 2.0
                t = item.find('title')
                if t is not None and t.text:
                    title = t.text.strip()
                d = item.find('description')
                if d is not None and d.text:
                    desc = d.text.strip()
                p = item.find('pubDate')
                if p is not None and p.text:
                    pub_date = p.text.strip()

                # Atom fallback
                if not title:
                    t = item.find('atom:title', ns)
                    if t is not None and t.text:
                        title = t.text.strip()
                if not desc:
                    d = item.find('atom:summary', ns)
                    if d is not None and d.text:
                        desc = d.text.strip()

                if title:
                    # Strip HTML tags from description
                    desc = re.sub(r'<[^>]+>', ' ', desc)
                    desc = re.sub(r'\s+', ' ', desc).strip()
                    # Unescape HTML entities (&amp; → &, &quot; → ", etc.)
                    import html as _html
                    desc = _html.unescape(desc)

                    articles.append({
                        'title': title,
                        'description': desc[:500],
                        'date': pub_date,
                        'source': source_name,
                        'text': f"{title}. {desc[:500]}",
                    })

        except Exception as e:
            pass  # Silent fail — news is best-effort

        if articles:
            self._set_cache(url, articles)
        return articles

    def fetch_google_news(self, query, source_name='google'):
        """Fetch from Google News RSS for a specific query"""
        url = f'https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en'
        return self.fetch_rss(url, source_name)

    def fetch_all(self):
        """Fetch from all configured sources"""
        all_articles = []

        # 1. RSS feeds
        print("  📡 Fetching RSS feeds...")
        for name, url in RSS_FEEDS.items():
            articles = self.fetch_rss(url, name)
            all_articles.extend(articles)
            if articles:
                print(f"    ✅ {name}: {len(articles)} articles")

        # 2. Google News targeted queries
        print("  🔍 Fetching targeted news queries...")
        for name, query in GOOGLE_NEWS_QUERIES.items():
            articles = self.fetch_google_news(query, f'gn_{name}')
            all_articles.extend(articles)
            if articles:
                print(f"    ✅ {name}: {len(articles)} articles")
            time.sleep(1.5)  # Rate limit: Google bans rapid-fire RSS queries

        # Deduplicate by title similarity
        seen = set()
        unique = []
        for a in all_articles:
            key = a['title'][:60].lower()
            if key not in seen:
                seen.add(key)
                unique.append(a)

        print(f"  📊 Total: {len(unique)} unique articles ({len(all_articles)} raw)")
        return unique


# ============================================================
# SENTIMENT ANALYZER
# ============================================================

class SentimentAnalyzer:
    """Financial-domain sentiment scoring"""

    def score_text(self, text):
        """Score text sentiment. Returns float in [-1, +1]"""
        text_lower = text.lower()
        score = 0.0
        matches = 0

        # Domain-specific financial lexicon (primary)
        for word, weight in BULLISH_WORDS.items():
            count = text_lower.count(word)
            if count > 0:
                score += weight * count
                matches += count

        for word, weight in BEARISH_WORDS.items():
            count = text_lower.count(word)
            if count > 0:
                score += weight * count  # weight is already negative
                matches += count

        # TextBlob fallback for general sentiment
        if HAS_TEXTBLOB and matches < 3:
            try:
                blob = TextBlob(text)
                tb_score = blob.sentiment.polarity  # -1 to +1
                score += tb_score * 2
                matches += 1
            except:
                pass

        # Normalize to [-1, +1]
        if matches > 0:
            normalized = max(-1.0, min(1.0, score / (matches * 1.5 + 1)))
        else:
            normalized = 0.0

        return normalized

    def classify_urgency(self, text):
        """Classify news urgency: LOW, MEDIUM, HIGH, CRITICAL"""
        text_lower = text.lower()
        critical = ['war', 'invasion', 'nuclear', 'crash', 'pandemic',
                     'emergency', 'crisis', 'collapse', 'default', 'bankrupt']
        high = ['conflict', 'escalat', 'sanction', 'tariff', 'selloff',
                'plunge', 'surge', 'strike', 'military', 'recession']
        medium = ['tension', 'volatil', 'risk', 'concern', 'warning',
                  'decline', 'slowdown', 'uncertain', 'pressure']

        for w in critical:
            if w in text_lower:
                return 'CRITICAL'
        for w in high:
            if w in text_lower:
                return 'HIGH'
        for w in medium:
            if w in text_lower:
                return 'MEDIUM'
        return 'LOW'


# ============================================================
# SECTOR CLASSIFIER
# ============================================================

class SectorClassifier:
    """Classify news articles by sector relevance"""

    def classify(self, text):
        """Returns dict of {sector: relevance_score} for each matching sector"""
        text_lower = text.lower()
        scores = {}

        for sector, kw_dict in SECTOR_KEYWORDS.items():
            relevance = 0.0

            # Check entity matches (sector identification)
            for entity in kw_dict['entities']:
                if entity.lower() in text_lower:
                    relevance += 1.0

            # Check positive keywords
            pos_count = 0
            for kw in kw_dict['positive']:
                if kw.lower() in text_lower:
                    pos_count += 1

            # Check negative keywords
            neg_count = 0
            for kw in kw_dict['negative']:
                if kw.lower() in text_lower:
                    neg_count += 1

            if relevance > 0 or pos_count + neg_count > 0:
                scores[sector] = {
                    'relevance': min(relevance, 5.0),
                    'positive_hits': pos_count,
                    'negative_hits': neg_count,
                    'net_signal': pos_count - neg_count,
                }

        return scores

    def detect_global_events(self, text):
        """Detect global macro events"""
        text_lower = text.lower()
        events = []

        for event_name, config in GLOBAL_EVENTS.items():
            for kw in config['keywords']:
                if kw.lower() in text_lower:
                    events.append({
                        'event': event_name,
                        'keyword_match': kw,
                        'impact': config['impact'],
                        'sectors_amplified': config['sectors_amplified'],
                        'sectors_benefited': config.get('sectors_benefited', []),
                    })
                    break  # One match per event type is enough

        return events


# ============================================================
# NEWS INTELLIGENCE ENGINE
# ============================================================

class NewsIntelligenceEngine:
    """
    Gate 12: Global News Intelligence

    Aggregates news from multiple sources, classifies by sector,
    scores sentiment, detects macro events, and produces
    per-sector risk multipliers compatible with MacroGuard v3.5.
    """

    def __init__(self, cache_dir=CACHE_DIR, cache_ttl=CACHE_TTL):
        self.fetcher = NewsFetcher(cache_dir, cache_ttl)
        self.sentiment = SentimentAnalyzer()
        self.classifier = SectorClassifier()

    def run(self, verbose=True):
        """
        Run full news intelligence scan.

        Returns:
            {
                'timestamp': ...,
                'articles_scanned': int,
                'global_events': [...],
                'sector_scores': {sector: {sentiment, articles, risk_mult}},
                'sector_multipliers': {sector: float 0.0-1.0},
                'global_risk_score': float -1 to +1,
                'top_stories': [...],
                'alerts': [...],
            }
        """
        if verbose:
            print("\n" + "=" * 78)
            print("🌐 GATE 12: NEWS INTELLIGENCE ENGINE")
            print(f"   {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
            print("=" * 78)

        # --- Fetch ---
        articles = self.fetcher.fetch_all()
        if not articles:
            if verbose:
                print("  ⚠️ No articles fetched — returning neutral")
            return self._neutral_report()

        # --- Analyze Each Article ---
        sector_data = defaultdict(lambda: {
            'articles': [], 'sentiments': [], 'weights': [],
            'positive_hits': 0, 'negative_hits': 0,
        })
        global_events = []
        top_stories = []

        for article in articles:
            text = article['text']

            # Sentiment
            sent = self.sentiment.score_text(text)
            urgency = self.sentiment.classify_urgency(text)

            # Time-weighting: exponential decay by article age
            # Today's article = weight 1.0, 1 day old = 0.7, 3 days = 0.34
            recency_weight = 1.0
            try:
                pub_date = article.get('date', '')
                if pub_date:
                    from email.utils import parsedate_to_datetime
                    article_dt = parsedate_to_datetime(pub_date)
                    age_hours = (datetime.now(article_dt.tzinfo) - article_dt).total_seconds() / 3600
                    # Half-life of 24 hours: 1-day-old article = 50% weight
                    recency_weight = max(0.1, 2 ** (-age_hours / 24))
            except Exception:
                recency_weight = 0.5  # Unknown age = half weight

            # Source credibility weighting
            source = article.get('source', 'default')
            credibility = SOURCE_CREDIBILITY.get(source, SOURCE_CREDIBILITY.get('default', 0.8))

            # Combined weight: recency × credibility
            article_weight = recency_weight * credibility
            weighted_sent = sent * article_weight

            article['sentiment'] = sent
            article['weighted_sentiment'] = weighted_sent
            article['weight'] = round(article_weight, 2)
            article['recency'] = round(recency_weight, 2)
            article['credibility'] = credibility
            article['urgency'] = urgency

            # Sector classification
            sectors = self.classifier.classify(text)
            article['sectors'] = sectors

            # Global events
            events = self.classifier.detect_global_events(text)
            article['events'] = events
            # Attach source credibility to each event for quality gating
            for ev in events:
                ev['source_credibility'] = credibility
            global_events.extend(events)

            # Aggregate per sector (weighted)
            for sector, info in sectors.items():
                sector_data[sector]['articles'].append(article)
                sector_data[sector]['sentiments'].append(weighted_sent)
                sector_data[sector]['weights'].append(article_weight)
                sector_data[sector]['positive_hits'] += info['positive_hits']
                sector_data[sector]['negative_hits'] += info['negative_hits']

            # Track top stories (high urgency or strong sentiment)
            if urgency in ('CRITICAL', 'HIGH') or abs(sent) > 0.5:
                top_stories.append({
                    'title': article['title'],
                    'source': article['source'],
                    'sentiment': round(sent, 3),
                    'urgency': urgency,
                    'sectors': list(sectors.keys()),
                    'events': [e['event'] for e in events],
                })

        # --- Compute Sector Scores ---
        sector_scores = {}
        sector_multipliers = {}

        for sector in SECTORS:
            data = sector_data.get(sector, {
                'articles': [], 'sentiments': [], 'weights': [],
                'positive_hits': 0, 'negative_hits': 0,
            })

            if not data['sentiments']:
                # No news for sector — neutral
                sector_scores[sector] = {
                    'sentiment': 0.0,
                    'article_count': 0,
                    'positive_hits': 0,
                    'negative_hits': 0,
                    'risk_mult': 1.0,
                    'signal': 'NO_NEWS',
                }
                sector_multipliers[sector] = 1.0
                continue

            avg_sent = (sum(data['sentiments']) / sum(data['weights'])
                        if data['weights'] and sum(data['weights']) > 0
                        else 0.0)
            pos = data['positive_hits']
            neg = data['negative_hits']

            # Base multiplier from sentiment
            if avg_sent > 0.3:
                base_mult = 1.10  # Slightly bullish boost
            elif avg_sent > 0.1:
                base_mult = 1.05
            elif avg_sent > -0.1:
                base_mult = 1.00
            elif avg_sent > -0.3:
                base_mult = 0.90
            elif avg_sent > -0.5:
                base_mult = 0.80
            else:
                base_mult = 0.65

            # Adjust for global event impacts on this sector
            event_adjustment = 0.0
            seen_events = set()
            for event in global_events:
                ev_name = event['event']
                if ev_name in seen_events:
                    continue  # Count each event type only once per sector
                seen_events.add(ev_name)

                if sector in event.get('sectors_benefited', []):
                    event_adjustment += abs(event['impact']) * 0.3  # Modest benefit
                elif sector in event.get('sectors_amplified', []):
                    event_adjustment += event['impact'] * 0.7  # Amplified pain (dampened)

            # Cap event adjustment to prevent extreme swings
            event_adjustment = max(-0.25, min(0.15, event_adjustment))

            # Apply event adjustment
            final_mult = base_mult + event_adjustment
            final_mult = max(0.30, min(1.15, final_mult))

            # Cap at 1.0 for risk multiplier (no leverage from news)
            risk_mult = min(1.0, final_mult)

            signal = 'BULLISH' if avg_sent > 0.2 else ('BEARISH' if avg_sent < -0.2 else 'NEUTRAL')

            sector_scores[sector] = {
                'sentiment': round(avg_sent, 3),
                'article_count': len(data['articles']),
                'positive_hits': pos,
                'negative_hits': neg,
                'event_adjustment': round(event_adjustment, 3),
                'risk_mult': round(risk_mult, 3),
                'signal': signal,
            }
            sector_multipliers[sector] = round(risk_mult, 3)

        # --- Global Risk Score ---
        all_weighted = [a.get('weighted_sentiment', a['sentiment']) for a in articles]
        all_weights = [a.get('weight', 1.0) for a in articles]
        global_sentiment = (sum(all_weighted) / sum(all_weights)
                           if all_weights and sum(all_weights) > 0 else 0)

        # Count critical events
        critical_events = [e for e in global_events if abs(e['impact']) >= 0.25]
        high_events = [e for e in global_events if abs(e['impact']) >= 0.15]

        global_risk = global_sentiment
        if critical_events:
            global_risk -= 0.3
        elif high_events:
            global_risk -= 0.15

        global_risk = max(-1.0, min(1.0, global_risk))

        # --- Alerts ---
        alerts = []
        unique_events = list({e['event'] for e in global_events})
        for ev_name in unique_events:
            ev_cfg = GLOBAL_EVENTS.get(ev_name)
            if ev_cfg and abs(ev_cfg['impact']) >= 0.15:
                alerts.append({
                    'type': ev_name,
                    'severity': 'CRITICAL' if abs(ev_cfg['impact']) >= 0.25 else 'HIGH',
                    'impact': ev_cfg['impact'],
                    'affected_sectors': ev_cfg['sectors_amplified'],
                })

        # --- Severity Tier (derived from global_risk + events + sector damage) ---
        avg_mult = sum(sector_multipliers.values()) / max(len(sector_multipliers), 1)
        sectors_in_red = sum(1 for m in sector_multipliers.values() if m < 0.70)
        sectors_in_yellow = sum(1 for m in sector_multipliers.values() if m < 0.90)

        # Count UNIQUE event types (not raw article hits)
        unique_events = list({e['event'] for e in global_events})

        # Credibility gate: only keep events where average source credibility > 1.2
        # This prevents random blog mentions of "tariff" from triggering TRADE_WAR
        credible_events = []
        for ev_name in unique_events:
            matching = [e for e in global_events if e['event'] == ev_name]
            avg_cred = (sum(e.get('source_credibility', 0.8) for e in matching) /
                        len(matching)) if matching else 0
            if avg_cred >= 1.2 or len(matching) >= 5:
                # Accept if credible sources OR overwhelming volume (5+ articles)
                credible_events.append(ev_name)
        unique_events = credible_events
        unique_critical = [ev for ev in unique_events
                          if abs(GLOBAL_EVENTS.get(ev, {}).get('impact', 0)) >= 0.25]
        unique_high = [ev for ev in unique_events
                      if abs(GLOBAL_EVENTS.get(ev, {}).get('impact', 0)) >= 0.15]

        # Reclassify RATE_CUT: it's a policy RESPONSE, not a crisis TRIGGER
        # Don't count it toward severity escalation
        crisis_triggers = [ev for ev in unique_events if ev not in ('RATE_CUT', 'STIMULUS')]
        trigger_critical = [ev for ev in crisis_triggers
                           if abs(GLOBAL_EVENTS.get(ev, {}).get('impact', 0)) >= 0.25]
        trigger_high = [ev for ev in crisis_triggers
                       if abs(GLOBAL_EVENTS.get(ev, {}).get('impact', 0)) >= 0.15]

        n_critical = len(trigger_critical)
        n_high = len(trigger_high)

        if n_critical >= 3 or (global_risk < -0.5 and sectors_in_red >= 8):
            severity_tier = 'BLACK_SWAN'
        elif n_critical >= 2 or (global_risk < -0.3 and sectors_in_red >= 5):
            severity_tier = 'CRISIS'
        elif n_critical >= 1 or (global_risk < -0.2 and sectors_in_red >= 3):
            severity_tier = 'SEVERE'
        elif n_high >= 2 or (global_risk < -0.1 and sectors_in_yellow >= 5):
            severity_tier = 'ELEVATED'
        elif n_high >= 1 or global_risk < -0.05:
            severity_tier = 'ROUTINE'
        elif global_risk > 0.1 and avg_mult > 1.0:
            severity_tier = 'POSITIVE'
        else:
            severity_tier = 'NONE'

        # --- Confidence (how much data supports the assessment) ---
        article_conf = min(1.0, len(articles) / 50)  # More articles = more confident
        event_conf = min(1.0, len(global_events) / 3) if global_events else 0.5
        consistency_conf = 1.0 if (
            (severity_tier == 'NONE' and avg_mult > 0.95) or
            (severity_tier in ('CRISIS', 'BLACK_SWAN') and avg_mult < 0.70) or
            (severity_tier in ('ELEVATED', 'SEVERE') and avg_mult < 0.90)
        ) else 0.6  # Penalize inconsistency
        confidence = round((article_conf * 0.3 + event_conf * 0.3 + consistency_conf * 0.4) * 100)

        # --- Events detected (standardized format) ---
        events_detected = []
        crisis_event_types = {'CONFLICT_ESCALATION', 'OIL_CRISIS', 'CURRENCY_CRISIS',
                              'CREDIT_CRISIS', 'PANDEMIC_WAVE', 'FII_EXODUS'}
        has_crisis_event = bool(crisis_event_types & set(unique_events))

        for ev_name in unique_events:
            ev_cfg = GLOBAL_EVENTS.get(ev_name, {})
            matching = [e for e in global_events if e['event'] == ev_name]
            # Reclassify RATE_CUT as policy response during crisis
            if ev_name == 'RATE_CUT' and has_crisis_event:
                ev_type = 'POLICY_RESPONSE'
                level = 'CONTEXT'
            else:
                ev_type = ev_name
                level = ('CRITICAL' if abs(ev_cfg.get('impact', 0)) >= 0.25 else
                        'HIGH' if abs(ev_cfg.get('impact', 0)) >= 0.15 else 'MODERATE')
            events_detected.append({
                'type': ev_type,
                'original_event': ev_name,
                'level': level,
                'keyword_hits': sum(e.get('keyword_count', 0) for e in matching),
                'article_count': len(matching),
                'impact': ev_cfg.get('impact', 0),
            })

        # --- Transmission Channels (derived from event types) ---
        # Each event activates channels. Intensity = event impact × frequency weight.
        transmission_channels = {}
        event_channel_map = {
            'OIL_CRISIS': ['OIL', 'INFLATION', 'FISCAL', 'CURRENCY'],  # Oil → import bill → INR
            'CONFLICT_ESCALATION': ['OIL', 'SHIPPING', 'FII_FLOWS', 'INSURANCE', 'CURRENCY'],
            'SHIPPING_DISRUPTION': ['SHIPPING', 'SUPPLY_CHAIN'],
            'TRADE_WAR': ['SUPPLY_CHAIN', 'DEMAND', 'CURRENCY'],
            'FII_EXODUS': ['FII_FLOWS', 'CURRENCY'],
            'CURRENCY_CRISIS': ['CURRENCY', 'FII_FLOWS', 'INFLATION'],
            'CREDIT_CRISIS': ['CREDIT', 'FII_FLOWS'],
            'PANDEMIC_WAVE': ['DEMAND', 'SUPPLY_CHAIN'],
            'INFLATION_SHOCK': ['INFLATION', 'FISCAL', 'CURRENCY'],  # Inflation → RBI → INR
            'RATE_HIKE_SURPRISE': ['CREDIT', 'DEMAND'],
            'RATE_CUT': ['CREDIT'],  # Policy response, mild channel
            'CHINA_SLOWDOWN': ['DEMAND', 'SUPPLY_CHAIN'],
            'STIMULUS': ['FISCAL', 'DEMAND'],
        }

        # Count article frequency per event for intensity weighting
        event_article_count = {}
        for ev in global_events:
            event_article_count[ev['event']] = event_article_count.get(ev['event'], 0) + 1

        for ev_name in unique_events:
            ev_cfg = GLOBAL_EVENTS.get(ev_name, {})
            mapped_channels = event_channel_map.get(ev_name, [])
            base_impact = abs(ev_cfg.get('impact', 0.10))
            # Frequency multiplier: more articles mentioning = higher conviction
            freq = min(event_article_count.get(ev_name, 1), 100)
            freq_mult = min(3.0, 1.0 + math.log1p(freq))  # log1p: 1→1.7, 5→2.8, 20→3.0
            intensity = base_impact * freq_mult

            for ch in mapped_channels:
                transmission_channels[ch] = round(
                    transmission_channels.get(ch, 0) + intensity, 3)

        # --- Asset Impacts (positive = price UP, negative = price DOWN) ---
        asset_impacts = {}
        # INR_USD: FII selling + currency crisis → INR weakens → USD/INR rate GOES UP
        if 'CURRENCY' in transmission_channels or 'FII_FLOWS' in transmission_channels:
            inr_impact = transmission_channels.get('CURRENCY', 0) + transmission_channels.get('FII_FLOWS', 0) * 0.5
            if inr_impact > 0.05:
                asset_impacts['INR_USD'] = round(inr_impact, 3)  # Positive = INR weakens (bad)
        # Gold: risk-off → gold price GOES UP (positive = bullish for gold)
        if global_risk < -0.1:
            asset_impacts['GOLD'] = round(abs(global_risk) * 2, 3)  # Positive = gold rises
        # Crude: oil/shipping disruption → supply squeeze → price GOES UP
        if 'OIL' in transmission_channels:
            asset_impacts['CRUDE_OIL'] = round(transmission_channels['OIL'], 3)  # Positive = crude rises
        if 'SHIPPING' in transmission_channels:
            asset_impacts['CRUDE_OIL'] = round(
                asset_impacts.get('CRUDE_OIL', 0) + transmission_channels['SHIPPING'] * 0.5, 3)
        # Bonds: inflation/rate hike → bond prices FALL (negative)
        if 'INFLATION' in transmission_channels or 'CREDIT' in transmission_channels:
            asset_impacts['GOVT_BONDS'] = round(-(
                transmission_channels.get('INFLATION', 0) + transmission_channels.get('CREDIT', 0) * 0.5), 3)

        # --- Self-Critical Reasoning ---
        reasoning = []
        if severity_tier in ('CRISIS', 'BLACK_SWAN'):
            reasoning.append(f"SEVERITY {severity_tier}: {n_critical} unique critical trigger events "
                           f"({', '.join(trigger_critical)}), "
                           f"global risk {global_risk:+.3f}, {sectors_in_red} sectors in red zone")
        if sectors_in_red >= 5:
            worst = min(sector_multipliers, key=sector_multipliers.get)
            reasoning.append(f"BROAD DAMAGE: {sectors_in_red} sectors below 0.70 — "
                           f"worst is {worst} at {sector_multipliers[worst]:.3f}")
        if 'FII_FLOWS' in transmission_channels:
            reasoning.append(f"FII CHANNEL ACTIVE: FII flow pressure = "
                           f"{transmission_channels['FII_FLOWS']:.2f} — expect INR weakness and index pressure")
        if 'OIL' in transmission_channels:
            reasoning.append(f"OIL CHANNEL: Crude supply risk intensity = "
                           f"{transmission_channels['OIL']:.2f} — affects WPI, transport CPI, fiscal deficit")
        if asset_impacts.get('INR_USD', 0) > 0.3:
            reasoning.append(f"MACRO CHAIN: FII selling → INR weakens (USD/INR +{asset_impacts['INR_USD']:.3f}) → "
                           f"import bill surge → CAD widens → RBI reserves pressure")
        if asset_impacts.get('GOLD', 0) > 0.3:
            reasoning.append(f"SAFE HAVEN: Risk-off → Gold rises (+{asset_impacts['GOLD']:.3f}) → "
                           f"confirms flight to safety")
        if asset_impacts.get('CRUDE_OIL', 0) > 0.3:
            reasoning.append(f"OIL MACRO CHAIN: Supply disruption → Crude rises (+{asset_impacts['CRUDE_OIL']:.3f}) → "
                           f"WPI/CPI up → fiscal deficit widens → RBI under pressure")
        if 'SHIPPING' in transmission_channels:
            reasoning.append(f"SUPPLY CHAIN: Shipping disruption intensity = "
                           f"{transmission_channels['SHIPPING']:.2f} — 30-45 day buffer before earnings impact")
        if severity_tier == 'NONE' and not global_events:
            reasoning.append("NO EVENTS: Market in calm state. All sectors at baseline multipliers.")
        if confidence < 50:
            reasoning.append(f"LOW CONFIDENCE ({confidence}%): Insufficient data or internal inconsistency detected")

        # Contradiction detection
        event_names = [e['event'] for e in global_events]
        has_crisis = any(ev in event_names for ev in
                        ('CONFLICT_ESCALATION', 'OIL_CRISIS', 'CURRENCY_CRISIS',
                         'CREDIT_CRISIS', 'PANDEMIC_WAVE', 'FII_EXODUS'))

        if 'RATE_CUT' in event_names and has_crisis:
            reasoning.append("RATE_CUT reclassified as POLICY_RESPONSE: Rate cut during "
                           "active crisis is a central bank emergency measure, not a "
                           "separate trigger event. Impact excluded from severity calculation.")
        elif 'RATE_CUT' in event_names and 'INFLATION_SHOCK' in event_names:
            reasoning.append("ANOMALY: RATE_CUT alongside INFLATION_SHOCK is contradictory. "
                           "Central banks typically HIKE during inflation surges. "
                           "Verify if rate cut is speculative or a policy error.")

        if 'STIMULUS' in event_names and has_crisis:
            reasoning.append("STIMULUS reclassified as CRISIS_RESPONSE: Fiscal stimulus "
                           "during active crisis is government's counter-cyclical response.")

        self_critical = {
            'confidence': confidence / 100.0,
            'reasoning': reasoning,
            'consistency_check': 'PASS' if (
                (severity_tier == 'NONE' and avg_mult > 0.95) or
                (severity_tier in ('CRISIS', 'BLACK_SWAN') and avg_mult < 0.75) or
                severity_tier not in ('NONE', 'CRISIS', 'BLACK_SWAN')
            ) else 'FAIL — severity and sector multipliers are inconsistent',
        }

        # --- Print Report ---
        if verbose:
            self._print_report(
                articles, sector_scores, sector_multipliers,
                global_risk, global_events, top_stories, alerts,
                severity_tier, confidence
            )

        return {
            'timestamp': datetime.now().isoformat(),
            'articles_scanned': len(articles),
            'global_events': [{'event': e['event'], 'impact': e['impact']} for e in global_events],
            'global_events_unique': unique_events,
            'sector_scores': sector_scores,
            'sector_multipliers': sector_multipliers,
            'global_risk_score': round(global_risk, 3),
            'severity_tier': severity_tier,
            'confidence': confidence,
            'events_detected': events_detected,
            'transmission_channels': transmission_channels,
            'asset_impacts': asset_impacts,
            'self_critical': self_critical,
            'top_stories': top_stories[:20],
            'alerts': alerts,
        }

    def _neutral_report(self):
        mults = {s: 1.0 for s in SECTORS}
        scores = {s: {'sentiment': 0, 'article_count': 0, 'risk_mult': 1.0, 'signal': 'NO_NEWS'} for s in SECTORS}
        return {
            'timestamp': datetime.now().isoformat(),
            'articles_scanned': 0,
            'global_events': [],
            'global_events_unique': [],
            'sector_scores': scores,
            'sector_multipliers': mults,
            'global_risk_score': 0.0,
            'severity_tier': 'NONE',
            'confidence': 95,
            'events_detected': [],
            'transmission_channels': {},
            'asset_impacts': {},
            'self_critical': {'confidence': 0.95, 'reasoning': ['No news detected. Market at baseline.'], 'consistency_check': 'PASS'},
            'top_stories': [],
            'alerts': [],
        }

    def _print_report(self, articles, sector_scores, sector_multipliers,
                      global_risk, global_events, top_stories, alerts,
                      severity_tier='NONE', confidence=0):
        """Pretty-print the intelligence report"""

        # --- Severity Banner ---
        sev_icons = {
            'BLACK_SWAN': '⬛ BLACK SWAN', 'CRISIS': '🔴 CRISIS', 'SEVERE': '🟠 SEVERE',
            'ELEVATED': '🟡 ELEVATED', 'ROUTINE': '⚪ ROUTINE', 'NONE': '🟢 NONE',
            'POSITIVE': '🟢 POSITIVE'
        }
        print(f"\n  {'█' * 50}")
        print(f"  SEVERITY: {sev_icons.get(severity_tier, severity_tier)} | Confidence: {confidence}%")
        print(f"  {'█' * 50}")

        # --- Alerts ---
        if alerts:
            print(f"\n  🚨 ACTIVE ALERTS")
            print(f"  {'─'*65}")
            for a in alerts:
                icon = "🔴" if a['severity'] == 'CRITICAL' else "🟠"
                print(f"  {icon} {a['type']}: impact={a['impact']:+.2f}  "
                      f"sectors={', '.join(a['affected_sectors'])}")

        # --- Global Events ---
        unique_events = list({e['event'] for e in global_events})
        if unique_events:
            print(f"\n  🌍 GLOBAL EVENTS DETECTED ({len(unique_events)})")
            print(f"  {'─'*65}")
            event_counts = defaultdict(int)
            for e in global_events:
                event_counts[e['event']] += 1
            for ev, count in sorted(event_counts.items(), key=lambda x: -x[1]):
                cfg = GLOBAL_EVENTS.get(ev, {})
                impact = cfg.get('impact', 0)
                icon = "🔴" if abs(impact) >= 0.25 else "🟠" if abs(impact) >= 0.15 else "🟡"
                print(f"  {icon} {ev:25s}  mentions={count:2d}  impact={impact:+.2f}  "
                      f"sectors={', '.join(cfg.get('sectors_amplified', []))}")

        # --- Sector Scores ---
        print(f"\n  📊 SECTOR NEWS SENTIMENT")
        print(f"  {'─'*65}")
        print(f"  {'Sector':<15} {'Sent':>6} {'Arts':>4} {'Pos':>3} {'Neg':>3} {'EvAdj':>6} {'Mult':>5} Signal")
        print(f"  {'─'*65}")
        for sector in SECTORS:
            s = sector_scores.get(sector, {})
            sent = s.get('sentiment', 0)
            arts = s.get('article_count', 0)
            pos = s.get('positive_hits', 0)
            neg = s.get('negative_hits', 0)
            ev_adj = s.get('event_adjustment', 0)
            mult = s.get('risk_mult', 1.0)
            sig = s.get('signal', 'NO_NEWS')

            if sig == 'BULLISH':
                icon = "🟢"
            elif sig == 'BEARISH':
                icon = "🔴"
            elif sig == 'NEUTRAL':
                icon = "⚪"
            else:
                icon = "⬜"

            print(f"  {sector:<15} {sent:>+6.3f} {arts:>4} {pos:>3} {neg:>3} "
                  f"{ev_adj:>+6.3f} {mult:>5.2f} {icon} {sig}")

        # --- Global Summary ---
        print(f"\n  🌐 GLOBAL RISK SCORE: {global_risk:+.3f}")
        if global_risk < -0.3:
            print(f"  🔴 SEVERE RISK-OFF — reduce exposure across all sectors")
        elif global_risk < -0.15:
            print(f"  🟠 ELEVATED RISK — reduce sizing, avoid high-beta")
        elif global_risk < -0.05:
            print(f"  🟡 MILD CAUTION — monitor closely, normal sizing")
        elif global_risk > 0.15:
            print(f"  🟢 RISK-ON — bullish sentiment, normal to aggressive sizing")
        else:
            print(f"  ⚪ NEUTRAL — no strong directional bias from news")

        # --- Top Stories ---
        if top_stories:
            print(f"\n  📰 TOP STORIES ({len(top_stories)})")
            print(f"  {'─'*65}")
            for i, story in enumerate(top_stories[:15], 1):
                sent = story['sentiment']
                icon = "🟢" if sent > 0.3 else ("🔴" if sent < -0.3 else "⚪")
                sectors_str = ', '.join(story['sectors'][:3]) if story['sectors'] else 'BROAD'
                events_str = f" | Events: {', '.join(story['events'])}" if story['events'] else ''
                title_short = story['title'][:70]
                print(f"  {i:>2}. {icon} [{story['urgency']:>8s}] {title_short}")
                print(f"      Sent: {sent:+.3f}  Sectors: {sectors_str}{events_str}")

        print(f"\n  📊 Articles scanned: {len(articles)}")
        print("=" * 78)

    def get_sector_multiplier(self, sector):
        """Quick single-sector lookup (runs full scan if not cached)"""
        report = self.run(verbose=False)
        return report['sector_multipliers'].get(sector, 1.0)


# ============================================================
# INTEGRATION HELPER
# ============================================================

def integrate_with_macroguard(news_report, macroguard_result, sector=None):
    """
    Combine MacroGuard gate results with News Intelligence.

    news_report: from NewsIntelligenceEngine.run()
    macroguard_result: (mult, gates) from MacroGuard.get_multiplier()
    sector: if provided, uses sector-specific news multiplier (not just global)

    Returns: adjusted_mult, combined_gates
    """
    macro_mult, macro_gates = macroguard_result
    news_mults = news_report.get('sector_multipliers', {})
    global_risk = news_report.get('global_risk_score', 0)

    # Global news risk overlay
    if global_risk < -0.3:
        global_news_mult = 0.60
    elif global_risk < -0.15:
        global_news_mult = 0.80
    elif global_risk < -0.05:
        global_news_mult = 0.90
    else:
        global_news_mult = 1.00

    # Per-sector news multiplier (more precise than global)
    sector_news_mult = news_mults.get(sector, global_news_mult) if sector else global_news_mult

    # Use the worse of global and sector-specific
    effective_news_mult = min(global_news_mult, sector_news_mult)

    # Add news gates
    combined_gates = dict(macro_gates)
    combined_gates['news_global'] = {
        'm': global_news_mult,
        'd': f"Global risk: {global_risk:+.3f}",
    }
    if sector and sector in news_mults:
        combined_gates['news_sector'] = {
            'm': sector_news_mult,
            'd': f"{sector} news mult: {sector_news_mult:.3f}",
        }

    # Final: min(MacroGuard, effective_news) — no stacking
    final_mult = max(0.10, min(macro_mult, effective_news_mult))

    return final_mult, combined_gates


# ============================================================
# MAIN — Standalone execution
# ============================================================

if __name__ == '__main__':
    engine = NewsIntelligenceEngine()
    report = engine.run(verbose=True)

    # Save report
    os.makedirs('daily_output', exist_ok=True)
    ds = datetime.now().strftime('%Y%m%d_%H%M')
    outfile = f'daily_output/news_intel_{ds}.json'

    # Serialize (skip non-serializable)
    save_data = {
        'timestamp': report['timestamp'],
        'articles_scanned': report['articles_scanned'],
        'severity_tier': report['severity_tier'],
        'confidence': report['confidence'],
        'global_risk_score': report['global_risk_score'],
        'global_events_unique': report['global_events_unique'],
        'events_detected': report['events_detected'],
        'transmission_channels': report['transmission_channels'],
        'asset_impacts': report['asset_impacts'],
        'self_critical': report['self_critical'],
        'sector_multipliers': report['sector_multipliers'],
        'sector_scores': report['sector_scores'],
        'alerts': report['alerts'],
        'top_stories_count': len(report['top_stories']),
        'top_stories': [
            {'title': s['title'], 'sentiment': s['sentiment'],
             'urgency': s['urgency'], 'sectors': s['sectors']}
            for s in report['top_stories'][:10]
        ],
    }
    with open(outfile, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\n💾 Report saved: {outfile}")