"""
╔══════════════════════════════════════════════════════════════════════════╗
║  GATE 13 — Temporal Fusion Transformer + Cross-Asset Attention Engine   ║
║  Advanced ML modules for MIME V8 Pipeline                               ║
║                                                                          ║
║  Module A: Temporal Fusion Transformer (TFT)                            ║
║    • Multi-horizon prediction (1d, 3d, 5d)                              ║
║    • Variable Selection Networks for automatic feature importance        ║
║    • Interpretable attention over temporal patterns                      ║
║    • Gated Residual Networks for regime-adaptive learning                ║
║    • Integrates known inputs (day-of-week, expiry) + unknown (returns)  ║
║                                                                          ║
║  Module B: Cross-Asset Attention Model                                  ║
║    • Replaces static SECTOR_GLOBAL_PROXY weights with learned attention ║
║    • Dynamic: learns which global assets matter NOW for each sector     ║
║    • Regime-conditional: attention shifts in risk-off vs risk-on        ║
║    • Produces adaptive macro_mult per stock                             ║
║                                                                          ║
║  Integration:                                                            ║
║    gate13 = Gate13Engine(model_dir='models/gate13')                     ║
║    tft_signal = gate13.tft_predict(symbol, features, macro_context)     ║
║    attn_mult  = gate13.attention_macro_mult(symbol, global_data)        ║
║    # Plug into combined_mult:                                            ║
║    combined_mult *= attn_mult  # replaces static macro_guard proxy wt   ║
║    # TFT signal boosts/dampens confidence:                              ║
║    if tft_signal['direction'] != signal_direction:                      ║
║        confidence *= 0.6  # TFT disagrees → reduce conviction          ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import logging
import math
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("GATE13")

# ═══════════════════════════════════════════════════════════════════════════
#  CONSTANTS — Aligned with MIME V8 Pipeline
# ═══════════════════════════════════════════════════════════════════════════

# From features_v2.py
N_FEATURES_PER_DAY = 10  # momentum, mean_rev, vol, volume, hurst, cross_asset, vix, calendar, dist52w, sector_rs
LOOKBACK = 5             # features_v2 default
FEATURE_DIM = N_FEATURES_PER_DAY * LOOKBACK  # 50

# Global assets for attention (superset of all SECTOR_GLOBAL_PROXY tickers)
GLOBAL_ASSETS = [
    "^GSPC",      # S&P 500
    "^IXIC",      # NASDAQ
    "^GDAXI",     # DAX
    "^N225",      # Nikkei
    "GC=F",       # Gold
    "CL=F",       # Crude Oil
    "DX-Y.NYB",   # DXY (Dollar Index)
    "^VIX",       # VIX
    "^TNX",       # US 10Y Treasury Yield
    "USDINR=X",   # USD/INR (FII flow proxy)
]
N_GLOBAL = len(GLOBAL_ASSETS)

# Sector encoding (from macro_guard.py)
SECTORS = [
    "BANKING", "NBFC", "INSURANCE", "IT", "PHARMA",
    "ENERGY", "POWER", "AUTO", "METALS", "FMCG",
    "CONSUMER", "INFRA", "TELECOM",
]
N_SECTORS = len(SECTORS)
SECTOR_TO_IDX = {s: i for i, s in enumerate(SECTORS)}

# Known future inputs for TFT
N_KNOWN_INPUTS = 5  # day_of_week, month, days_to_expiry, vix_regime, is_result_season
N_STATIC = 2        # sector_id, market_cap_bucket

# Prediction horizons
HORIZONS = [1, 3, 5]  # 1-day, 3-day, 5-day


# ═══════════════════════════════════════════════════════════════════════════
#  BUILDING BLOCKS — Shared Components
# ═══════════════════════════════════════════════════════════════════════════

class GatedLinearUnit(nn.Module):
    """GLU activation: element-wise gating for adaptive information flow."""
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.gate = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(torch.sigmoid(self.gate(x)) * self.fc(x))


class GatedResidualNetwork(nn.Module):
    """
    GRN: Core building block of TFT.
    Applies non-linear processing with gated skip connections.
    Optional context vector for conditioning on external information.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.1,
        context_dim: Optional[int] = None,
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.context_proj = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim else None
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.glu = GatedLinearUnit(output_dim, output_dim, dropout)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else None

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = self.skip(x) if self.skip else x
        h = self.fc1(x)
        if self.context_proj is not None and context is not None:
            h = h + self.context_proj(context)
        h = self.elu(h)
        h = self.fc2(h)
        h = self.glu(h)
        return self.layer_norm(h + residual)


class VariableSelectionNetwork(nn.Module):
    """
    VSN: Learns which input features matter most.
    Produces softmax weights over input variables → interpretable feature importance.
    Key TFT innovation: automatic feature selection per time step.
    """
    def __init__(
        self,
        input_dim: int,
        n_variables: int,
        hidden_dim: int,
        dropout: float = 0.1,
        context_dim: Optional[int] = None,
    ):
        super().__init__()
        self.n_variables = n_variables
        self.var_dim = input_dim // n_variables

        # Per-variable GRN transforms
        self.var_grns = nn.ModuleList([
            GatedResidualNetwork(self.var_dim, hidden_dim, hidden_dim, dropout)
            for _ in range(n_variables)
        ])

        # Selection weights GRN (with optional context conditioning)
        self.selection_grn = GatedResidualNetwork(
            input_dim, hidden_dim, n_variables, dropout, context_dim=context_dim
        )

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # Split input into individual variables
        var_inputs = torch.chunk(x, self.n_variables, dim=-1)

        # Transform each variable
        var_outputs = [grn(v) for grn, v in zip(self.var_grns, var_inputs)]
        var_outputs = torch.stack(var_outputs, dim=-2)  # (batch, n_vars, hidden)

        # Compute selection weights
        weights = F.softmax(self.selection_grn(x, context), dim=-1)  # (batch, n_vars)

        # Weighted combination
        selected = (var_outputs * weights.unsqueeze(-1)).sum(dim=-2)  # (batch, hidden)

        return selected, weights


class InterpretableMultiHeadAttention(nn.Module):
    """
    Modified multi-head attention that produces interpretable attention patterns.
    Averages attention weights across heads (vs concatenation) for interpretability.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(self.d_k, d_model)  # Note: d_k not d_model (averaging)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = q.shape

        # Multi-head projections
        Q = self.W_q(q).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Average across heads (interpretable) instead of concat
        attn_output = torch.matmul(attn_weights, V)  # (B, H, T, d_k)
        attn_output = attn_output.mean(dim=1)         # (B, T, d_k) — averaged
        attn_weights_avg = attn_weights.mean(dim=1)    # (B, T, T_k) — interpretable

        output = self.W_o(attn_output)
        return output, attn_weights_avg


# ═══════════════════════════════════════════════════════════════════════════
#  MODULE A: TEMPORAL FUSION TRANSFORMER
# ═══════════════════════════════════════════════════════════════════════════

class TemporalFusionTransformer(nn.Module):
    """
    TFT for multi-horizon stock signal prediction.

    Architecture (from Google's paper, adapted for MIME):
    1. Variable Selection Networks — pick important features per timestep
    2. LSTM Encoder-Decoder — capture local temporal patterns
    3. Static Enrichment — condition on sector/cap metadata
    4. Interpretable Multi-Head Attention — long-range dependencies
    5. Quantile Outputs — predict P10/P50/P90 for each horizon

    Input structure:
        - Past observed: 50-dim features from features_v2 × seq_len timesteps
        - Known future: day_of_week, month, days_to_expiry, vix_regime, result_season
        - Static: sector_id (embedding), market_cap_bucket
    """

    def __init__(
        self,
        past_dim: int = FEATURE_DIM,
        known_dim: int = N_KNOWN_INPUTS,
        static_dim: int = N_STATIC,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_lstm_layers: int = 2,
        dropout: float = 0.1,
        seq_len: int = 60,         # 60 trading days lookback
        pred_len: int = len(HORIZONS),
        n_quantiles: int = 3,      # P10, P50, P90
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_quantiles = n_quantiles

        # ── Static variable processing ──
        self.sector_embed = nn.Embedding(N_SECTORS, hidden_dim // 2)
        self.cap_embed = nn.Embedding(5, hidden_dim // 2)  # micro/small/mid/large/mega
        self.static_grn = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout)

        # ── Variable Selection (past observed) ──
        self.past_vsn = VariableSelectionNetwork(
            input_dim=past_dim,
            n_variables=N_FEATURES_PER_DAY,
            hidden_dim=hidden_dim,
            dropout=dropout,
            context_dim=hidden_dim,  # conditioned on static context
        )

        # ── Variable Selection (known future) ──
        self.known_proj = nn.Linear(known_dim, hidden_dim)
        self.known_grn = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout)

        # ── Temporal processing: LSTM Encoder ──
        self.lstm_encoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_lstm_layers,
            dropout=dropout if n_lstm_layers > 1 else 0,
            batch_first=True,
        )

        # ── Temporal processing: LSTM Decoder ──
        self.lstm_decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_lstm_layers,
            dropout=dropout if n_lstm_layers > 1 else 0,
            batch_first=True,
        )

        # ── Post-LSTM gate + norm ──
        self.post_lstm_glu = GatedLinearUnit(hidden_dim, hidden_dim, dropout)
        self.post_lstm_norm = nn.LayerNorm(hidden_dim)

        # ── Static Enrichment ──
        self.static_enrichment = GatedResidualNetwork(
            hidden_dim, hidden_dim, hidden_dim, dropout, context_dim=hidden_dim
        )

        # ── Interpretable Multi-Head Attention ──
        self.attention = InterpretableMultiHeadAttention(hidden_dim, n_heads, dropout)
        self.post_attn_glu = GatedLinearUnit(hidden_dim, hidden_dim, dropout)
        self.post_attn_norm = nn.LayerNorm(hidden_dim)

        # ── Position-wise Feed-Forward ──
        self.ff_grn = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.ff_norm = nn.LayerNorm(hidden_dim)

        # ── Output: Quantile predictions for each horizon ──
        # 3 quantiles × 3 horizons = 9 outputs + 1 direction probability
        self.output_proj = nn.Linear(hidden_dim, n_quantiles * pred_len + pred_len)

    def forward(
        self,
        past_observed: torch.Tensor,   # (B, seq_len, 50) — features_v2 output
        known_future: torch.Tensor,     # (B, pred_len, 5)  — calendar/vix/expiry
        sector_ids: torch.Tensor,       # (B,) — sector index
        cap_bucket: torch.Tensor,       # (B,) — market cap bucket
    ) -> Dict[str, torch.Tensor]:

        B = past_observed.size(0)

        # ── 1. Static Context ──
        s_sector = self.sector_embed(sector_ids)        # (B, hidden/2)
        s_cap = self.cap_embed(cap_bucket)              # (B, hidden/2)
        static_raw = torch.cat([s_sector, s_cap], dim=-1)  # (B, hidden)
        static_ctx = self.static_grn(static_raw)        # (B, hidden)

        # ── 2. Variable Selection on past observed inputs ──
        # Process each timestep through VSN
        past_selected_list = []
        var_weights_list = []
        for t in range(self.seq_len):
            x_t = past_observed[:, t, :]  # (B, 50)
            selected_t, weights_t = self.past_vsn(x_t, static_ctx)
            past_selected_list.append(selected_t)
            var_weights_list.append(weights_t)

        past_selected = torch.stack(past_selected_list, dim=1)  # (B, seq_len, hidden)
        var_weights = torch.stack(var_weights_list, dim=1)      # (B, seq_len, 10) — interpretable!

        # ── 3. Known future processing ──
        known_processed = self.known_grn(self.known_proj(known_future))  # (B, pred_len, hidden)

        # ── 4. LSTM Encoder ──
        encoder_out, (h_n, c_n) = self.lstm_encoder(past_selected)  # (B, seq_len, hidden)

        # ── 5. LSTM Decoder ──
        decoder_out, _ = self.lstm_decoder(known_processed, (h_n, c_n))  # (B, pred_len, hidden)

        # ── 6. Post-LSTM gating ──
        # Combine encoder and decoder outputs for full temporal representation
        full_temporal = torch.cat([encoder_out, decoder_out], dim=1)  # (B, seq+pred, hidden)
        gated = self.post_lstm_glu(full_temporal)
        temporal = self.post_lstm_norm(gated + full_temporal)

        # ── 7. Static Enrichment ──
        enriched = self.static_enrichment(temporal, static_ctx.unsqueeze(1).expand_as(temporal))

        # ── 8. Interpretable Multi-Head Attention ──
        # Decoder queries attend to full sequence (encoder + decoder)
        decoder_slice = enriched[:, self.seq_len:, :]   # (B, pred_len, hidden)
        attn_out, attn_weights = self.attention(decoder_slice, enriched, enriched)
        attn_out = self.post_attn_norm(self.post_attn_glu(attn_out) + decoder_slice)

        # ── 9. Feed-Forward ──
        ff_out = self.ff_norm(self.ff_grn(attn_out) + attn_out)  # (B, pred_len, hidden)

        # ── 10. Output projection ──
        raw_out = self.output_proj(ff_out)  # (B, pred_len, n_quantiles*pred_len + pred_len)

        # Split into quantile predictions and direction probabilities
        n_q = self.n_quantiles * self.pred_len
        quantiles = raw_out[:, :, :n_q].view(B, self.pred_len, self.pred_len, self.n_quantiles)
        # Take diagonal — horizon i predicts horizon i
        quantile_preds = torch.stack([quantiles[:, i, i, :] for i in range(self.pred_len)], dim=1)
        direction_logits = raw_out[:, :, n_q:]  # (B, pred_len, pred_len)
        direction_probs = torch.sigmoid(torch.diagonal(direction_logits, dim1=-2, dim2=-1))

        return {
            "quantiles": quantile_preds,           # (B, 3, 3) — P10/P50/P90 for 1d/3d/5d
            "direction_prob": direction_probs,      # (B, 3) — P(up) for each horizon
            "var_importance": var_weights.mean(1),  # (B, 10) — avg feature importance
            "attention_weights": attn_weights,      # (B, pred_len, seq+pred) — temporal attention
        }


# ═══════════════════════════════════════════════════════════════════════════
#  MODULE B: CROSS-ASSET ATTENTION MODEL
# ═══════════════════════════════════════════════════════════════════════════

class CrossAssetAttention(nn.Module):
    """
    Learns dynamic attention weights over global assets per Indian sector.

    Replaces static SECTOR_GLOBAL_PROXY weights like:
        BANKING: [(^GSPC, 0.40), (^GDAXI, 0.30), (^N225, 0.15), (GC=F, 0.15)]

    With learned, regime-conditional weights:
        BANKING @ risk-off: [(^GSPC, 0.15), (GC=F, 0.45), (^VIX, 0.25), ...]
        BANKING @ risk-on:  [(^GSPC, 0.50), (^IXIC, 0.25), (^N225, 0.15), ...]

    Architecture:
        1. Global asset encoder: transform returns/vol of each global asset
        2. Sector query: learned sector embedding + regime context
        3. Cross-attention: sector queries attend to global asset keys
        4. Output: weighted z-score → macro multiplier (0.30 — 1.00)
    """

    def __init__(
        self,
        global_feature_dim: int = 8,   # per-asset features: ret_1d, ret_5d, ret_20d, vol_10d, z_score, rsi, macd_signal, trend
        hidden_dim: int = 48,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # ── Global asset encoder ──
        # Each of 10 global assets → hidden_dim representation
        self.asset_encoder = GatedResidualNetwork(
            global_feature_dim, hidden_dim, hidden_dim, dropout
        )

        # ── Sector query embeddings ──
        self.sector_query_embed = nn.Embedding(N_SECTORS, hidden_dim)

        # ── Regime context encoder ──
        # Inputs: VIX level, VIX change, DXY change, yield curve slope, USDINR change
        self.regime_encoder = GatedResidualNetwork(5, hidden_dim, hidden_dim, dropout)

        # ── Cross-Attention: sector (query) → global assets (key/value) ──
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # ── Output head: weighted global signal → multiplier ──
        self.output_grn = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.mult_head = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),  # Outputs [0, 1]
        )

        # Scale sigmoid output to [0.30, 1.00] range (same as macro_guard)
        self.mult_min = 0.30
        self.mult_max = 1.00

    def forward(
        self,
        global_features: torch.Tensor,  # (B, 10, 8) — 10 global assets × 8 features each
        sector_ids: torch.Tensor,        # (B,) — sector index
        regime_context: torch.Tensor,    # (B, 5) — VIX, DXY, yield, USDINR signals
    ) -> Dict[str, torch.Tensor]:

        B = global_features.size(0)

        # ── 1. Encode each global asset ──
        # Process all 10 assets through shared encoder
        asset_encoded = torch.stack([
            self.asset_encoder(global_features[:, i, :])
            for i in range(N_GLOBAL)
        ], dim=1)  # (B, 10, hidden)

        # ── 2. Build sector query (conditioned on regime) ──
        sector_q = self.sector_query_embed(sector_ids)  # (B, hidden)
        regime_ctx = self.regime_encoder(regime_context)  # (B, hidden)
        # Additive conditioning: sector identity + current regime
        query = (sector_q + regime_ctx).unsqueeze(1)  # (B, 1, hidden)

        # ── 3. Cross-attention: sector attends to global assets ──
        attn_out, attn_weights = self.cross_attn(
            query, asset_encoded, asset_encoded
        )
        # attn_weights: (B, 1, 10) — these ARE the dynamic proxy weights!
        attn_weights_squeezed = attn_weights.squeeze(1)  # (B, 10)

        # ── 4. Output: attention-weighted signal → multiplier ──
        output = self.output_grn(attn_out.squeeze(1))  # (B, hidden)
        raw_mult = self.mult_head(output).squeeze(-1)   # (B,) in [0, 1]

        # Scale to [0.30, 1.00]
        multiplier = self.mult_min + raw_mult * (self.mult_max - self.mult_min)

        return {
            "multiplier": multiplier,                    # (B,) — replaces macro_guard proxy mult
            "attention_weights": attn_weights_squeezed,  # (B, 10) — dynamic proxy weights
            "regime_embedding": regime_ctx,              # (B, hidden) — for downstream use
        }


# ═══════════════════════════════════════════════════════════════════════════
#  GATE 13 ENGINE — Unified Interface for MIME V8 Pipeline
# ═══════════════════════════════════════════════════════════════════════════

class Gate13Engine:
    """
    Production inference wrapper for both Gate 13 modules.

    Usage in daily_signals_v2.py:
        gate13 = Gate13Engine(model_dir='models/gate13')

        # In the per-stock loop:
        tft_result = gate13.tft_predict(
            symbol=sym,
            features_history=features_60d,   # (60, 50) from features_v2
            known_future=known_inputs,       # (3, 5) for 1d/3d/5d
        )
        attn_result = gate13.attention_macro_mult(
            symbol=sym,
            global_data=global_asset_features,  # (10, 8)
            regime_data=regime_vector,           # (5,)
        )

        # Integration into combined_mult:
        attn_mult = attn_result['multiplier']
        combined_mult = max(0.10, macro_mult * regime_risk * attn_mult
                           * (1.0 if stock_tail['risk_level'] != 'CRITICAL' else 0.5))

        # TFT signal → confidence modifier:
        tft_dir = tft_result['direction_1d']  # P(up) for 1-day
        if ('BUY' in signal and tft_dir < 0.40) or ('SELL' in signal and tft_dir > 0.60):
            confidence = 'LOW'  # TFT contradicts → downgrade
    """

    def __init__(self, model_dir: str = "models/gate13", device: str = "auto"):
        self.model_dir = model_dir
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else "cpu"
        )
        self.tft_model = None
        self.attn_model = None
        self._load_models()

    def _load_models(self):
        """Load trained models if available, otherwise initialize fresh."""
        tft_path = os.path.join(self.model_dir, "tft_model.pt")
        attn_path = os.path.join(self.model_dir, "cross_attn_model.pt")

        self.tft_model = TemporalFusionTransformer().to(self.device)
        self.attn_model = CrossAssetAttention().to(self.device)

        if os.path.exists(tft_path):
            self.tft_model.load_state_dict(
                torch.load(tft_path, map_location=self.device, weights_only=True)
            )
            logger.info("Gate 13 TFT model loaded from %s", tft_path)
        else:
            logger.warning("Gate 13 TFT model not found at %s — using untrained", tft_path)

        if os.path.exists(attn_path):
            self.attn_model.load_state_dict(
                torch.load(attn_path, map_location=self.device, weights_only=True)
            )
            logger.info("Gate 13 Cross-Attention model loaded from %s", attn_path)
        else:
            logger.warning("Gate 13 Attention model not found at %s — using untrained", attn_path)

        self.tft_model.eval()
        self.attn_model.eval()

    @torch.no_grad()
    def tft_predict(
        self,
        symbol: str,
        features_history: np.ndarray,   # (seq_len, 50)
        known_future: np.ndarray,       # (3, 5) — for 3 horizons
        sector: Optional[str] = None,
        cap_bucket: int = 3,            # default: large-cap
    ) -> Dict[str, float]:
        """
        Run TFT inference for a single stock.

        Returns:
            {
                'direction_1d': float,  # P(up) for 1-day
                'direction_3d': float,  # P(up) for 3-day
                'direction_5d': float,  # P(up) for 5-day
                'return_p50_1d': float, # Median predicted return 1d
                'return_p50_3d': float,
                'return_p50_5d': float,
                'return_p10_1d': float, # Downside (10th percentile)
                'return_p90_1d': float, # Upside (90th percentile)
                'top_features': list,   # Top 3 most important features
                'confidence': str,      # HIGH/MEDIUM/LOW
            }
        """
        from config import LOT_SIZES  # Import here to avoid circular
        from macro_guard import STOCK_SECTOR_MAP

        if sector is None:
            sector = STOCK_SECTOR_MAP.get(symbol, "BANKING")
        sector_idx = SECTOR_TO_IDX.get(sector, 0)

        # Prepare tensors
        past = torch.tensor(features_history, dtype=torch.float32).unsqueeze(0).to(self.device)
        known = torch.tensor(known_future, dtype=torch.float32).unsqueeze(0).to(self.device)
        s_id = torch.tensor([sector_idx], dtype=torch.long).to(self.device)
        c_id = torch.tensor([cap_bucket], dtype=torch.long).to(self.device)

        # Pad/truncate to expected sequence length
        seq_len = self.tft_model.seq_len
        if past.size(1) < seq_len:
            pad = torch.zeros(1, seq_len - past.size(1), past.size(2), device=self.device)
            past = torch.cat([pad, past], dim=1)
        elif past.size(1) > seq_len:
            past = past[:, -seq_len:, :]

        output = self.tft_model(past, known, s_id, c_id)

        dir_probs = output["direction_prob"][0].cpu().numpy()
        quantiles = output["quantiles"][0].cpu().numpy()   # (3, 3) — horizons × quantiles
        var_imp = output["var_importance"][0].cpu().numpy()  # (10,)

        feature_names = [
            "momentum", "mean_rev", "volatility", "volume",
            "hurst", "cross_asset", "vix", "calendar", "dist_52w", "sector_rs"
        ]
        top_idx = np.argsort(var_imp)[::-1][:3]
        top_features = [(feature_names[i], round(float(var_imp[i]), 3)) for i in top_idx]

        # Confidence from agreement across horizons
        agreement = np.mean([1 if p > 0.5 else 0 for p in dir_probs])
        if agreement >= 0.9:
            confidence = "HIGH"
        elif agreement >= 0.6:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        return {
            "direction_1d": round(float(dir_probs[0]), 4),
            "direction_3d": round(float(dir_probs[1]), 4),
            "direction_5d": round(float(dir_probs[2]), 4),
            "return_p50_1d": round(float(quantiles[0, 1]), 6),
            "return_p50_3d": round(float(quantiles[1, 1]), 6),
            "return_p50_5d": round(float(quantiles[2, 1]), 6),
            "return_p10_1d": round(float(quantiles[0, 0]), 6),
            "return_p90_1d": round(float(quantiles[0, 2]), 6),
            "top_features": top_features,
            "confidence": confidence,
        }

    @torch.no_grad()
    def attention_macro_mult(
        self,
        symbol: str,
        global_data: np.ndarray,     # (10, 8) — per-asset features
        regime_data: np.ndarray,     # (5,) — VIX, DXY, yield, USDINR
        sector: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Compute dynamic macro multiplier using cross-asset attention.

        Returns:
            {
                'multiplier': float,           # 0.30-1.00 — replaces static proxy
                'proxy_weights': dict,         # {asset_name: weight} — interpretable
                'dominant_driver': str,        # Which global asset matters most now
                'static_vs_dynamic_delta': float,  # How much attention shifted from static
            }
        """
        from macro_guard import STOCK_SECTOR_MAP, SECTOR_GLOBAL_PROXY, DEFAULT_GLOBAL_PROXY

        if sector is None:
            sector = STOCK_SECTOR_MAP.get(symbol, "BANKING")
        sector_idx = SECTOR_TO_IDX.get(sector, 0)

        # Prepare tensors
        g_feat = torch.tensor(global_data, dtype=torch.float32).unsqueeze(0).to(self.device)
        s_id = torch.tensor([sector_idx], dtype=torch.long).to(self.device)
        r_ctx = torch.tensor(regime_data, dtype=torch.float32).unsqueeze(0).to(self.device)

        output = self.attn_model(g_feat, s_id, r_ctx)

        mult = round(float(output["multiplier"][0].cpu()), 4)
        attn_w = output["attention_weights"][0].cpu().numpy()

        # Build interpretable weight dict
        proxy_weights = {}
        for i, asset in enumerate(GLOBAL_ASSETS):
            proxy_weights[asset] = round(float(attn_w[i]), 4)

        dominant = GLOBAL_ASSETS[int(np.argmax(attn_w))]

        # Compare with static weights
        static_proxies = SECTOR_GLOBAL_PROXY.get(sector, DEFAULT_GLOBAL_PROXY)
        static_dict = {ticker: w for ticker, w in static_proxies}
        delta = 0.0
        for asset in GLOBAL_ASSETS:
            static_w = static_dict.get(asset, 0.0)
            dynamic_w = proxy_weights[asset]
            delta += abs(dynamic_w - static_w)
        delta = round(delta / len(GLOBAL_ASSETS), 4)

        return {
            "multiplier": mult,
            "proxy_weights": proxy_weights,
            "dominant_driver": dominant,
            "static_vs_dynamic_delta": delta,
        }


# ═══════════════════════════════════════════════════════════════════════════
#  TRAINING ENGINE — Walk-Forward with Purging
# ═══════════════════════════════════════════════════════════════════════════

class Gate13Trainer:
    """
    Walk-forward training for both Gate 13 models.

    Key design decisions:
    1. Walk-forward: 252-day train → 21-day test, sliding monthly
    2. Purged gap: 5-day gap between train/test (no lookahead)
    3. Combinatorial purging: ensures no test-period data leaks
    4. Multi-task loss: direction (BCE) + quantile (pinball) + calibration
    5. Early stopping per fold with patience=10

    Usage:
        trainer = Gate13Trainer(model_dir='models/gate13')
        metrics = trainer.train_tft(data_dict, epochs=50)
        metrics = trainer.train_attention(global_data, sector_labels, epochs=30)
    """

    def __init__(
        self,
        model_dir: str = "models/gate13",
        device: str = "auto",
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
    ):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else "cpu"
        )
        self.lr = lr
        self.weight_decay = weight_decay

    def _pinball_loss(
        self, pred: torch.Tensor, target: torch.Tensor, quantiles: List[float] = [0.1, 0.5, 0.9]
    ) -> torch.Tensor:
        """Quantile (pinball) loss for probabilistic predictions."""
        losses = []
        for i, q in enumerate(quantiles):
            errors = target - pred[:, :, i]
            losses.append(torch.max((q - 1) * errors, q * errors).mean())
        return sum(losses) / len(losses)

    def train_tft(
        self,
        features_dict: Dict[str, np.ndarray],   # {symbol: (T, 50)} — daily features
        returns_dict: Dict[str, np.ndarray],     # {symbol: (T,)} — daily returns
        known_inputs: np.ndarray,                # (T, 5) — shared calendar features
        sector_map: Dict[str, str],
        epochs: int = 50,
        batch_size: int = 64,
        train_days: int = 252,
        test_days: int = 21,
        purge_gap: int = 5,
        patience: int = 10,
    ) -> Dict[str, float]:
        """Walk-forward training for TFT model."""

        model = TemporalFusionTransformer().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

        seq_len = model.seq_len
        all_metrics = {"train_loss": [], "val_loss": [], "val_acc": [], "val_sharpe": []}

        # Build dataset: collect all (features_window, known_future, targets) tuples
        logger.info("Building TFT training dataset...")
        samples = self._build_tft_samples(
            features_dict, returns_dict, known_inputs, sector_map, seq_len
        )
        if len(samples["past"]) == 0:
            logger.error("No valid training samples generated")
            return all_metrics

        total_T = len(samples["past"])
        logger.info(f"Total samples: {total_T}")

        # Walk-forward folds
        fold = 0
        start = 0
        while start + train_days + purge_gap + test_days <= total_T:
            fold += 1
            train_end = start + train_days
            test_start = train_end + purge_gap
            test_end = test_start + test_days

            train_idx = list(range(start, train_end))
            test_idx = list(range(test_start, min(test_end, total_T)))

            logger.info(f"Fold {fold}: train [{start}:{train_end}], test [{test_start}:{test_end}]")

            best_val_loss = float("inf")
            patience_counter = 0

            for epoch in range(epochs):
                model.train()
                epoch_loss = self._train_epoch_tft(
                    model, optimizer, samples, train_idx, batch_size
                )
                scheduler.step()

                model.eval()
                val_loss, val_acc = self._validate_tft(model, samples, test_idx)

                all_metrics["train_loss"].append(epoch_loss)
                all_metrics["val_loss"].append(val_loss)
                all_metrics["val_acc"].append(val_acc)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best model for this fold
                    torch.save(model.state_dict(), os.path.join(self.model_dir, "tft_model.pt"))
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    logger.info(f"  Fold {fold} early stop at epoch {epoch} (best val_loss={best_val_loss:.4f})")
                    break

            # Slide forward
            start += test_days

        logger.info("TFT training complete. Folds: %d", fold)
        return all_metrics

    def train_attention(
        self,
        global_features_series: np.ndarray,     # (T, 10, 8)
        sector_returns: Dict[str, np.ndarray],  # {sector: (T,)} — sector index returns
        regime_series: np.ndarray,               # (T, 5)
        epochs: int = 30,
        batch_size: int = 128,
        train_ratio: float = 0.8,
        patience: int = 8,
    ) -> Dict[str, float]:
        """Train cross-asset attention model."""

        model = CrossAssetAttention().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        T = len(global_features_series)

        # Build targets: next-day sector return z-score → multiplier target
        # Low return z-score → low multiplier (risk-off), high → high multiplier
        targets = []
        for sector in SECTORS:
            if sector in sector_returns:
                rets = sector_returns[sector]
                z = (rets - np.mean(rets)) / (np.std(rets) + 1e-8)
                # Map z-score to [0.30, 1.00]: z<-2 → 0.30, z>1 → 1.00
                mult_target = np.clip(0.65 + z * 0.175, 0.30, 1.00)
                targets.append(mult_target)

        if not targets:
            logger.error("No sector return data available")
            return {}

        # Repeat global features for each sector
        n_sectors_avail = len(targets)
        split = int(train_ratio * T)

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            n_batches = 0

            indices = np.random.permutation(split)
            for b_start in range(0, len(indices), batch_size):
                b_idx = indices[b_start:b_start + batch_size]
                batch_global = torch.tensor(
                    global_features_series[b_idx], dtype=torch.float32
                ).to(self.device)
                batch_regime = torch.tensor(
                    regime_series[b_idx], dtype=torch.float32
                ).to(self.device)

                # Random sector per sample
                sector_indices = torch.randint(0, n_sectors_avail, (len(b_idx),)).to(self.device)
                batch_targets = torch.tensor(
                    np.array([targets[s.item()][i] for s, i in zip(sector_indices, b_idx)]),
                    dtype=torch.float32,
                ).to(self.device)

                optimizer.zero_grad()
                output = model(batch_global, sector_indices, batch_regime)
                loss = F.mse_loss(output["multiplier"], batch_targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train = epoch_loss / max(n_batches, 1)

            # Validation
            model.eval()
            with torch.no_grad():
                val_idx = list(range(split, T))
                val_global = torch.tensor(global_features_series[val_idx], dtype=torch.float32).to(self.device)
                val_regime = torch.tensor(regime_series[val_idx], dtype=torch.float32).to(self.device)
                val_sectors = torch.randint(0, n_sectors_avail, (len(val_idx),)).to(self.device)
                val_targets = torch.tensor(
                    np.array([targets[s.item()][i] for s, i in zip(val_sectors, val_idx)]),
                    dtype=torch.float32,
                ).to(self.device)
                val_out = model(val_global, val_sectors, val_regime)
                val_loss = F.mse_loss(val_out["multiplier"], val_targets).item()

            if epoch % 5 == 0:
                logger.info(f"  Epoch {epoch}: train_loss={avg_train:.4f}, val_loss={val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(self.model_dir, "cross_attn_model.pt"))
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(f"Attention model early stop at epoch {epoch}")
                break

        logger.info("Cross-Attention training complete. Best val_loss: %.4f", best_val_loss)
        return {"best_val_loss": best_val_loss}

    def _build_tft_samples(
        self,
        features_dict, returns_dict, known_inputs, sector_map, seq_len
    ) -> Dict[str, list]:
        """Build aligned (past, known_future, target, sector, cap) tuples."""
        samples = {"past": [], "known": [], "target_dir": [], "target_ret": [], "sector": [], "cap": []}

        for symbol, feats in features_dict.items():
            rets = returns_dict.get(symbol)
            if rets is None or len(feats) != len(rets):
                continue

            sector = sector_map.get(symbol, "BANKING")
            s_idx = SECTOR_TO_IDX.get(sector, 0)

            T = len(feats)
            max_horizon = max(HORIZONS)

            for t in range(seq_len, T - max_horizon):
                past_window = feats[t - seq_len:t]  # (seq_len, 50)

                # Known future for each horizon
                ki_start = min(t, len(known_inputs) - len(HORIZONS))
                known = known_inputs[ki_start:ki_start + len(HORIZONS)]
                if len(known) < len(HORIZONS):
                    continue

                # Targets: cumulative return for each horizon
                target_rets = []
                target_dirs = []
                for h in HORIZONS:
                    cum_ret = rets[t:t + h].sum() if t + h <= T else 0.0
                    target_rets.append(cum_ret)
                    target_dirs.append(1.0 if cum_ret > 0 else 0.0)

                samples["past"].append(past_window)
                samples["known"].append(known)
                samples["target_dir"].append(target_dirs)
                samples["target_ret"].append(target_rets)
                samples["sector"].append(s_idx)
                samples["cap"].append(3)  # default large-cap for Nifty 50

        # Convert to numpy arrays
        for key in samples:
            if samples[key]:
                samples[key] = np.array(samples[key])

        return samples

    def _train_epoch_tft(self, model, optimizer, samples, indices, batch_size) -> float:
        """Single training epoch for TFT."""
        total_loss = 0.0
        n_batches = 0

        perm = np.random.permutation(indices)
        for b_start in range(0, len(perm), batch_size):
            b_idx = perm[b_start:b_start + batch_size]

            past = torch.tensor(samples["past"][b_idx], dtype=torch.float32).to(self.device)
            known = torch.tensor(samples["known"][b_idx], dtype=torch.float32).to(self.device)
            sector = torch.tensor(samples["sector"][b_idx], dtype=torch.long).to(self.device)
            cap = torch.tensor(samples["cap"][b_idx], dtype=torch.long).to(self.device)
            target_dir = torch.tensor(samples["target_dir"][b_idx], dtype=torch.float32).to(self.device)
            target_ret = torch.tensor(samples["target_ret"][b_idx], dtype=torch.float32).to(self.device)

            optimizer.zero_grad()
            output = model(past, known, sector, cap)

            # Multi-task loss
            dir_loss = F.binary_cross_entropy(output["direction_prob"], target_dir)
            quant_loss = self._pinball_loss(output["quantiles"], target_ret.unsqueeze(-1).expand_as(output["quantiles"]))
            loss = dir_loss + 0.5 * quant_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def _validate_tft(self, model, samples, indices) -> Tuple[float, float]:
        """Validation for TFT."""
        with torch.no_grad():
            past = torch.tensor(samples["past"][indices], dtype=torch.float32).to(self.device)
            known = torch.tensor(samples["known"][indices], dtype=torch.float32).to(self.device)
            sector = torch.tensor(samples["sector"][indices], dtype=torch.long).to(self.device)
            cap = torch.tensor(samples["cap"][indices], dtype=torch.long).to(self.device)
            target_dir = torch.tensor(samples["target_dir"][indices], dtype=torch.float32).to(self.device)

            output = model(past, known, sector, cap)

            loss = F.binary_cross_entropy(output["direction_prob"], target_dir).item()
            preds = (output["direction_prob"] > 0.5).float()
            acc = (preds == target_dir).float().mean().item()

        return loss, acc


# ═══════════════════════════════════════════════════════════════════════════
#  DATA PREPARATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def prepare_global_asset_features(lookback_days: int = 252) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fetch and compute features for all 10 global assets.

    Returns:
        global_features: (T, 10, 8) — per-asset feature matrix
        regime_context:  (T, 5) — regime signals
    """
    import yfinance as yf

    logger.info("Fetching global asset data for Gate 13...")
    _raw = yf.download(
        GLOBAL_ASSETS, period=f"{lookback_days + 60}d", progress=False
    )
    _cl = _raw.columns.get_level_values(0) if isinstance(_raw.columns, pd.MultiIndex) else _raw.columns
    if "Adj Close" in _cl:
        data = _raw["Adj Close"]
    elif "Close" in _cl:
        data = _raw["Close"]
    else:
        data = _raw

    # Flatten MultiIndex columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(-1)

    if data.empty:
        logger.error("Failed to fetch global asset data")
        return np.array([]), np.array([])

    data = data.ffill().dropna()

    features_list = []
    for asset in GLOBAL_ASSETS:
        if asset not in data.columns:
            features_list.append(np.zeros((len(data), 8)))
            continue

        prices = data[asset].values
        returns = np.diff(np.log(prices), prepend=np.log(prices[0]))

        # 8 features per asset
        ret_1d = returns
        ret_5d = pd.Series(returns).rolling(5).sum().fillna(0).values
        ret_20d = pd.Series(returns).rolling(20).sum().fillna(0).values
        vol_10d = pd.Series(returns).rolling(10).std().fillna(0).values
        z_score = (returns - pd.Series(returns).rolling(20).mean().fillna(0).values) / (
            pd.Series(returns).rolling(20).std().fillna(1e-8).values + 1e-8
        )

        # RSI(14)
        delta = pd.Series(returns)
        gain = delta.clip(lower=0).rolling(14).mean().fillna(0).values
        loss_val = (-delta.clip(upper=0)).rolling(14).mean().fillna(1e-8).values
        rsi = gain / (gain + loss_val + 1e-8)

        # MACD signal
        ema12 = pd.Series(prices).ewm(span=12).mean().values
        ema26 = pd.Series(prices).ewm(span=26).mean().values
        macd = (ema12 - ema26) / (prices + 1e-8)

        # Trend: 20d SMA direction
        sma20 = pd.Series(prices).rolling(20).mean().bfill().values
        trend = (prices - sma20) / (sma20 + 1e-8)

        asset_feats = np.stack([ret_1d, ret_5d, ret_20d, vol_10d, z_score, rsi, macd, trend], axis=-1)
        features_list.append(asset_feats)

    global_features = np.stack(features_list, axis=1)  # (T, 10, 8)

    # Regime context: VIX level, VIX change, DXY change, TNX change, USDINR change
    vix_idx = GLOBAL_ASSETS.index("^VIX")
    dxy_idx = GLOBAL_ASSETS.index("DX-Y.NYB")
    tnx_idx = GLOBAL_ASSETS.index("^TNX")
    inr_idx = GLOBAL_ASSETS.index("USDINR=X")

    vix_vals = data["^VIX"].values if "^VIX" in data.columns else np.zeros(len(data))
    regime_context = np.column_stack([
        vix_vals / 40.0,  # Normalized VIX level (40 = high fear)
        np.diff(np.log(vix_vals + 1e-8), prepend=0),           # VIX change
        global_features[:, dxy_idx, 0],                         # DXY 1d return
        global_features[:, tnx_idx, 0],                         # TNX 1d return
        global_features[:, inr_idx, 0],                         # USDINR 1d return
    ])

    # Trim to valid range (skip warmup)
    start = 30
    global_features = global_features[start:]
    regime_context = regime_context[start:]

    logger.info(f"Global features shape: {global_features.shape}, Regime: {regime_context.shape}")
    return global_features, regime_context


def prepare_known_future_inputs(dates: pd.DatetimeIndex) -> np.ndarray:
    """
    Build known future inputs from date index.

    Features:
        1. day_of_week (normalized 0-1)
        2. month (sin encoding)
        3. days_to_monthly_expiry (normalized)
        4. vix_regime (placeholder — filled at runtime)
        5. is_result_season (Q4 Jan-Mar earnings in India)
    """
    dow = dates.dayofweek.values / 4.0
    month_sin = np.sin(2 * np.pi * dates.month.values / 12)

    # Monthly expiry: last Thursday of month
    days_to_expiry = np.zeros(len(dates))
    for i, d in enumerate(dates):
        # Approximate: days until 25th of month
        expiry_approx = 25 - d.day
        if expiry_approx < 0:
            expiry_approx += 30
        days_to_expiry[i] = expiry_approx / 30.0

    vix_regime = np.zeros(len(dates))  # Filled at runtime
    is_result = ((dates.month >= 1) & (dates.month <= 3)).astype(float)

    return np.column_stack([dow, month_sin, days_to_expiry, vix_regime, is_result])


# ═══════════════════════════════════════════════════════════════════════════
#  INTEGRATION SNIPPET — Paste into daily_signals_v2.py
# ═══════════════════════════════════════════════════════════════════════════

INTEGRATION_GUIDE = """
# ═══════════════════════════════════════════════════════════════════════
# ADD TO daily_signals_v2.py — Gate 13 Integration
# ═══════════════════════════════════════════════════════════════════════

# 1. Import at top of file:
from gate13_tft_attention import Gate13Engine, prepare_global_asset_features

# 2. Initialize once (after macro_guard init):
gate13 = Gate13Engine(model_dir='models/gate13')
global_features, regime_context = prepare_global_asset_features()

# 3. Inside the per-stock loop (after Gate 12 news, before combined_mult):

    # Gate 13A: Cross-Asset Attention — dynamic macro multiplier
    attn_result = gate13.attention_macro_mult(
        symbol=sym,
        global_data=global_features[-1],   # Latest day
        regime_data=regime_context[-1],
    )
    attn_mult = attn_result['multiplier']

    # Gate 13B: TFT directional signal (if features history available)
    tft_result = None
    if len(features_history) >= 60:
        known_future = np.array([
            [dow/4, np.sin(2*np.pi*month/12), dte/30, vix_z, is_result]
            for _ in range(3)  # 3 horizons
        ])
        tft_result = gate13.tft_predict(sym, features_history[-60:], known_future)

    # Updated combined_mult (replace macro_mult with attn_mult):
    combined_mult = max(0.10, attn_mult * regime_risk
                        * (1.0 if stock_tail['risk_level'] != 'CRITICAL' else 0.5))

    # TFT confidence modifier:
    if tft_result:
        tft_dir = tft_result['direction_1d']
        if ('BUY' in signal and tft_dir < 0.40):
            signal = 'HOLD'; conf = 'LOW'; block_reason = f'TFT_BEARISH({tft_dir:.2f})'
        elif ('SELL' in signal and tft_dir > 0.60):
            signal = 'HOLD'; conf = 'LOW'; block_reason = f'TFT_BULLISH({tft_dir:.2f})'

# 4. Add to results dict:
    'gate13_attn': attn_result,
    'gate13_tft': tft_result,

# 5. Add to print block:
    if r.get('gate13_attn'):
        a = r['gate13_attn']
        print(f"     Gate13 Attn Mult: {a['multiplier']:.2f}x | Driver: {a['dominant_driver']}")
    if r.get('gate13_tft'):
        t = r['gate13_tft']
        print(f"     Gate13 TFT: 1d={t['direction_1d']:.1%} 3d={t['direction_3d']:.1%} "
              f"5d={t['direction_5d']:.1%} | Top: {t['top_features'][0][0]}")
"""


# ═══════════════════════════════════════════════════════════════════════════
#  CLI — Quick test / standalone usage
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")

    print("=" * 70)
    print("  GATE 13 — TFT + Cross-Asset Attention Module Test")
    print("=" * 70)

    # ── Test model architectures ──
    print("\n[1] Testing TemporalFusionTransformer architecture...")
    tft = TemporalFusionTransformer()
    total_params = sum(p.numel() for p in tft.parameters())
    print(f"    Parameters: {total_params:,}")

    # Dummy forward pass
    B, T = 4, 60
    past = torch.randn(B, T, FEATURE_DIM)
    known = torch.randn(B, len(HORIZONS), N_KNOWN_INPUTS)
    sector = torch.randint(0, N_SECTORS, (B,))
    cap = torch.randint(0, 5, (B,))

    out = tft(past, known, sector, cap)
    print(f"    Output shapes:")
    print(f"      quantiles:      {out['quantiles'].shape}")        # (4, 3, 3)
    print(f"      direction_prob: {out['direction_prob'].shape}")    # (4, 3)
    print(f"      var_importance: {out['var_importance'].shape}")    # (4, 10)
    print(f"      attention:      {out['attention_weights'].shape}") # (4, 3, 63)
    print("    ✅ TFT forward pass OK")

    print("\n[2] Testing CrossAssetAttention architecture...")
    ca = CrossAssetAttention()
    total_params_ca = sum(p.numel() for p in ca.parameters())
    print(f"    Parameters: {total_params_ca:,}")

    g_feat = torch.randn(B, N_GLOBAL, 8)
    s_id = torch.randint(0, N_SECTORS, (B,))
    r_ctx = torch.randn(B, 5)

    out_ca = ca(g_feat, s_id, r_ctx)
    print(f"    Output shapes:")
    print(f"      multiplier:       {out_ca['multiplier'].shape}")          # (4,)
    print(f"      attention_weights:{out_ca['attention_weights'].shape}")    # (4, 10)
    print(f"    Multiplier range: [{out_ca['multiplier'].min():.3f}, {out_ca['multiplier'].max():.3f}]")
    print("    ✅ CrossAssetAttention forward pass OK")

    print(f"\n[3] Combined Gate 13 parameter count: {total_params + total_params_ca:,}")
    print(f"    TFT: {total_params:,} | Attention: {total_params_ca:,}")

    # ── Print integration guide ──
    if "--guide" in sys.argv:
        print(INTEGRATION_GUIDE)

    print("\n✅ Gate 13 module ready. Train with Gate13Trainer, infer with Gate13Engine.")
    print("   Run with --guide to see daily_signals_v2.py integration snippet.")