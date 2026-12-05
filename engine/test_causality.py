from __future__ import annotations

import numpy as np

from impact_desk_engine import (
    CausalNewsImpactEngine,
    classify_derivatives_positioning,
    compute_causal_event_impact_arrays,
    compute_causal_gk_bar_sigma,
    compute_causal_rolling_beta_alpha,
    compute_causal_rolling_zscore,
    compute_causal_shannon_entropy,
    detect_target_coin,
    extract_best_image,
    run_kalman_filter_ohlc,
)
import xml.etree.ElementTree as ET


def test_strict_zero_lookahead_and_derivatives_audit() -> None:
    rng = np.random.default_rng(777)
    n = 200
    cutoff = 115

    ts = np.arange(n, dtype=np.float64) * 3600.0
    btc_rets = rng.normal(0.0, 0.005, size=n)
    eth_rets = 1.25 * btc_rets + rng.normal(0.0003, 0.0035, size=n)

    btc_c = 88_000.0 * np.exp(np.cumsum(btc_rets))
    btc_o = np.roll(btc_c, 1)
    btc_o[0] = 88_000.0
    btc_h = np.maximum(btc_o, btc_c) * (1.0 + rng.uniform(0.001, 0.004, size=n))
    btc_l = np.minimum(btc_o, btc_c) * (1.0 - rng.uniform(0.001, 0.004, size=n))
    btc_v = rng.uniform(900.0, 1600.0, size=n)
    eth_c = 3_200.0 * np.exp(np.cumsum(eth_rets))
    fund_base = rng.normal(0.01, 0.004, size=n)

    # Adversarial future shocks strictly after cutoff
    btc_c_s, btc_o_s, btc_h_s, btc_l_s, btc_v_s = btc_c.copy(), btc_o.copy(), btc_h.copy(), btc_l.copy(), btc_v.copy()
    eth_c_s, fund_s = eth_c.copy(), fund_base.copy()
    btc_c_s[cutoff:] *= 2.8
    btc_o_s[cutoff:] *= 2.8
    btc_h_s[cutoff:] *= 3.2
    btc_l_s[cutoff:] *= 2.2
    btc_v_s[cutoff:] *= 15.0
    eth_c_s[cutoff:] *= 0.4
    fund_s[cutoff:] = 0.25

    f_a, _, z_a = run_kalman_filter_ohlc(ts, btc_c)
    f_b, _, z_b = run_kalman_filter_ohlc(ts, btc_c_s)
    sb_a, gk_a = compute_causal_gk_bar_sigma(btc_o, btc_h, btc_l, btc_c, window=24)
    sb_b, gk_b = compute_causal_gk_bar_sigma(btc_o_s, btc_h_s, btc_l_s, btc_c_s, window=24)
    ent_a = compute_causal_shannon_entropy(btc_c, window=24)
    ent_b = compute_causal_shannon_entropy(btc_c_s, window=24)
    b_a, a_a = compute_causal_rolling_beta_alpha(eth_c, btc_c, window=24)
    b_b, a_b = compute_causal_rolling_beta_alpha(eth_c_s, btc_c_s, window=24)
    sar_a, vm_a, vz_a = compute_causal_event_impact_arrays(btc_o, btc_h, btc_l, btc_c, btc_v, window=24)
    sar_b, vm_b, vz_b = compute_causal_event_impact_arrays(btc_o_s, btc_h_s, btc_l_s, btc_c_s, btc_v_s, window=24)
    fz_a = compute_causal_rolling_zscore(fund_base, window=24)
    fz_b = compute_causal_rolling_zscore(fund_s, window=24)

    for arr_a, arr_b in (
        (f_a, f_b), (z_a, z_b), (sb_a, sb_b), (gk_a, gk_b),
        (ent_a, ent_b), (b_a, b_b), (a_a, a_b),
        (sar_a, sar_b), (vm_a, vm_b), (vz_a, vz_b), (fz_a, fz_b),
    ):
        np.testing.assert_allclose(arr_a[:cutoff], arr_b[:cutoff], rtol=0.0, atol=0.0)

    # Derivatives 4-quadrant positioning verification
    q_short = classify_derivatives_positioning(-2.5, 4.2, -0.015, -1.8)
    assert q_short["quadrant"] == "SHORT BUILD"
    q_delev = classify_derivatives_positioning(-4.0, -6.5, -0.02, -2.1)
    assert q_delev["quadrant"] == "LONG DELEVERAGING"

    # Coin routing + image extractor verification
    assert detect_target_coin("Bitcoin dips ahead of FOMC while Solana holds") == "BTC"
    assert detect_target_coin("Solana DEX volume breaks monthly high") == "SOL"
    node = ET.fromstring("<item><title>Test</title></item>")
    assert extract_best_image(node, '<img src="https://decrypt.co/pic.jpg">') == "https://decrypt.co/pic.jpg"

    # Chart impact shock pin check
    idx = 140
    c_ev = btc_c.copy()
    c_ev[idx] = btc_o[idx] * 0.962  # -3.8% shock candle
    l_ev = np.minimum(btc_l, c_ev)
    v_ev = btc_v.copy()
    v_ev[idx] *= 3.4
    sar_e, vm_e, _ = compute_causal_event_impact_arrays(btc_o, btc_h, l_ev, c_ev, v_ev, window=24)
    bars = [
        {"time": int(ts[i]), "open": float(btc_o[i]), "high": float(btc_h[i]), "low": float(l_ev[i]), "close": float(c_ev[i]), "volume": float(v_ev[i]), "sar": float(sar_e[i]), "vol_mult": float(vm_e[i])}
        for i in range(n)
    ]
    ev = CausalNewsImpactEngine().score_news(
        coin="BTC",
        source="Bloomberg",
        title="Emergency tariff escalation sparks sharp Bitcoin futures selloff",
        summary="Macro risk-off wave hits crypto markets.",
        image_url="https://bloomberg.com/img.jpg",
        url="https://bloomberg.com/1",
        timestamp=int(ts[idx]) + 600,
        coin_bars=bars,
    )
    assert ev.chart_impacted is True
    assert ev.impact_bar_time == int(ts[idx])
    assert ev.bias_label == "BEARISH"
    print(f"PASS: Strict causality, derivatives positioning & shock pin verified ({ev.impact_label}).")


if __name__ == "__main__":
    test_strict_zero_lookahead_and_derivatives_audit()
