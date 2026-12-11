"""Seam: trace USD pricing, cached discounts, scope filtering, and conf price parsing."""

from memdrift.budget import trace_cost_usd
from memdrift.build import _load_conf_prices


def test_trace_cost_usd_applies_cached_discount_and_excludes_embed_rerank():
    summaries = [
        {"model": "google/gemini-4-neon", "scope": "reflect", "input_tokens": 1_000_000, "cached_tokens": 400_000,
         "output_tokens": 100_000, "thoughts_tokens": 50_000, "duration_ms": 1200},
        {"model": "local-embed", "scope": "embedding_retain", "input_tokens": 500_000, "cached_tokens": 0, "output_tokens": 0},
        {"model": "ms-marco", "scope": "rerank", "input_tokens": 200_000, "cached_tokens": 0, "output_tokens": 0},
    ]
    # 600k uncached * $3.00 + 400k cached * $0.75 + 150k out+thoughts * $15.00 = 1.80 + 0.30 + 2.25 = $4.35
    c = trace_cost_usd(summaries)
    assert c["calls"] == 1 and c["price_status"] == "priced" and abs(c["usd"] - 4.35) < 1e-6


def test_trace_cost_usd_empty_or_errored_returns_no_traces_never_zero():
    empty = trace_cost_usd([])
    assert empty["usd"] is None and empty["price_status"] == "no traces"
    errored = trace_cost_usd([{"model": "gemini-4-neon", "input_tokens": 100, "output_tokens": 10}], has_error=True)
    assert errored["usd"] is None and errored["price_status"] == "no traces"


def test_trace_cost_usd_override_scopes_to_model_and_unlisted_returns_unset():
    summaries = [
        {"model": "openrouter/my-chal", "scope": "reflect", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 0},
        {"model": "unknown-other", "scope": "reflect", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 0},
    ]
    # Scoped to my-chal: unknown-other stays unpriced -> price: unset
    res = trace_cost_usd(summaries, override={"in": 1.0, "cached": 0.1, "out": 2.0}, override_model="my-chal")
    assert res["usd"] is None and res["price_status"] == "price: unset" and res["unpriced_models"] == ["unknown-other"]

    # Matching single call uses override cleanly
    ok = trace_cost_usd(summaries[:1], override={"in": 1.0, "cached": 0.1, "out": 2.0}, override_model="my-chal")
    assert ok["price_status"] == "priced" and abs(ok["usd"] - 1.0) < 1e-6


def test_load_conf_prices_handles_comments_export_and_invalid_values(tmp_path):
    conf = tmp_path / "chal.conf"
    conf.write_text(
        "MODE=reflect\n"
        "export MODEL='my-model' # inline comment\n"
        "export INPUT_USD=0.30  # per 1M\n"
        "CACHED_USD=0.05 # cached\n"
        "OUTPUT_USD=1.20\n"
    )
    prices, model = _load_conf_prices(conf)
    assert model == "my-model" and prices == {"in": 0.30, "cached": 0.05, "out": 1.20}

    bad = tmp_path / "bad.conf"
    bad.write_text("MODEL=x\nINPUT_USD=not-a-number\nOUTPUT_USD=1.0\n")
    prices_bad, model_bad = _load_conf_prices(bad)
    assert model_bad == "x" and prices_bad is None
