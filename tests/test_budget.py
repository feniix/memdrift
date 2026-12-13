"""Seam: trace USD pricing, cached discounts, scope filtering, prices.toml, and conf price parsing."""

from memdrift.budget import load_prices, trace_cost_usd
from memdrift.build import _load_conf_prices


def test_trace_cost_usd_applies_cached_discount_and_excludes_embed_rerank():
    summaries = [
        {"model": "google/gemini-4-neon", "scope": "reflect", "input_tokens": 1_000_000, "cached_tokens": 400_000,
         "output_tokens": 100_000, "thoughts_tokens": 50_000, "duration_ms": 1200},
        {"model": "local-embed", "scope": "embedding_retain", "input_tokens": 500_000, "cached_tokens": 0, "output_tokens": 0},
        {"model": "ms-marco", "scope": "rerank", "input_tokens": 200_000, "cached_tokens": 0, "output_tokens": 0},
    ]
    # Without explicit cached price, cached defaults to `in`: 1M * $3.00 + 150k * $15.00 = $5.25
    c = trace_cost_usd(summaries)
    assert c["calls"] == 1 and c["price_status"] == "priced" and abs(c["usd"] - 5.25) < 1e-6

    # With explicit cached price in table: 600k * $3.00 + 400k * $0.75 + 150k * $15.00 = $4.35
    c2 = trace_cost_usd(summaries, prices={"gemini-4-neon": {"in": 3.0, "cached": 0.75, "out": 15.0}})
    assert abs(c2["usd"] - 4.35) < 1e-6


def test_trace_cost_usd_empty_or_errored_returns_no_traces_never_zero():
    empty = trace_cost_usd([])
    assert empty["usd"] is None and empty["price_status"] == "no traces"
    errored = trace_cost_usd([{"model": "gemini-4-neon", "input_tokens": 100, "output_tokens": 10}], has_error=True)
    assert errored["usd"] is None and errored["price_status"] == "no traces"


def test_trace_cost_usd_override_requires_model_and_unlisted_returns_unset():
    summaries = [
        {"model": "openrouter/my-chal", "scope": "reflect", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 0},
        {"model": "unknown-other", "scope": "reflect", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 0},
    ]
    # Override with no override_model must NOT price arbitrary models.
    no_model = trace_cost_usd(summaries[:1], override={"in": 1.0, "cached": 0.1, "out": 2.0}, override_model=None)
    assert no_model["usd"] is None and no_model["price_status"] == "price: unset"

    # Scoped to my-chal: unknown-other stays unpriced -> price: unset
    res = trace_cost_usd(summaries, override={"in": 1.0, "cached": 0.1, "out": 2.0}, override_model="my-chal")
    assert res["usd"] is None and res["price_status"] == "price: unset" and res["unpriced_models"] == ["unknown-other"]

    # Matching single call uses override cleanly
    ok = trace_cost_usd(summaries[:1], override={"in": 1.0, "cached": 0.1, "out": 2.0}, override_model="my-chal")
    assert ok["price_status"] == "priced" and abs(ok["usd"] - 1.0) < 1e-6


def test_load_prices_reads_optional_prices_toml_and_limits_input_only_to_jev(tmp_path):
    (tmp_path / "prices.toml").write_text(
        '[models."gpt-6.1-sol"]\nin = 2.50\ncached = 0.25\nout = 10.00\n'
        '[models."jev-latest"]\nin = 0.05\n'
        '[models."ordinary-missing-out"]\nin = 1.00\n'
    )
    table = load_prices(tmp_path)
    assert table["gpt-6.1-sol"] == {"in": 2.50, "cached": 0.25, "out": 10.00}
    assert table["jev-latest"] == {"in": 0.05, "out": 0.0}
    assert "ordinary-missing-out" not in table  # non-Jev models require `out`
    assert "gemini-4-neon" in table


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

    # Invalid price line before MODEL must still parse MODEL and return None prices.
    bad = tmp_path / "bad.conf"
    bad.write_text("INPUT_USD=not-a-number\nMODEL=x\nOUTPUT_USD=1.0\n")
    prices_bad, model_bad = _load_conf_prices(bad)
    assert model_bad == "x" and prices_bad is None
