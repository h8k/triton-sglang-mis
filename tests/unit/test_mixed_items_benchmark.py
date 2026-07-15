from __future__ import annotations

import numpy as np
import pytest

from ci.benchmark_mixed_items import generate_item_counts, parse_item_quantiles


def test_generated_mixed_item_distribution_matches_requested_quantiles() -> None:
    points = parse_item_quantiles("0:2,0.25:50,0.5:150,0.75:200,0.99:350,1:500")
    values = generate_item_counts(points, 1001, seed=1234)

    assert min(values) == 2
    assert np.percentile(values, 25) == pytest.approx(50, abs=1)
    assert np.percentile(values, 50) == pytest.approx(150, abs=1)
    assert np.percentile(values, 75) == pytest.approx(200, abs=1)
    assert np.percentile(values, 99) == pytest.approx(350, abs=1)
    assert max(values) == 500
    assert values != sorted(values)


@pytest.mark.parametrize(
    "value",
    (
        "0.25:50,1:350",
        "0:2,0.5:150",
        "0:2,0.5:150,0.5:200,1:350",
        "0:2,0.5:150,1:100",
        "0:0,1:350",
    ),
)
def test_invalid_mixed_item_quantiles_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        parse_item_quantiles(value)
