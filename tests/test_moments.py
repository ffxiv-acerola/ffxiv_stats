from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ffxiv_stats.moments import Rotation


@pytest.mark.parametrize("t,compute_mgf", [(1, False), (60, True)])
def test_purging_action_moments_skips_individual_resampling(t, compute_mgf):
    rotation_df = pd.DataFrame(
        {
            "action_name": ["A", "A buffed", "B"],
            "base_action": ["A", "A", "B"],
            "d2": [1000, 1100, 2000],
            "n": [3, 2, 2],
            "p_n": 0.56,
            "p_c": 0.14,
            "p_d": 0.24,
            "p_cd": 0.06,
            "l_c": 1500,
            "buffs": 1.0,
            "is_dot": False,
        }
    )
    settings = dict(
        t=t,
        action_delta=5,
        rotation_delta=50,
        rotation_pdf_step=0.5,
        action_pdf_step=0.25,
        compute_mgf=compute_mgf,
    )

    with patch("ffxiv_stats.moments.np.interp", wraps=np.interp) as interp:
        retained = Rotation(rotation_df, **settings)
        retained_interp_calls = interp.call_count
        interp.reset_mock()
        purged = Rotation(rotation_df, purge_action_moments=True, **settings)

        # Each individual action spans more than 10 DPS and would be resampled.
        assert interp.call_count == retained_interp_calls - len(rotation_df)

    assert all(moment is not None for moment in retained.action_moments)
    assert purged.action_moments == [None] * len(rotation_df)
    assert not hasattr(purged, "action_dps_support")
    assert not hasattr(purged, "action_dps_distributions")

    for support, density in zip(
        retained.action_dps_support, retained.action_dps_distributions
    ):
        np.testing.assert_array_equal(np.diff(support), 0.25)
        assert np.trapz(density, support) == pytest.approx(1)

    for attribute in (
        "action_means",
        "action_variances",
        "action_skewness",
        "rotation_mean",
        "rotation_variance",
        "rotation_skewness",
        "rotation_dps_support",
        "rotation_dps_distribution",
    ):
        np.testing.assert_array_equal(
            getattr(purged, attribute), getattr(retained, attribute)
        )

    assert (
        purged.unique_actions_distribution.keys()
        == retained.unique_actions_distribution.keys()
    )
    for name, distribution in retained.unique_actions_distribution.items():
        for key, values in distribution.items():
            np.testing.assert_array_equal(
                purged.unique_actions_distribution[name][key], values
            )
