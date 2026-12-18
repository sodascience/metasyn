"""Module to test the registry and registry list classes."""

import pytest
from pytest import mark, raises

from metasyn.distribution.base import BaseDistribution
from metasyn.distribution.categorical import MultinoulliDistribution
from metasyn.distribution.faker import FakerDistribution
from metasyn.distribution.normal import ContinuousNormalDistribution, DiscreteNormalDistribution
from metasyn.distribution.regex import RegexDistribution, UniqueRegexDistribution
from metasyn.distribution.uniform import ContinuousUniformDistribution, DiscreteUniformDistribution
from metasyn.registry import DistributionRegistry


@mark.parametrize("input", ["builtin", "fake-name"])
def test_plist_init(input):
    """Test whether the initialization works correctly."""
    if input == "fake-name":
        with pytest.raises(ValueError):
            DistributionRegistry.parse(input)
    else:
        plist = DistributionRegistry.parse(input)
        assert issubclass(plist.find_distribution("core.regex", var_type="string"),
                          BaseDistribution)


@mark.parametrize(
    "dist_str,var_type,is_unique,dist",
    [
        ("multinoulli", "string", False, MultinoulliDistribution),
        ("multinoulli", "discrete", False, MultinoulliDistribution),
        ("uniform", "continuous", False, ContinuousUniformDistribution),
        ("uniform", "discrete", False, DiscreteUniformDistribution),
        ("normal", "continuous", False, ContinuousNormalDistribution),
        ("normal", "discrete", False, DiscreteNormalDistribution),
        ("faker", "string", False, FakerDistribution),
        ("regex", "string", False, RegexDistribution),
        ("regex", "string", True, UniqueRegexDistribution),
    ]
)
def test_find_distribution(dist_str, var_type, is_unique, dist):
    """Test whether distributions can be found using the registries."""
    registry_list = DistributionRegistry.parse("builtin")
    dist_class = registry_list.find_distribution(dist_str, var_type=var_type, unique=is_unique)
    assert dist == dist_class
    if "faker" in dist_str:
        with raises(ValueError):
            registry_list.find_distribution("this is not a distribution", "string")
    new_class = registry_list.find_distribution(dist_class.__name__, var_type=var_type,
                                                unique=is_unique)
    assert new_class == dist_class


def test_find_fitter():
    registry = DistributionRegistry.parse("builtin")
    with pytest.raises(ValueError):
        registry.find_fitters("uniform", None)
    with pytest.raises(ValueError):
        registry.find_fitters("unknown", None)
    with pytest.raises(ValueError):
        registry.find_fitters("uniform", var_type="string")
