import polars as pl
import pytest
from pytest import mark

from metasyn.builder import MetaFrameBuilder, VarBuilder
from metasyn.distribution import (
    AsType,
    ColumnReference,
    ContinuousConstantDistribution,
    ContinuousNormalDistribution,
    ContinuousUniformDistribution,
    DateTimeUniformDistribution,
    DateUniformDistribution,
    DiscreteConstantDistribution,
    DiscreteUniformDistribution,
    DurationUniformDistribution,
    IfThenElse,
    IsNull,
    MultinoulliDistribution,
    NADistribution,
    Redraw,
    RegexDistribution,
    Sort,
    StringConstantDistribution,
    TimeUniformDistribution,
    UniqueKeyDistribution,
)
from metasyn.distribution.base import BaseDistribution, DistributionLike, Operator
from metasyn.gmf import parse_gmf_dict
from metasyn.metaframe import MetaFrame
from metasyn.registry import DistributionRegistry


def _compare_dist(dist_orig, dist_new):
    if dist_orig.__class__ != dist_new.__class__:
        return False
    if isinstance(dist_new, BaseDistribution):
        return dist_orig._param_dict() == dist_new._param_dict()
    elif isinstance(dist_new, Operator):
        same = True
        for op in dist_new:
            same &= _compare_dist(getattr(dist_orig, op), getattr(dist_new, op))
        return same
    return dist_orig == dist_new

@mark.parametrize(
    "dist,result,dtype",
    [
        (3 + DiscreteConstantDistribution(10), 13, "Int64"),
        (DiscreteConstantDistribution(10) + 3, 13, "Int64"),
        (3 - DiscreteConstantDistribution(10), -7, "Int64"),
        (DiscreteConstantDistribution(10) - 3, 7, "Int64"),
        (3*DiscreteConstantDistribution(10), 30, "Int64"),
        (DiscreteConstantDistribution(10)*3, 30, "Int64"),
        (10/DiscreteConstantDistribution(2), 5, "Float64"),
        (DiscreteConstantDistribution(10)/2, 5, "Float64"),
        (DiscreteConstantDistribution(3)**DiscreteConstantDistribution(2), 9, "Int64"),
        (2**DiscreteConstantDistribution(3), 8, "Int64"),
        (DiscreteConstantDistribution(2)**3, 8, "Int64"),
        (-DiscreteConstantDistribution(4), -4, "Int64"),
        (IfThenElse(DiscreteConstantDistribution(3) == 3, DiscreteConstantDistribution(4), 5), 4, "Int64"),
        (IfThenElse(DiscreteConstantDistribution(3) != 4, 1, 2), 1, "Int64"),
        (IfThenElse(DiscreteConstantDistribution(3) < 1, 5, DiscreteConstantDistribution(2)), 2, "Int64"),
        (IfThenElse(DiscreteConstantDistribution(3) > 1, 1, 2), 1, "Int64"),
        (IfThenElse(DiscreteConstantDistribution(3) <= 3, 1, 2), 1, "Int64"),
        (IfThenElse(DiscreteConstantDistribution(3) >= 4, 1, 2), 2, "Int64"),
        (IfThenElse(~(DiscreteConstantDistribution(3) == 3), 1, 2), 2, "Int64"),
        (IfThenElse((DiscreteConstantDistribution(3) == 3) & (DiscreteConstantDistribution(4) > 3), 1, 2), 1, "Int64"),
        (IfThenElse((DiscreteConstantDistribution(3) > 4) | (DiscreteConstantDistribution(3) == 3), 6, 7), 6, "Int64"),
        (IfThenElse(True| (DiscreteConstantDistribution(3) > 4), 1, 2), 1, "Int64"),
        (IfThenElse(False & (DiscreteConstantDistribution(3) < 4), 1, 2), 2, "Int64"),
        (DiscreteConstantDistribution(10) + NADistribution(), None, "Int64"),
        (DiscreteConstantDistribution(10) * NADistribution(), None, "Int64"),
        (DiscreteConstantDistribution(10) - None, None, "Int64"),
        (DiscreteConstantDistribution(10) / None, None, "Float64"),
        (DiscreteConstantDistribution(10)**None, None, "Int64"),
        (IfThenElse(NADistribution() == 10, 1, 2), None, "Int64"),
        (IfThenElse(NADistribution() == None, 1, 2), None, "Int64"),
        (IfThenElse((DiscreteConstantDistribution(3) == 3) & None, 1, 2), None, "Int64"),
        (IfThenElse((DiscreteConstantDistribution(3) == 3) | None, 1, 2), None, "Int64"),
        (~NADistribution(), None, "Boolean"),
        (NADistribution() < 3, None, "Boolean"),
        (NADistribution() > 3, None, "Boolean"),
        (NADistribution() != None, None, "Boolean"),
        (IsNull(NADistribution()), True, "Boolean"),
        (IsNull(DiscreteConstantDistribution(2)), False, "Boolean"),
        (NADistribution() != 3, None, "Boolean"),
        (AsType(DiscreteConstantDistribution(2), "string"), "2", "String"),
        (AsType(StringConstantDistribution("2.6"), "float"), 2.6, "Float64"),
        (AsType(StringConstantDistribution("2"), "int"), 2, "Int64"),
        (AsType(ContinuousConstantDistribution(2.5), "int"), 2, "Int64"),
        (IfThenElse(True, 1, 5.5), 1, "Object"),
        (Sort(ContinuousConstantDistribution(1)), 1.0, "Float64"),
        (Sort(DiscreteConstantDistribution(1), reverse=True), 1, "Int64"),
        (Redraw(StringConstantDistribution("test"), counts=1), "test", "String"),
        (Redraw(ContinuousConstantDistribution(1.95), counts=DiscreteConstantDistribution(3)), 1.95, "Float64"),
        (Redraw(DiscreteConstantDistribution(123), num_labels=1), 123, "Int64"),
    ]
)
def test_composed_results(dist, result, dtype, tmpdir):
    builder = MetaFrameBuilder()
    builder.n_rows = 10
    builder.add_column("test")
    builder["test"].distribution = dist
    builder["test"].var_type = "discrete"
    assert builder["test"].dtype == dtype
    mf = builder.fit()
    assert mf.meta_vars[0].draw_series(1, {})[0] == result
    mf_dict = mf.to_dict()
    parse_gmf_dict(mf_dict, validate=True)
    new_mf = mf.from_dict(mf_dict)
    # mf.save_json(tmpdir / "test.json")
    # new_mf = MetaFrame.load_json(tmpdir / "test.json")
    assert _compare_dist(mf["test"].distribution, new_mf["test"].distribution)
    assert mf["test"].dtype == new_mf["test"].dtype
    assert new_mf["test"].distribution.__class__ == mf["test"].distribution.__class__


@mark.parametrize(
    "dist,deps",
    [
        (DiscreteConstantDistribution(3), []),
        (ColumnReference("name"), ["name"]),
        (IfThenElse(ColumnReference("name") == "Bas", 3*ColumnReference("paper"), ColumnReference("other")), ["name", "paper", "other"]),
    ])
def test_dependencies(dist, deps):
    assert set(dist.dependencies) == set(deps)

def test_reference(tmpdir):
    builder = MetaFrameBuilder()
    builder.n_rows = 1
    builder.add_column("a")
    builder.add_column("b")
    builder.add_column("c")
    builder["c"].distribution = DiscreteConstantDistribution(10)
    builder["b"].distribution = ColumnReference("c") + 3
    builder["a"].distribution = ColumnReference("b") * 10
    builder["a"].var_type = "discrete"
    builder["b"].var_type = "discrete"
    builder["c"].var_type = "discrete"
    mf = builder.fit()
    df = mf.synthesize(progress_bar=False)
    assert df["a"][0] == 130
    assert df["b"][0] == 13
    assert df["c"][0] == 10

    mf.save_json(tmpdir / "test.json")
    new_mf = MetaFrame.load_json(tmpdir / "test.json")
    for col in ["a", "b", "c"]:
        assert _compare_dist(mf[col].distribution, new_mf[col].distribution)
        assert mf[col].dtype == new_mf[col].dtype

@mark.parametrize("type_a,type_b,combined_type",
    [
        ("Uint8", "Uint8", "Uint8"),
        ("Int32", "Uint32", "Int64"),
        ("Int32", "Float64", "Float64"),
        ("Time", "Duration", "Time"),
        ("DateTime", "Duration", "DateTime"),
        ("String", "Null", "String"),
        ("Null", "Null", "Null"),
    ]
)
def test_combine_types(type_a, type_b, combined_type):
    res_type = Operator.combine_dtypes(type_a, type_b)
    assert combined_type == res_type

@mark.parametrize("type_a,type_b", [
        ("Time", "String"),
        ("Uint8", "Duration"),
        ("Float", "Date"),
    ])
def test_incompatible_types(type_a, type_b):
    with pytest.raises(ValueError):
        Operator.combine_dtypes(type_a, type_b)


def test_astype():
    dist = AsType(2, "string")
    assert dist.dtype({}) == "String"
    assert isinstance(dist.draw_list(1, {})[0], str)
    dist = AsType(2, "float")
    assert dist.dtype({}) == "Float64"
    assert isinstance(dist.draw_list(1, {})[0], float)
    dist = AsType("2", "int")
    assert dist.dtype({}) == "Int64"
    assert isinstance(dist.draw_list(1, {})[0], int)

@mark.parametrize("reverse", [True, False])
@mark.parametrize("dist_class,dtype", [
    (DiscreteUniformDistribution, "Int64"),
    (ContinuousUniformDistribution, "Float64"),
    (TimeUniformDistribution, "Time"),
    (DateTimeUniformDistribution, "Datetime"),
    (DateUniformDistribution, "Date"),
    (RegexDistribution, "String"),
    (DurationUniformDistribution, "Duration"),
    (MultinoulliDistribution, "Categorical"),
    (NADistribution, "Null"),
    (IfThenElse(ContinuousUniformDistribution(0, 1) > 0.5, NADistribution(),
               DiscreteUniformDistribution.default_distribution()), "Int64")
])
def test_sort(dist_class, dtype, reverse):
    """Test whether the sort operator works correctly."""
    n = 100
    if isinstance(dist_class, DistributionLike):
        sdist = Sort(dist_class, reverse=reverse)
    else:
        sdist = Sort(dist_class.default_distribution(), reverse=reverse)
    assert sdist.dtype({}) == dtype
    sorted_list = sdist.draw_list(n, {})
    try:
        i_null = sorted_list.index(None)
        nulls = i_null, n
        not_nulls = 0, i_null
    except ValueError:
        not_nulls = 0, n
        nulls = n, n
    if reverse:
        assert all([sorted_list[i+1] <= sorted_list[i] for i in range(not_nulls[0], not_nulls[1]-1)])
    else:
        assert all([sorted_list[i+1] >= sorted_list[i] for i in range(not_nulls[0], not_nulls[1]-1)])

    assert all([x is None for x in sorted_list[nulls[0]:nulls[1]]])

    reg = DistributionRegistry.parse("builtin")
    new_dist = reg.from_dict({"distribution": sdist.to_dict(), "type": dtype})
    assert isinstance(new_dist, Sort)
    assert isinstance(new_dist.operand, DistributionLike)

def test_sort_error():
    dist = Sort(ContinuousUniformDistribution(0, 10))
    with pytest.raises(ValueError):
        dist.draw_single({})

def test_sort_saveload(tmpdir):
    mf_file = tmpdir/"test.json"
    dist = Sort(ContinuousNormalDistribution(0, 1), reverse=True)
    builder = MetaFrameBuilder(n_rows=10, auto_add_column=True)
    builder["sorted"].distribution = dist
    mf = builder.fit()
    mf.save_json(mf_file)
    mf = MetaFrame.load_json(mf_file)
    assert mf["sorted"].distribution.reverse
    assert isinstance(mf["sorted"].distribution.operand, BaseDistribution)

@mark.parametrize("save_load", [True, False])
def test_iterative_distribution(tmpdir, save_load):
    mf_file = tmpdir / "test.json"
    builder = MetaFrameBuilder(auto_add_column=True, n_rows=10)
    builder["time"].distribution = ColumnReference("time", offset=-1, default=DiscreteConstantDistribution(0)) + 1
    builder["time_series"].distribution = ColumnReference("time_series", offset=-1, default=0.0) + ContinuousNormalDistribution(0, 1) + 0.03
    builder["fib"].distribution = ColumnReference("fib", offset=-1, default=1) + ColumnReference("fib", offset=-2, default=0)
    mf = builder.fit()
    if save_load:
        mf.save_json(mf_file)
        mf = MetaFrame.load_json(mf_file)
    assert isinstance(mf, MetaFrame)
    df = mf.synthesize()
    assert df["fib"].dtype == pl.Int64
    assert df["fib"][9] == 55
    assert df["time"][9] == 10

def test_offset_reference():
    builder = MetaFrameBuilder(auto_add_column=True, n_rows=10)
    builder["time"].distribution = UniqueKeyDistribution(1, consecutive=True)
    builder["time+1"].distribution = ColumnReference("time", offset=1, default=11)
    builder["time-1"].distribution = ColumnReference("time", offset=-1, default=0)
    df = builder.fit().synthesize()
    print(df["time"] + 1)
    print(df["time+1"])
    assert (df["time"] + 1 == df["time+1"]).all()
    assert (df["time"] - 1 == df["time-1"]).all()

def test_redraw_errors():
    with pytest.raises(ValueError):
        Redraw(DiscreteConstantDistribution(1))
    with pytest.raises(ValueError):
        Redraw(DiscreteConstantDistribution(1), 1, 1)
    with pytest.raises(TypeError):
        Redraw(DiscreteConstantDistribution(1), "test").draw_list(10, {})
    with pytest.raises(ValueError):
        Redraw(DiscreteConstantDistribution(1), 1).draw_single({})
