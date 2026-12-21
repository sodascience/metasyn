"""Module serving as the basis for all metasyn distributions.

The base module contains the ``BaseDistribution`` class,
which is the base class for all distributions.
It also contains the ``ScipyDistribution`` class,
which is a specialized base class for distributions that are built on top of
SciPy's statistical distributions.

Additionally it contains the ``UniqueDistributionMixin`` class,
which is a mixin class that can be used to make a distribution unique
(i.e., one that does not contain duplicate values).

Finally it contains the ``metadist()`` decorator,
which is used to set the class attributes of a distribution.
"""

from __future__ import annotations

import random
from abc import ABC, abstractclassmethod, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, fields
from importlib import metadata
from typing import Any, Optional, Sequence, Union

import numpy as np
import polars as pl
from numpy import typing as npt

from metasyn.privacy import BasePrivacy
from metasyn.util import get_dtype, get_var_type


def _get_dtype(dist_or_val, var_builder_dict):
    if isinstance(dist_or_val, DistributionLike):
        return dist_or_val.dtype(var_builder_dict)
    return str(pl.Series([dist_or_val]).dtype)

def convert_to_series(values: Union[npt.NDArray, pl.Series]) -> pl.Series:
    """Convert list or pandas series to polars series."""
    if not isinstance(values, (pl.Series, np.ndarray)):
        values = pl.Series(values)
    if isinstance(values, pl.Series):
        series = values.drop_nulls()
    else:
        series_array = np.array(values)
        series_array = series_array[~np.isnan(series_array)]
        series = pl.Series(series_array)
    return series

class VarLog():
    """Log book for fitting single variables."""

    attrs = ["created_by", "method", "recipe", "fitter", "bic", "privacy"]

    def __init__(self):
        self.created_by = []
        self.method = []
        self.recipe = []
        self.fitter = []
        self.bic = []
        self.privacy = []

    def add(self, **kwargs) -> VarLog:
        """Add a new entry to the log book.

        Parameters
        ----------
        kwargs:
            Entries to be added to the log book. Choose from
            ["created_by", "method", "recipe", "fitter", "bic", "privacy"] for the keywords.

        Examples
        --------
        >>> vlog = VarLog()
        >>> vlog.add(method="This is a method message", bic=2.34)

        Returns
        -------
            Itself.
        """
        for key, val in kwargs.items():
            getattr(self, key).append(val)
            if isinstance(val, BaseFitter):
                self.add(privacy=val.privacy.describe())
        return self

    def extend(self, other):
        """Extend the varlog with another one.

        Parameters
        ----------
        other:
            The other VarLog object to extend with.

        Returns
        -------
            Itself.
        """
        for attr in self.attrs:
            getattr(self, attr).extend(getattr(other, attr, []))
        return self

    @property
    def creation_method(self) -> dict:
        """Get a dictionary with information on how the distribution was created.

        Returns
        -------
            A dictionary with the keys "created_by" and "fitter".
        """
        if len(self.fitter) == 0:
            fitter = None
        elif len(self.fitter) == 1:
            fitter = self.fitter[0].to_dict()
        else:
            fitter = [f.to_dict() for f in self.fitter]
        return {
            "created_by": " ".join(self.created_by),
            "fitter": fitter,
        }

    def to_dict(self):
        return {attr: self.describe(attr) for attr in self.attrs}

    def to_md(self, name: str) -> str:
        md_str = f"## {name}\n"
        for key in self.attrs:
            if len(getattr(self, key)) == 0:
                continue
            md_str += f"- {key}: {self.describe(key)}\n"
        return md_str

    def describe(self, key: str) -> str:
        """Create a descriptions of one of the keywords."""
        match key:
            case "fitter":
                return " ".join(f.describe() for f in self.fitter)
            case _:
                return " ".join(str(x) for x in getattr(self, key))

    def __str__(self) -> str:
        return "\n".join(self.to_md("").split("\n")[1:])

class BaseFitter(ABC):
    """Base class for fitters."""

    distribution: type[BaseDistribution]
    privacy_type: str = "none"
    version: str = "1.0"
    var_type: Union[str, list[str]] = "unknown"
    plugin: str = "unknown"
    plugin_version: str = "1.0"

    def __init__(self, privacy: BasePrivacy):
        if not isinstance(privacy, BasePrivacy):
            raise TypeError(f"To initialize fitter, supply a Privacy object, not {type(privacy)}.")
        self.privacy = privacy

    def fit(self, values: Union[npt.NDArray, pl.Series],
            fit_log: VarLog | None = None) -> BaseDistribution:
        if fit_log is None:
            fit_log = VarLog()
        pl_series = convert_to_series(values)
        if len(pl_series) == 0:
            fit_log.add(method="Using default distribution, because all values are NA.")
            return self.distribution.default_distribution(get_var_type(pl_series))
        return self._fit(pl_series, fit_log)

    @abstractmethod
    def _fit(self, series: pl.Series, fit_log) -> BaseDistribution:
        raise NotImplementedError

    @classmethod
    def matches_name(cls, name: str) -> bool:
        """Check whether the name matches the fitter.

        Parameters
        ----------
        name: str
            Name to match to the fitter.

        Returns
        -------
        bool:
            Whether the name matches.
        """
        assert cls.distribution.name != "unknown", f"Internal error in class {cls.__name__}"
        return name in (cls.distribution.name.split(".")[1],
                        cls.distribution.name,
                        cls.__name__,
                        )

    @classmethod
    def provides_var_type(cls, var_type: str) -> bool:
        if isinstance(cls.var_type, str):
            return cls.var_type == var_type
        return var_type in cls.var_type

    def to_dict(self):
        return {
            "name": self.__class__.__name__,
            "privacy": self.privacy.to_dict(),
            "version": self.version,
            "plugin": self.plugin,
            "plugin_version": self.plugin_version,
        }

    def describe(self):
        return (f"Fitter {self.__class__.__name__} version {self.version} from plugin "
                f"{self.plugin}-{self.plugin_version}. " + self.privacy.describe())

class DistributionLike(ABC):  #noqa: PLW1641
    """Objects that behave like distributions.

    That includes the BaseDistributions and Operators (which are factually composed distributions).
    """

    def __add__(self, other):
        return PlusOperator(self, other)

    def __radd__(self, other):
        return PlusOperator(other, self)

    def __sub__(self, other):
        return SubOperator(self, other)

    def __rsub__(self, other):
        return SubOperator(other, self)

    def __mul__(self, other):
        return MultiplyOperator(self, other)

    def __rmul__(self, other):
        return MultiplyOperator(other, self)

    def __truediv__(self, other):
        return DivideOperator(self, other)

    def __rtruediv__(self, other):
        return DivideOperator(other, self)

    def __pow__(self, other):
        return PowerOperator(self, other)

    def __rpow__(self, other):
        return PowerOperator(other, self)

    def __neg__(self):
        return SubOperator(0, self)

    def __invert__(self):
        return NotOperator(self)

    def __and__(self, other):
        return AndOperator(self, other)

    def __rand__(self, other):
        return AndOperator(other, self)

    def __or__(self, other):
        return OrOperator(self, other)

    def __ror__(self, other):
        return OrOperator(other, self)

    def __eq__(self, other):
        return EqualsCondition(self, other)

    def __ne__(self, other):
        return NotEqualsCondition(self, other)

    def __lt__(self, other):
        return LessThanCondition(self, other)

    def __gt__(self, other):
        return GreaterThanCondition(self, other)

    def __le__(self, other):
        return OrOperator(LessThanCondition(self, other), EqualsCondition(self, other))

    def __ge__(self, other):
        return OrOperator(GreaterThanCondition(self, other), EqualsCondition(self, other))

    def draw_single(self, synth_dict: dict):
        synth_dict = {} if synth_dict is None else synth_dict
        return self.draw_list(1, synth_dict)

    @property
    def dependencies(self) -> set[str]:
        """The column dependencies of the distribution."""
        return set()

    @abstractmethod
    def draw_reset(self):
        """Reset the distribution so that it will start again from the start."""

    @abstractmethod
    def draw_list(self, n: int, synth_dict: dict):
        """Draw a list of values from the distribution."""

    @abstractmethod
    def to_dict(self) -> dict:
        """Create a dictionary from the distribution like.

        Returns
        -------
            A serialized version of the object.
        """

    @abstractclassmethod  # type: ignore
    def schema(cls) -> dict:
        raise NotImplementedError()

    @abstractclassmethod  # type: ignore
    def from_dict(cls, dist_dict) -> DistributionLike:
        raise NotImplementedError()

    @abstractmethod
    def dtype(self, var_builder_dict: dict) -> str:
        """Get the dtype of the distribution.

        Parameters
        ----------
        var_builder_dict:
            Dictionary containing var_builders for all available columns.
            This is only used for the column reference operator.
        """

@dataclass
class Operator(DistributionLike):
    """Base class for distribution operators.

    These include basic operations such as '+' and '-'.
    """

    def draw_reset(self):
        for operand in self.operands:
            if isinstance(operand, DistributionLike):
                operand.draw_reset()


    def __iter__(self):
        for op_field in fields(self.__class__):
            yield op_field.name

    @abstractmethod
    def compute(self, *args):
        pass

    def draw_single(self, synth_dict: dict):
        all_values = {}
        for op_name in self:
            val = getattr(self, op_name)
            if isinstance(val, DistributionLike):
                all_values[op_name] = val.draw_single(synth_dict)
            else:
                all_values[op_name] = val
        return self.compute(**all_values)

    def draw_list(self, n, synth_dict):
        all_lists = {}
        for op_name in self:
            val = getattr(self, op_name)
            if isinstance(val, DistributionLike):
                all_lists[op_name] = val.draw_list(n, synth_dict)
            else:
                all_lists[op_name] = n*[val]
        results = []
        for i_val in range(n):
            results.append(self.compute(**{name: all_lists[name][i_val]
                                           for name in all_lists.keys()}))
        return results

    @property
    def dependencies(self):
        deps = set()
        for operand in self.operands:
            operand
            if isinstance(operand, DistributionLike):
                deps |= operand.dependencies
        return deps

    @property
    def name(self):
        return f"{self.__class__.__name__}({', '.join('...' for _ in self)})"

    @property
    def operands(self):
        for op_name in self:
            yield getattr(self, op_name)

    def to_dict(self):
        return {
            "name": self.__class__.__name__,
            "operands": [op.to_dict() if isinstance(op, DistributionLike) else op
                         for op in self.operands]
        }

    @classmethod
    def schema(cls):
        return {
            "type": "object",
            "properties": {
                "name": {"const": cls.__name__},
                "operands": {
                    "type": "array",
                    "minItems": len(list(fields(cls))),
                    "maxItems": len(list(fields(cls))),
                },
            },
            "required": ["name", "operands"]
        }

    @classmethod
    def from_dict(cls, dist_dict, reg) -> Operator:
        return cls(*[reg.convert_dist_dict(x) for x in dist_dict["operands"]])

    def dtype(self, var_builder_dict: dict) -> str:
        return self.combine_dtypes(*[_get_dtype(d, var_builder_dict) for d in self.operands])

    @staticmethod
    def combine_dtypes(*all_dtypes) -> str:  # noqa: PLR0911
        dtypes = [d for d in all_dtypes if d != "Null"]
        if len(dtypes) == 0:
            return "Null"

        if all(d == dtypes[0] for d in dtypes):
            return dtypes[0]
        if all(d.startswith("Uint") for d in dtypes):
            return "Uint64"
        if all(d.startswith(("Int", "Uint")) for d in dtypes):
            return "Int64"
        if all(d.startswith(("Int", "Uint", "Float")) for d in dtypes):
            return "Float64"
        if any(d == "Time" for d in dtypes) and all(d in ("Time", "Duration") for d in dtypes):
            return "Time"
        if any(d == "DateTime" for d in dtypes) and all(d in ("DateTime", "Duration")
                                                        for d in dtypes):
            return "DateTime"
        raise ValueError("Incompatible distribution: trying to combine incompatible types"
                         f"{dtypes}")

@dataclass
class Sort(Operator):
    """Operator to sort a column.

    None values are put at the end regardless of whether the sort is reversed. The Sort operator can
    only be used on distributions that are not iteratively computed. An example of this is a
    distribution with a :class:`ColumnReference` to itself.

    Parameters
    ----------
    operand:
        The distribution like object you would like to sort. Can be any distribution of any type.
    reverse:
        Whether to sort in reverse order or not.
    """

    operand: DistributionLike
    reverse: bool = False

    def __iter__(self):
        yield "operand"

    def compute(self, *args, **kwargs):  # noqa: ARG002
        raise ValueError("Cannot sort list that is generated one by one. This happens when you try"
                         " to sort a distribution with a column reference to itself. You can "
                         "however create an intermediate column and sort that.")

    def draw_list(self, n, synth_dict):
        orig_list = self.operand.draw_list(n, synth_dict)
        not_nulls = [x for x in orig_list if x is not None]
        if self.reverse:
            return list(reversed(sorted(not_nulls))) + (n-len(not_nulls))*[None]
        return list(sorted(not_nulls)) + (n-len(not_nulls))*[None]


    def to_dict(self):
        return {
            "name": self.__class__.__name__,
            "operands": [op.to_dict() if isinstance(op, DistributionLike) else op
                         for op in self.operands],
            "reverse": self.reverse
        }

    @classmethod
    def schema(cls):
        return {
            "type": "object",
            "properties": {
                "name": {"const": cls.__name__},
                "operands": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 1,
                },
                "reverse": {"type": "boolean"}
            },
            "required": ["name", "operands"]
        }

    @classmethod
    def from_dict(cls, dist_dict, reg) -> Operator:
        return cls(reg.convert_dist_dict(dist_dict["operands"][0]),
                   reverse=dist_dict.get("reverse", False))



@dataclass
class Redraw(Operator):
    """Reuse values multiple times.

    This can be used to redraw values multiple times. So that for example a name exists more
    than once.

    Parameters
    ----------
    label_distribution:
        Distribution that generates labels, like in the multinoulli distribution. For example,
        this could be the :class:`FakerDistribution` that generates fake names.
    counts:
        How many times a label gets reused. This is incompatible with setting the num_labels
        parameter. Using the counts variable will leave the number of labels to grow with
        the size of the synthetic dataset.
    num_labels:
        How many labels will be generated. This is incompatible with setting the counts. Using
        the num_labels parameter will leave the number of labels to grow with the size of the
        synthetic dataset.

    Raises
    ------
    ValueError
        When both the counts and the num_labels are set or neither are set.
    ValueError
        When the distribution is drawn in one-by-one fashion.
    TypeError
        If the counts value cannot be converted to an integer.
    """

    label_distribution: DistributionLike
    counts: DistributionLike | None | Any = None
    num_labels: int | None = None

    def __post_init__(self):
        if self.num_labels is None and self.counts is None:
            raise ValueError("Set either the number of labels (num_labels) or the counts "
                             "(counts) for the Redraw distribution.")
        if self.num_labels is not None and self.counts is not None:
            raise ValueError("Cannot combine num_labels and counts arguments for Redraw "
                             "distribution, use only one of the two.")

    def compute(self, *args, **kwargs):  # noqa: ARG002
        raise ValueError("Not available in one-by-one form.")

    def draw_list(self, n, synth_dict: dict):
        tot_counts = 0
        labels: list[Any] = []
        if self.counts is None:
            counts = ((n - 1) // self.num_labels) + 1
        else:
            counts = self.counts
        while tot_counts < n:
            if isinstance(counts, DistributionLike):
                new_count = counts.draw_single(synth_dict)
            else:
                new_count = counts
            if isinstance(new_count, float):
                new_count = round(new_count)
            if not isinstance(new_count, int):
                raise TypeError(f"Cannot use count with type ({type(new_count)}), use integer "
                                 "distribution or value.")
            new_count = (counts.draw_single(synth_dict)
                         if isinstance(counts, DistributionLike) else counts)
            labels = labels + (min(n-tot_counts, max(1, new_count))
                               * [self.label_distribution.draw_single(synth_dict)])
            tot_counts += new_count
        random.shuffle(labels)
        return labels

    def dtype(self, var_builder_dict):
        return self.label_distribution.dtype(var_builder_dict)


@dataclass
class IsNull(Operator):
    """Operator to test whether a column is None/null."""

    operand: Any

    def compute(self, operand):
        if operand is None:
            return True
        return False

    def dtype(self, var_builder_dict: dict):  # noqa: ARG002
        return "Boolean"


@dataclass
class EqualsCondition(Operator):
    """Operator to test whether two values are the same."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> bool | None:
        if left_operand is None or right_operand is None:
            return None
        return left_operand == right_operand

    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        return "Boolean"

@dataclass
class IfThenElse(Operator):
    """Ternary operator that tests a condition and returns from two alternatives."""

    condition: Any
    then_operand: Any
    else_operand: Any

    def compute(self, condition: Any, then_operand: Any, else_operand: Any) -> Any:
        if condition is None:
            return None
        return then_operand if condition else else_operand

    def dtype(self, var_builder_dict: dict) -> str:
        then_dtype = _get_dtype(self.then_operand, var_builder_dict)
        else_dtype = _get_dtype(self.else_operand, var_builder_dict)
        if then_dtype == else_dtype:
            return then_dtype
        if then_dtype == "Null":
            return else_dtype
        if else_dtype == "Null":
            return then_dtype
        return "Object"

@dataclass
class PlusOperator(Operator):
    """Add two values together."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand, right_operand):
        if left_operand is None or right_operand is None:
            return None
        return left_operand + right_operand


@dataclass
class MultiplyOperator(Operator):
    """Multiply two values."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> Any:
        if left_operand is None or right_operand is None:
            return None
        return left_operand * right_operand

@dataclass
class DivideOperator(Operator):
    """Divide one value by another."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> Any:
        if left_operand is None or right_operand is None:
            return None
        return left_operand / right_operand

    def dtype(self, var_builder_dict: dict) -> str:
        dtype = super().dtype(var_builder_dict)
        if dtype.startswith(("Uint", "Int")):
            return "Float64"
        return dtype

@dataclass
class SubOperator(Operator):
    """Subtract two values."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> Any:
        if left_operand is None or right_operand is None:
            return None
        return left_operand - right_operand

@dataclass
class PowerOperator(Operator):
    """Raise a value to a power."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> Any:
        if left_operand is None or right_operand is None:
            return None
        return left_operand ** right_operand

@dataclass
class AndOperator(Operator):
    """Logical AND operator between two values."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> bool | None:
        if left_operand is None or right_operand is None:
            return None
        return left_operand and right_operand

@dataclass
class OrOperator(Operator):
    """Logical OR operator between two values."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> bool | None:
        if left_operand is None or right_operand is None:
            return None
        return left_operand or right_operand

@dataclass
class LessThanCondition(Operator):
    """Operator to test whether the left value is less than the right value."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> bool | None:
        if left_operand is None or right_operand is None:
            return None
        return left_operand < right_operand

    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        return "Boolean"

@dataclass
class GreaterThanCondition(Operator):
    """Operator to test whether the left value is greater than the right value."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> bool | None:
        if left_operand is None or right_operand is None:
            return None
        return left_operand > right_operand

    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        return "Boolean"

@dataclass
class NotEqualsCondition(Operator):
    """Operator to test whether two values are not equal."""

    left_operand: Any
    right_operand: Any

    def compute(self, left_operand: Any, right_operand: Any) -> bool | None:
        if left_operand is None or right_operand is None:
            return None
        return left_operand != right_operand

    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        return "Boolean"

@dataclass
class NotOperator(Operator):
    """Logical NOT operator that negates a value."""

    operand: Any

    def compute(self, operand: Any) -> bool | None:
        if operand is None:
            return None
        return not operand


    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        return "Boolean"


@dataclass
class AsType(Operator):
    """Convert from one type to another.

    Only to string, integer and float are supported.
    """

    operand: Any
    to_type: str

    def __iter__(self):
        yield "operand"

    def compute(self, operand: Any) -> Any | None:
        if operand is None:
            return None
        match self.to_type:
            case "string":
                return str(operand)
            case "int":
                return int(operand)
            case "float":
                return float(operand)
            case _:
                raise ValueError("Cannot convert to other types than 'string', 'int' or 'float'")

    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        match self.to_type:
            case "string":
                return "String"
            case "int":
                return "Int64"
            case "float":
                return "Float64"
            case _:
                raise ValueError(f"AsType has the wrong type: '{self.to_type}'")

    @classmethod
    def schema(cls):
        return {
            "type": "object",
            "properties": {
                "name": {"const": cls.__name__},
                "to_type": {"type": "string"}
            },
            "required": ["name", "operand", "to_type"]
        }

    def to_dict(self) -> dict:
        op = self.operand
        return {
            "name": self.__class__.__name__,
            "operand": op.to_dict() if isinstance(op, DistributionLike) else op,
            "to_type": self.to_type,
        }

    @classmethod
    def from_dict(cls, dist_dict, reg) -> AsType:
        return cls(reg.convert_dist_dict(dist_dict["operand"]), dist_dict["to_type"])


class ColumnReference(DistributionLike):
    """Gets the value(s) from a column.

    The column reference can be used in two different ways: by referencing another column, or by
    referencing itself.

    The usual usage is referencing another column, in which case the values are simply copied.

    When self-referencing, it behaviors changes. It will force the values to be calculated one
    by one, and it can read the values that have been generated in the current column. It can use
    negative offsets to refer to previous values.

    Parameters
    ----------
    ref_name:
        Name of the column to be copied/calculated.
    offset:
        The row index offset from which to read the value. For example with offset=-1, the row
        before the current row is being referenced. For self-references, only offsets smaller than
        0 should be used.
    default:
        Default value to be used when the index is out of range. Can be used for setting the
        starting values. The default can be either a literal value, or a distirbution itself.
    """

    def __init__(self, ref_name, offset: int = 0, default: Any = None):
        self.ref_name = ref_name
        self.offset = offset
        self.default = default

    def _get_cur_index(self, synth_dict: dict) -> int:
        if isinstance(synth_dict[self.ref_name], list):
            return len(synth_dict[self.ref_name])
        return min(len(col) for col in synth_dict.values())

    def draw_single(self, synth_dict: dict) -> Any:
        data = synth_dict[self.ref_name]
        cur_index = self._get_cur_index(synth_dict)
        index = cur_index + self.offset
        if index >= 0 and index < len(data):
            return data[index]
        return (self.default if not isinstance(self.default, DistributionLike)
                else self.default.draw_list(1, synth_dict)[0])

    def draw_list(self, n: int, synth_dict: dict) -> list:  # noqa: ARG002
        if self.offset == 0:
            return synth_dict[self.ref_name].to_list()
        if self.offset > 0:
            return synth_dict[self.ref_name].to_list()[self.offset:] + self.offset*[self.default]
        else:
            return (-self.offset)*[self.default] + synth_dict[self.ref_name].to_list()[:self.offset]

    @property
    def dependencies(self) -> set:
        return set([self.ref_name])

    def draw_reset(self):
        pass

    @property
    def name(self) -> str:
        return f"ref{{\"{self.ref_name}\"}}"

    def to_dict(self) -> dict:
        default = (self.default.to_dict() if isinstance(self.default, DistributionLike)
                   else self.default)
        return {
            "name": self.__class__.__name__,
            "ref_name": self.ref_name,
            "offset": self.offset,
            "default": default,
        }

    @classmethod
    def from_dict(cls, dist_dict, reg) -> ColumnReference:
        default = dist_dict.get("default", None)
        # if isinstance(default, dict):
            # default = reg.convert_dist_dict(default)
        return cls(dist_dict["ref_name"], offset=dist_dict.get("offset", 0),
                   default=reg.convert_dist_dict(default))

    @classmethod
    def schema(cls) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "ref_name": {"type": "string"},
                "offset": {"type": "integer"},
                "default": {},
            },
            "required": ["name", "ref_name"],
        }

    def dtype(self, var_builder_dict: dict) -> str:
        try:
            if var_builder_dict[self.ref_name].name == self.ref_name:
                if isinstance(self.default, DistributionLike):
                    return self.default.dtype(var_builder_dict)
                return str(pl.Series([self.default]).dtype.base_type())
            return var_builder_dict[self.ref_name].dtype
        except KeyError:
            return "unknown"

class BaseDistribution(DistributionLike):
    """Abstract base class to define a distribution.

    All distributions should be derived from this class, and should implement
    the following methods:
    :meth:`~_fit`,
    :meth:`~draw`,
    :meth:`~_param_dict`,
    :meth:`~_param_schema`,
    :meth:`~default_distribution`
    and ``__init__``.
    """

    name: str = "unknown"
    """The identifier for the implemented distribution"""
    var_type: Union[str, Sequence[str]] = "unknown"
    """The variable type of the distribution"""
    unique: bool = False
    """Whether the distribution creates only unique values"""
    version: str = "1.0"
    """Version of the implemented distribution"""

    def draw_single(self, synth_dict: dict):  # noqa: ARG002
        return self.draw()

    @abstractmethod
    def draw(self) -> object:
        """Draw a random element from the fitted distribution."""

    def draw_reset(self) -> None:
        """Reset the drawing of elements to start again."""

    @property
    def _params_formatted(self) -> str:
        return "\n".join(
            f"\t- {param}: {value}" for param,
            value in self._param_dict().items()
        )

    def __str__(self) -> str:
        """Return an easy to read formatted string for the distribution."""
        return (
            f"- Type: {self.name}\n"
            f"- Parameters:\n"
            f"{self._params_formatted}\n"
        )

    @abstractmethod
    def _param_dict(self):
        """Get dictionary with the parameters of the distribution."""

    def to_dict(self) -> dict:
        """Convert the distribution to a dictionary."""
        return {
            "name": self.name,
            "version": self.version,
            "class_name": self.__class__.__name__,
            "unique": self.unique,
            "parameters": deepcopy(self._param_dict()),
        }

    @classmethod
    @abstractmethod
    def _param_schema(cls):
        """Get schema for the parameters of the distribution."""

    @classmethod
    def schema(cls) -> dict:
        """Create sub-schema to validate GMF file."""
        return {
            "type": "object",
            "properties": {
                "name": {"const": cls.name},
                "version": {"type": "string"},
                "class_name": {"const": cls.__name__},
                "unique": {"const": cls.unique},
                "parameters": {
                    "type": "object",
                    "properties": cls._param_schema(),
                    "required": list(cls.default_distribution()._param_dict())
                }
            },
            "required": ["name", "class_name", "parameters"]
        }

    @classmethod
    def from_dict(cls, dist_dict: dict) -> BaseDistribution:
        """Create a distribution from a dictionary."""
        return cls(**dist_dict["parameters"])

    def information_criterion(self, values: pl.Series | npt.NDArray) -> float: # noqa: ARG002
        """Get the BIC value for a particular set of values.

        Parameters
        ----------
        values: array_like
            Values to determine the BIC value of.
        """
        return 0.0

    @classmethod
    def matches_name(cls, name: str) -> bool:
        """Check whether the name matches the distribution.

        Parameters
        ----------
        name: str
            Name to match to the distribution.

        Returns
        -------
        bool:
            Whether the name matches.
        """
        assert cls.name != "unknown", f"Internal error in class {cls.__name__}"
        return name in (cls.name.split(".")[1],
                        cls.name,
                        cls.__name__,
                        )

    @classmethod
    def provides_var_type(cls, var_type: str) -> bool:
        if isinstance(cls.var_type, str):
            return cls.var_type == var_type
        return var_type in cls.var_type

    @classmethod
    @abstractmethod
    def default_distribution(cls, var_type: Optional[str] = None) -> BaseDistribution:
        """Get a distribution with default parameters."""
        return cls()

    def draw_list(self, n: int, synth_dict: dict) -> list:  #noqa: ARG002
        """Draw a list of values from the distribution.

        Parameters
        ----------
        n:
            Number of items to draw from the distribution.

        Raises
        ------
        NotImplementedError:
            If the distribution hasn't implemented a draw_list.

        Returns
        -------
            List of values.
        """
        return [self.draw() for _ in range(n)]

    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        if isinstance(self.var_type, str):
            dtype = get_dtype(self.var_type)
            assert dtype is not None
            return dtype
        raise NotImplementedError("f{self.__class__.__name__} has not implemented dtype when having"
                                  " multiple.")

def metadist(
        name: Optional[str] = None,
        var_type: Optional[Union[str, list[str]]] = None,
        unique: Optional[bool] = None,
        version: Optional[str] = None):
    """Decorate class to create a distribution with the right properties.

    Parameters
    ----------
    name:
        Name that identifies the distribution uniquely, e.g. core.uniform, core.regex.
        The name should use a period (.) so that the first part is the namespace (e.g. core),
        and the second part the name of the distribution.
    var_type:
        Variable type of the distribution, e.g. continuous, categorical, string.
    unique:
        Whether the distribution is unique or not.
    version:
        Version of the distribution. Increment this to ensure that compatibility is
        properly handled.

    Returns
    -------
    cls:
        Class with the appropriate class variables.
    """
    def _wrap(cls):
        if name is not None:
            cls.name = name
        if var_type is not None:
            cls.var_type = var_type
        if unique is not None:
            cls.unique = unique
        if version is not None:
            cls.version = version
        if cls.__doc__ is None:
            return cls
        cls.__doc__ = cls.__doc__.rstrip(" ")
        if not cls.__doc__.endswith("\n"):
            cls.__doc__ += "\n"
        cls.__doc__ += f"""
    Attributes
    ----------
    name:
        {cls.name}
    unique:
        {cls.unique}
    version:
        {cls.version}
    var_type:
        {cls.var_type}
    """
        return cls

    return _wrap


def metafit(
        distribution: Optional[type[BaseDistribution]] = None,
        var_type: Optional[Union[str, list[str]]] = None,
        version: Optional[str] = None,
        privacy_type: Optional[str] = None,
        plugin: Optional[str] = None,
        plugin_version: Optional[str] = None):
    """Decorate class to create a fitter with the correct class attributes.

    Parameters
    ----------
    distribution:
        Class that the fitter will return after a succesful fit.
    var_type:
        Variable type(s) that the fitter implements, e.g. continuous, categorical, string.
    version:
        Version of the fitter. Increment this to ensure that compatibility is
        properly handled.
    privacy_type:
        Privacy class/implementation of the fitter.
    plugin:
        Name of the plugin for the fitter or builtin (if part of metasyn itself).
    plugin_version:
        Version of the plugin used.

    Returns
    -------
    cls:
        Class with the appropriate class variables.
    """
    def _wrap(cls):
        if distribution is not None:
            cls.distribution = distribution
        if var_type is not None:
            cls.var_type = var_type
        # if unique is not None:
            # cls.unique = unique
        if privacy_type is not None:
            cls.privacy_type = privacy_type
        if version is not None:
            cls.version = version
        if plugin is not None:
            cls.plugin = plugin
        if plugin_version is not None:
            cls.plugin_version = plugin_version

        if cls.__doc__ is None:
            return cls
        cls.__doc__ = cls.__doc__.rstrip(" ")
        if not cls.__doc__.endswith("\n"):
            cls.__doc__ += "\n"
        cls.__doc__ += f"""
    Attributes
    ----------
    dist_class:
        {cls.distribution}
    version:
        {cls.version}
    var_type:
        {cls.var_type}
    privacy:
        {cls.privacy_type}
    """
        return cls

    return _wrap

def builtin_fitter(
        distribution: Optional[type[BaseDistribution]] = None,
        var_type: Optional[Union[str, list[str]]] = None,
        version: Optional[str] = None,
        privacy_type: Optional[str] = None):
    """Decorate builtin fitters.

    Parameters
    ----------
    distribution:
        Class that the fitter will return after a succesful fit.
    var_type:
        Variable type(s) that the fitter implements, e.g. continuous, categorical, string.
    version:
        Version of the fitter. Increment this to ensure that compatibility is
        properly handled.
    privacy_type:
        Privacy class/implementation of the fitter.

    Returns
    -------
    cls:
        Class with the appropriate class variables.
    """
    __version__ = metadata.version("metasyn")
    def _wrap(cls):
        wrapper = metafit(distribution, var_type, version, privacy_type,
                          plugin="builtin", plugin_version=__version__)
        return wrapper(cls)

    return _wrap

class ScipyDistribution(BaseDistribution):
    """Base class for numerical distributions using Scipy.

    This base class makes it easy to implement new numerical
    distributions. It can also be used for non-Scipy distributions,
    provided the distribution implements `logpdf`, `rvs` and `fit` methods.
    """

    @property
    def n_par(self) -> int:
        """int: Number of parameters for distribution."""
        return len(self.par)

    def __getattr__(self, attr: str):
        """Get attribute for easy access to parameters.

        Parameters
        ----------
        attr:
            Attribute to retrieve. If the attribute is a parameter
            name, then retrieve that parameter, otherwise use the default
            implementation for getting the attribute.

        Returns
        -------
        object:
            Parameter or attribute.
        """
        if attr != "par" and attr in self.par:
            return self.par[attr]
        return object.__getattribute__(self, attr)

    def _param_dict(self):
        return self.par

    def draw(self):
        val = self.dist.rvs()
        if self.var_type == "discrete":
            return int(val)
        return val

    def draw_list(self, n: int, synth_dict: dict) -> list:  #noqa: ARG002
        values = self.dist.rvs(n)
        if self.var_type == "discrete":
            values = values.astype(np.int64)
        return list(values)

    def information_criterion(self, values):
        vals = convert_to_series(values)
        if len(vals) == 0:
            return 2 * self.n_par
        return self._information_criterion(vals)

    def _information_criterion(self, values):
        return np.log(len(values)) * self.n_par - 2 * np.sum(self.dist.logpdf(values))


class ScipyFitter(BaseFitter):
    """Base fitter for scipy distributions."""

    def _fit(self, series, fit_log):
        param = self.distribution.scipy_class.fit(series)  # type: ignore  # All derived classes have dist_class
        fit_log.add(method="Using a scipy distribution.")
        return self.distribution(*param)



@metadist(unique=True)
class UniqueDistributionMixin(BaseDistribution):
    """Mixin class to make unique version of base distributions.

    This mixin class can be used to extend base distribution classes, adding
    functionality that ensures generated values are unique. It overrides
    the `draw` method of the base class, adding a check to prevent duplicate
    values from being drawn. If a duplicate value is drawn, it retries up to
    1e5 times before raising a ValueError.

    The `UniqueDistributionMixin` is used in various unique metasyn distribution
    variations, such as `UniqueFakerDistribution` and `UniqueRegexDistribution`.
    """

    def __new__(cls, *args, **kwargs):  # noqa
        instance = super().__new__(cls)
        instance.key_set: set[Any] = set()
        return instance

    def draw_reset(self):
        self.key_set = set()

    def draw(self) -> object:
        n_retry = 0
        while n_retry < 1e5:
            new_val = super().draw()  # type: ignore
            if new_val not in self.key_set:
                self.key_set.add(new_val)
                return new_val
            n_retry += 1
        raise ValueError(f"Failed to draw unique string after {n_retry} tries.")

    def information_criterion(self, values: pl.Series | npt.NDArray): # noqa: ARG002
        return 9999999


