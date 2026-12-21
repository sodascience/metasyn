"""Module implementing categorical distributions."""

from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
import polars as pl

from metasyn.distribution.base import (
    IMPOSSIBLE_VALUE_PENALTY,
    BaseDistribution,
    BaseFitter,
    builtin_fitter,
    convert_to_series,
    metadist,
)


@metadist(name="core.multinoulli", var_type=["categorical", "discrete", "string"])
class MultinoulliDistribution(BaseDistribution):
    """Categorical distribution using labels and probabilities.

    This class represents a multinoulli (categorical) distribution.
    It is used in cases where there are multiple potential outcomes,
    each with a specified probability. The class stores the labels for each
    category and their corresponding probabilities.

    Parameters
    ----------
    labels : list of str
        The labels for each category in the distribution, representing
        the possible outcomes.
    probs : list of float
        The probabilities or frequencies of each category. These will be
        normalized internally.

    Examples
    --------
    >>> MultinoulliDistribution(labels=["a", "b", "b"], probs=[0.1, 0.3, 0.6])
    >>> MultinoulliDistribution(labels=[1, 3, 6], probs=[0.3, 0.4, 0.3])
    """

    def __init__(
        self,
        labels: Union[npt.NDArray[Union[np.str_, np.int_]], list[Union[str, int]]],
        probs: Union[npt.NDArray[np.double], list[float]]
    ):
        self.labels = np.array(labels)
        self.probs = np.array(probs)
        if np.any(self.probs < 0):
            raise ValueError("Cannot create multinoulli distribution with probabilities < 0.")

        if not np.isclose(np.sum(self.probs), 1):
            warnings.simplefilter("always")
            warnings.warn("Multinoulli probabilities do not add up to 1 "
                          f" ({np.sum(self.probs)}); they will be rescaled.")
        self.probs = self.probs/np.sum(self.probs)

    def _param_dict(self):
        return {"labels": self.labels, "probs": self.probs}

    @classmethod
    def _param_schema(cls):
        return {
            "labels": {"type": "array", "uniqueItems": True},
            "probs": {"type": "array", "items": {"type": "number"}},
        }

    @property
    def _params_formatted(self) -> str:
        n_categories = len(self.labels)
        top_bottom_counts = (4, 3)
        if n_categories <= sum(top_bottom_counts):
            return super()._params_formatted
        sorted_indices = np.argsort(-self.probs)
        top_indices = sorted_indices[:top_bottom_counts[0]]
        bottom_indices = sorted_indices[-top_bottom_counts[1]:]
        top_labels = ", ".join(repr(label) for label in self.labels[top_indices].tolist())
        top_probs = ", ".join(f"{prob:.3f}" for prob in self.probs[top_indices])
        bottom_labels = ", ".join(repr(label) for label in self.labels[bottom_indices].tolist())
        bottom_probs = ", ".join(f"{prob:.3f}" for prob in self.probs[bottom_indices])
        return (
            f"\t- labels: [{top_labels}, ..., {bottom_labels}]\n"
            f"\t- probs: [{top_probs}, ..., {bottom_probs}]\n"
            f"\tShowing {top_bottom_counts[0]+top_bottom_counts[1]} of {n_categories} categories"
        )

    def draw(self):
        return np.random.choice(self.labels, p=self.probs)

    def dtype(self, var_builder_dict: dict) -> str:  # noqa: ARG002
        if isinstance(self.labels[0], int):
            return "Int64"
        return "Categorical"

    def information_criterion(self,
                              values: Union[pl.Series, npt.NDArray]
                              ) -> float:
        series = convert_to_series(values)
        if len(series) == 0:
            return 9999999
        labels, counts = np.unique(series, return_counts=True)
        log_lik = 0.0
        pdict = dict(zip(self.labels, self.probs))
        # Check type of variable and act accordingly.
        if len(self.labels) > 1 and isinstance(self.labels[0], (int, np.int_)):
            log_lik = self._log_like_int(series, labels, counts)
            # See docstring of log_like_int method.
            n_parameters = len(self.probs)-1 + len(self.probs)
        else:
            for lab, count in zip(labels, counts):
                # account for missing values / missing categories
                # We assign a penalty of -30 ~ p~=10^-13
                log_lik += count*(np.log(pdict[lab]) if lab in pdict else -IMPOSSIBLE_VALUE_PENALTY)
            n_parameters = len(self.probs)-1

        return np.log(len(series))*n_parameters - 2*log_lik

    def _log_like_int(
            self,
            series: pl.Series,
            labels: npt.NDArray[np.int_],
            counts: npt.NDArray[np.int_],
            alpha: float = 1.0,
            ) -> float:
        """Information criterion for the integer variant of the multinoulli distribution.

        This information criterion is a little bit different from the BIC, which is why
        the method is split into its own method. The reason is that with the default IC,
        the multinomial distribution is unfairly favored compared to the uniform distribution
        in particular (but really any discrete distribution). Assume for instance that we have a
        uniform distribution [0, 1000], with 10 values, then the log likelihood of the uniform
        distribution would be 10*log(1/1000), while the multinoulli has 10*log(1/10), which is
        much higher. To solve this problem we use additive smoothing:

        https://en.wikipedia.org/wiki/Additive_smoothing

        with parameter alpha = 1. This effectively says that all values in between the observed
        values have a probability of 1/N, where N is the number of total values. However, to
        prevent confusion (and potentially improve the synthesis) is draw from these unobserved
        values. That is why the information criterion for integers is not a true BIC, but a pseudo
        information criterion.

        The number of parameters is also in discussion, since we could imagine another multinoulli
        distribution with equal probs, which would have 'no' parameters. We could also see the
        multinoulli distribution as a dirac delta distribution with probability prefactors. Then it
        is easy to argue that the position of the dirac delta in effect is also a parameter. Thus,
        we choose to add an extra len(self.labels) term to keep the choice of distribution
        consistent.
        """
        log_lik = 0.0
        # Do additive smoothing, assume count of values is equal to that value in initial fit.
        num_event = len(series)
        num_tot_cat = np.max(self.labels)-np.min(self.labels)+1
        num_zero_cat = num_tot_cat - len(self.labels)
        theta = (self.probs*num_event+alpha)/(num_event+num_tot_cat*alpha)
        theta_zero = alpha/(num_event+num_tot_cat*alpha)
        theta_sum = np.sum(theta) + num_zero_cat*theta_zero
        theta_dict = dict(zip(self.labels, theta))
        for lab, count in zip(labels, counts):
            if lab in theta_dict:
                cur_log_like = np.log(theta_dict[lab]/theta_sum)
            else:
                cur_log_like = -IMPOSSIBLE_VALUE_PENALTY
            log_lik += count * cur_log_like
        return log_lik

    @classmethod
    def default_distribution(cls, var_type: Optional[str] = None):
        if var_type == "discrete":
            return cls([3, 6, 8], [0.1, 0.3, 0.6])
        return cls(["a", "b", "c"], [0.1, 0.3, 0.6])


@builtin_fitter(distribution=MultinoulliDistribution,
                var_type=["categorical", "string", "discrete"])
class MultinoulliFitter(BaseFitter):
    """Fitter for multinoulli distribution."""

    distribution: type[MultinoulliDistribution]

    def _fit(self, series: pl.Series, fit_log):
        labels, counts = np.unique(series, return_counts=True)
        probs = counts/np.sum(counts)
        fit_log.add(method=f"Multinoulli distribution with {len(counts)} categories and"
                           f" {counts.sum()} counts.")

        sorted_counts = counts[np.argsort(counts)]
        sorted_labels = labels[np.argsort(counts)]
        text = []
        if len(counts) > 6:
            for i in range(2):
                text.append(f"{sorted_labels[i]}: {sorted_counts[i]}")
            text.append("...")
            for i in range(-2, 0):
                text.append(f"{sorted_labels[i]}: {sorted_counts[i]}")
        else:
            for i in range(len(counts)):
                text.append(f"{sorted_labels[i]}: {sorted_counts[i]}")
        fit_log.add(method=", ".join(text))
        return self.distribution(labels, probs)
