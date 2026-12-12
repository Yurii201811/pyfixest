from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from pyfixest.estimation.formula.model_matrix import (
    ColumnKey,
    ModelMatrix,
    create_model_matrix,
)
from pyfixest.estimation.formula.parse import Formula


def _copied(columns: pd.DataFrame) -> pd.DataFrame:
    """Copy `columns` in one pass, into one new array per dtype.

    The copy keeps the labels and orders the columns by dtype.
    `DataFrame.copy()` copies every block and then consolidates them, which
    reads each column twice when it is selected from several blocks.
    """
    dtypes = columns.dtypes
    parts = []
    for dtype in dtypes.unique():
        part = columns.loc[:, (dtypes == dtype).to_numpy()]
        parts.append(
            pd.DataFrame(
                part.to_numpy(copy=True),
                index=part.index,
                columns=part.columns,
                copy=False,
            )
        )
    return pd.concat(parts, axis=1)


class BatchModelMatrix:
    """The model matrices of one batch, stored as the union of their columns.

    A batch is the models of one multiple estimation that share an estimation
    sample, fixed effects and weights. Their model matrices have the same rows,
    and a column that several of them contain is stored once.

    Attributes
    ----------
    dropped_row_index : frozenset[int]
        Positions of the rows that every model of the batch drops, counted in
        the frame the batch was built from. The other rows are its estimation
        sample.
    columns : pd.DataFrame
        The union of the models' columns on the estimation sample, labeled by
        position.
    """

    def __init__(self, dropped_row_index: frozenset[int]) -> None:
        self.dropped_row_index = dropped_row_index
        self.columns = pd.DataFrame()
        self._position_by_key: dict[ColumnKey, int] = {}
        # Each model's metadata without its columns, and the keys of its columns.
        self._models: dict[int, tuple[ModelMatrix, tuple[ColumnKey, ...]]] = {}
        # True while the union is the first model's frame and nobody has it.
        self._can_hand_out_union = True

    @property
    def models(self) -> tuple[int, ...]:
        """The positions at which `BatchedModelMatrices` received the batch's models."""
        return tuple(self._models)

    def _add(self, model: int, model_matrix: ModelMatrix) -> None:
        """Store the columns of `model_matrix` that the union does not hold yet."""
        keys = model_matrix._stored_column_keys()
        is_new = [key not in self._position_by_key for key in keys]
        n_stored = len(self._position_by_key)
        for key in keys:
            self._position_by_key.setdefault(key, len(self._position_by_key))
        positions = range(n_stored, len(self._position_by_key))
        if not self._models:
            # The first model's frame becomes the union as it is.
            self.columns = model_matrix._data.set_axis(positions, axis=1)
        elif any(is_new):
            # Copy, so that the union does not keep the model's other columns.
            new_columns = model_matrix._data.loc[:, is_new].set_axis(positions, axis=1)
            self.columns = pd.concat([self.columns, _copied(new_columns)], axis=1)
            self._can_hand_out_union = False
        self._models[model] = (
            model_matrix._with_data(pd.DataFrame(index=self.columns.index)),
            keys,
        )

    def model_matrix(self, model: int) -> ModelMatrix:
        """Hand out the model matrix of one model of the batch.

        Each call returns a model matrix with arrays of its own, so that no
        two fitted models share them. While the union is the first model's
        frame, the first model that takes all of it gets that frame, so a
        single fit makes no copy.
        """
        metadata, keys = self._models[model]
        name_by_position = {self._position_by_key[key]: key[1] for key in keys}
        if self._can_hand_out_union and len(keys) == self.columns.shape[1]:
            self._can_hand_out_union = False
            names = [name_by_position[position] for position in self.columns.columns]
            return metadata._with_data(self.columns.set_axis(names, axis=1))
        columns = self.columns.iloc[:, list(name_by_position)]
        return metadata._with_data(
            _copied(columns.set_axis(list(name_by_position.values()), axis=1))
        )


class BatchedModelMatrices:
    """Build the model matrices of one multiple estimation and group them into batches.

    Add the formula of every model that is fitted on `data`. Each model matrix
    is built on its own; models whose model matrices drop the same rows and
    whose formulas have the same fixed effects form one batch. All models
    share the weights, so the models of a batch do too.

    Parameters
    ----------
    data : pd.DataFrame
        The rows the models are fitted on, after sample splitting. It is not
        modified.
    weights, offset, drop_singletons, drop_intercept, context
        Passed to `create_model_matrix` for every model.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        weights: str | None = None,
        offset: str | None = None,
        drop_singletons: bool = False,
        drop_intercept: bool = False,
        context: int | Mapping[str, Any] = 0,
    ) -> None:
        self._data = data
        self._weights = weights
        self._offset = offset
        self._drop_singletons = drop_singletons
        self._drop_intercept = drop_intercept
        self._context = context
        self._n_models = 0
        self._batches: dict[tuple[str | None, frozenset[int]], BatchModelMatrix] = {}

    def add(self, formula: Formula) -> None:
        """Build the model matrix of one model and store it in its batch."""
        model_matrix = create_model_matrix(
            formula=formula,
            data=self._data,
            weights=self._weights,
            offset=self._offset,
            drop_singletons=self._drop_singletons,
            drop_intercept=self._drop_intercept,
            context=self._context,
        )
        dropped_row_index = model_matrix.dropped_row_index
        key = (formula.fixed_effects_key, dropped_row_index)
        if key not in self._batches:
            self._batches[key] = BatchModelMatrix(dropped_row_index)
        self._batches[key]._add(self._n_models, model_matrix)
        self._n_models += 1

    @property
    def batches(self) -> tuple[BatchModelMatrix, ...]:
        """The batches, in the order in which their first models were added."""
        return tuple(self._batches.values())
