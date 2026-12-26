from typing import Literal, final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from typing_extensions import Self

__all__ = ["PrecomputedWeights", "__version__", "smooth"]

__version__: str

def smooth(
    signal: ArrayLike,
    freq_in: ArrayLike,
    bandwidth: float = 40.0,
    *,
    freq_out: ArrayLike | None = None,
    method: Literal["exact", "truncated"] = "exact",
    n_cores: int | None = 1,
) -> NDArray[np.float64]: ...

@final
class PrecomputedWeights:
    def __new__(
        cls,
        freq_in: ArrayLike,
        bandwidth: float = 40.0,
        *,
        freq_out: ArrayLike | None = None,
        method: Literal["exact", "truncated"] = "exact",
    ) -> Self: ...
    @property
    def freq_in(self) -> NDArray[np.float64]: ...
    @property
    def freq_out(self) -> NDArray[np.float64]: ...
    @property
    def bandwidth(self) -> float: ...
    @property
    def method(self) -> Literal["exact", "truncated"]: ...
    def apply(self, signal: ArrayLike, n_cores: int | None = 1) -> NDArray[np.float64]: ...
    def apply_many(
        self, signals: ArrayLike, n_cores: int | None = None
    ) -> NDArray[np.float64]: ...
