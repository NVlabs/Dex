"""Dextrah Unified - Dexterous manipulation training and deployment framework."""

from dextrah.checkout import check_dex_tensors_beside_dextrah

__version__ = "1.0.0"

# Every process that runs dextrah's nodes imports this package, so a stale engine copy earlier on
# sys.path is refused here, as an ImportError of this import, before any node runs. A script that
# imports dex_tensors before dextrah runs that copy's own import first, so a copy that fails there
# shows its own error instead. dextrah.checkout imports this package back: it is already in
# sys.modules with its __file__ set, which is all the check reads.
check_dex_tensors_beside_dextrah()
