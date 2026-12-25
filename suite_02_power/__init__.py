"""Boylenet Frontier Suite 2: Electrical, Power & Energy Economics (Ideas #11-#20).

Pure Python standard library, offline-only analysis and simulation modules.
Zero live power, iLO, or UPS mutations; zero speculative watt credit;
zero hardcoded secrets or hardware serial numbers.
"""

from .suite_registry import MODULES, run_all

__all__ = ["MODULES", "run_all"]
