"""Training-only supervision probe (DS-05).

The package diagnoses whether the hand-written ``W`` recommendation teacher is
structurally misaligned with genuinely effective post-practice gains measured
on the 367 training students.  It never reads validation or held-out students
and never imports evaluation or baseline modules.
"""

__all__ = ["data", "probe"]
