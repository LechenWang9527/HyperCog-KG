"""CogBox-KG and CogFunc-KG architecture comparison on top of Core_Bal035.

Plan A ("CogBox") replaces the point TransE query geometry with a differentiable
query box: items are scored by how far they sit outside (or inside) a box around
the student's per-KC state. Plan B ("CogFunc") replaces the 303 one-hot state
relation lookups with continuous Chebyshev functional bases evaluated at the
true unquantized mastery / demand / forgetting values.

Both plans share the frozen Core_Bal035 optimization budget (384 steps, 1e-4,
alignment weight 0.10 with 8 typed negatives, structural batch 64) and the
strictly authorized 367-train / 92-valid split only.
"""
