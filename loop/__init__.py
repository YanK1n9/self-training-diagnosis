"""Self-training chains for RRN (design doc §3.3).

A chain = (model, loop, condition, seed). Each round: sample on the round's problems with
the current adapter -> select training data -> continue LoRA SFT for a FIXED number of
steps -> evaluate on the fixed eval set. Every phase runs in its own subprocess so that
vLLM and training never share GPU memory, and every phase is resumable.
"""
