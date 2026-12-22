"""Strict training-only interface to the frozen visual graph and its consumers."""

from base8 import gate
from entry8 import install_entry


def install_training(policy, *, batch, plan="entry"):
    if plan not in ("entry", "both", "matched", "down"):
        raise ValueError(plan)
    gate(policy, batch=batch)
    if plan in ("matched", "down"):
        from matched import install

        install(policy, batch, plan == "matched")
    install_entry(policy, plan)
