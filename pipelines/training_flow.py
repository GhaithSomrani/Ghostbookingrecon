"""Prefect entrypoint for the training / retraining flow (logic in src.flows)."""

from src.flows.training import training_flow

__all__ = ["training_flow"]

if __name__ == "__main__":
    training_flow()
