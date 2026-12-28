"""Prefect entrypoint for the drift monitoring flow (logic in hotel_mlops.flows)."""

import sys

from hotel_mlops.flows.monitoring import monitoring_flow

__all__ = ["monitoring_flow"]

if __name__ == "__main__":
    # local run: python pipelines/monitoring_flow.py [batch.parquet]
    monitoring_flow(batch_path=sys.argv[1] if len(sys.argv) > 1 else None, trigger_mode="subflow")
