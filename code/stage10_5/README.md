# Stage 10.5: Full Legal Simple-Path Closure Certification

Certifies all 58 historical local-sensor closure records (25 independent maximum-k jobs) in the full legal simple-path space without restricting paths to frozen origin-DAGs, using three sequential tiers:

1. **Tier 1 (`reduced_cost_extension`)**: Analytic reduced-cost extension reusing exact integer origin-DAG duals and total excess-cost invariants.
2. **Tier 2 (`full_graph_reduced_cost_pricing`)**: Exact integer maximum-label propagation over the full reachable physical product-state graph.
3. **Tier 3 (`full_cyclic_product_outer`)**: Outer cyclic product-graph LP with exact column-residual integer correction.

## Quick Commands
```bash
python run_stage10_5.py --selftest
python run_stage10_5.py --verify-only --data-root /path/to/TransportationNetworks
```
