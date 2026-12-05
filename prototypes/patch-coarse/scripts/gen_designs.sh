#!/bin/bash
cd "$(dirname "$0")"
g() { [ -d gpanels/$1 ] || timeout 600 ./dvenv/bin/python dump_gen.py gen $2 "$3" gpanels/$1 || echo "FAILED $1"; }
g sparse3 sparse_3fe '{"n_levels":[100000,100000,100000],"edges_per_level":3}'
g chain3 chain_3fe '{"n_levels":30000}'
g barbell3 barbell_3fe '{"n_levels":20000}'
g clustered3 clustered_3fe '{"n_levels":[50000,50000,50000],"n_clusters":50,"obs_per_cluster":20000,"bridge_obs":5}'
g imbal3 imbalanced_3fe '{"n_levels":[100000,50000,1000],"n_rows":1000000}'
g fixest3 fixest_dgp '{"n_obs":1000000,"dgp_type":"difficult","n_fe":3}'
g akmreal akm_realistic '{"n_workers":200000,"n_firms":10000}'
g akmlow akm_low_mobility '{"n_workers":200000,"n_firms":10000}'
g akmdisc akm_disconnected '{"n_workers":200000,"n_firms":10000}'
g hubk hub_kfe '{"k":3,"n_levels_per_factor":[100000,50000,20000],"n_rows":1000000}'
g randk random_kfe '{"k":4,"n_levels_per_factor":[100000,50000,20000,5000],"n_rows":1000000}'
g disck disconnected_kfe '{"k":3,"n_levels":20000,"n_clusters":100,"obs_per_cluster":10000,"bridge_obs":2}'
g expander2 expander_2fe '{"n_levels":200000,"degree":3}'
g grid2 grid_2fe '{"n_side":700}'
g chain2 chain_2fe '{"n_levels":50000}'
