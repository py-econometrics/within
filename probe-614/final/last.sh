#!/bin/bash
# Global scaling budget 16 vs 2048 on #606's panels (3 rotated rounds), and 16 vs the split at 10M / 20M (one pass).
cd /private/tmp/claude-501/-Users-kristof-Projects-numfaber/1660cefa-12ce-41c4-b1f0-05545b636358/scratchpad/check
for r in 0 1 2; do
  [ $r = 1 ] && order="k16 k2048" || order="k2048 k16"
  BUILDS="$order" ./sweep.sh last606.jsonl /private/tmp/claude-501/-Users-kristof-Projects-numfaber/bb366d31-0158-46be-a9e4-97b9b35be12a/scratchpad/screen/panels/*.npz
done
BUILDS="cur k16" ./sweep.sh last_big.jsonl /private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels/akm_sorting1e4_near_shared_year_10000k.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/c2425e30-4bfd-4325-b19c-cd54323debef/scratchpad/panels/akm_sorting1e4_near_shared_year_20000k_full.npz /private/tmp/claude-501/-Users-kristof-Projects-numfaber/41f52e1a-1ea8-421d-9b68-b7fbb7e81df5/scratchpad/screen/panels/akm_mobility0.001_near_shared_year_10000k.npz
echo DONE
