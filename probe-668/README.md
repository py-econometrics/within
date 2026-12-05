# #668 probes

The patch spike (`prototypes/patch-coarse`, from `proto/patch-coarse-space` 9903a850) built
against main 5c43c4af, so its one-level map is main's Schwarz with level subdomains (#665).
Panels: the spike campaign's `akm_slopes` dumps (seed 42), 1M rows. Run each script from here.

Probe switches added to `src/bin/generic.rs` on this branch:
- the rigid `Coarse` arm removed (#661);
- `DROP=hub,rigid,condensed,patch`: leave those column families out of Z;
- `LOCALMIX=1`: the local test's M_w is main's Schwarz cut to the window (level blocks and pairs
  at 1/sqrt(c+1)), while LSMR applies within's own map;
- `CONDTAU=<τ>`: islands keep only the eigenvectors below τ·θmax by the windows' test, in place
  of their whole range (negative, the default: the whole range); the window test is one closure
  used for both supports.

Q1 in within's LSMR: `WLSMR=1` (schwarz_precond::mlsmr on the spike's A_r and map), `q1.sh`, `q1.log`, `q1_results.md`.

Logs: `screen.log` (Schwarz alone against Schwarz + patch, MIX=0), `ablate.log` and
`ablate_lm.log` (families one at a time, without and with LOCALMIX), `tausweep.log` (τ for
islands, then one τ for islands and windows).
