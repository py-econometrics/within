# #668 Q5: one config dial?

**Answer.** No public coarse-space dial. τ is fixed at 1e-2, and island cap, θ, hub threshold and
hub cap stay internal. The public config is the two climb rules (Q4). If a dial is ever needed,
make it a memory budget that the build enforces (the declared factor budget, `L ≤ n_obs`,
already makes the rung decline), not τ.

The windows' τ was swept from "no windows" (`DROP=patch`) to 0.1 on every cell at 1M and 4M, with
the rest of the Q3 candidate fixed. One run each, within's LSMR. Log: `q5.log`.

| cell | no windows | τ 3e-3 | **τ 1e-2** | τ 3e-2 | τ 0.1 |
|---|---|---|---|---|---|
| m05 ns 1M: its / values per obs | 1506 / 0.285 | 89 / 0.291 | **65 / 0.296** | 48 / 0.306 | 36 / 0.425 |
| m05 ns 4M | 2809 / 0.266 | 191 / 0.284 | **168 / 0.305** | 134 / 0.486 | 98 / 2.657 |
| m05 et 1M | 157 / 0.180 | 91 / 0.181 | **57 / 0.185** | 49 / 0.192 | 32 / 0.247 |
| m05 et 4M | 401 / 0.157 | 105 / 0.160 | **81 / 0.169** | 61 / 0.195 | 49 / 0.844 |
| m001 ns, m001 et, sorted ns, sorted et, 1M and 4M | identical at every τ: no window passes the test (3 columns on sorted ns 4M at τ 0.1) | | | | |

Total time at 4M on m05 ns: 102 / 10.2 / **9.4** / 8.7 / 9.0 s. On m05 et: 16.4 / 6.1 / **5.5** /
4.9 / 4.9 s.

- **Windows act only on mobility 0.05, and there they are essential.** Without them m05 ns needs
  17–23× the iterations, and m05 et 3–5×.
- **τ is monotone:** a higher τ always gives fewer iterations and more fill.
- **The safe range of τ shrinks with n.** At 1M, fill stays within 4% up to 3e-2. At 4M, 3e-2 adds
  15–60% and 0.1 multiplies the fill by 5–9. The τ that keeps fill flat at one size breaks it at
  another, so a user cannot set τ without knowing the fill curve. That is the case against a
  public τ.
- **Little is left to gain above the default:** at most 10% of total time at 4M (τ 3e-2 or 0.1
  against 1e-2), paid in growing fill.

## Learned on the way

- On these panels the windows family is mobility 0.05's alone. The landing order follows: islands
  and hubs first (they carry mobility 0.001 and sorted ns), windows second (mobility 0.05), rigid
  last or never (it contributed nothing up to 16M in the ablation).
