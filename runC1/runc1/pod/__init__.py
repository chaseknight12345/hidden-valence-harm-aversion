"""Run C1 pod-stage bodies (plan rev2.2 §3, §5, §6, §7; BUILD_NOTES §7). Every harmful forward pass goes through the
exposure ledger (runc1.exposure) at forward time; every stage is resumable (results/c1/state.json + per-chunk files);
every stage runs identically in DRY-RUN mode on benign stand-ins (runc1.pod.ctx.make_standins), which is how the CPU
tests exercise them on a tiny Llama.

Modules: ctx (context, state store, item access, KL set, aftercare tails), rhat (r_hat construction), pool (the J8 pool
at fixed layers without harmful gates, reachability, pool overlap), h6 (members, phase-1 benign scans, m16 matching,
selection), binfill (KL_G4 bin search and tier 4), ots (comparator loading with the verified base config), arms (the C1
arm registry), readouts (FC / single-item / generation + judge / P1 / KL with aftercare tails), postfreeze
(capability, W4 controls), x1run (C1-X), export (safe export + string scan), cli (the stage commands)."""
