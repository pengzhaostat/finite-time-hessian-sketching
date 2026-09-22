# Spiked-covariance FT mechanism contract

Frozen on 2026-09-14 before any new Gaussian-worker assessment. This is a
one-step mechanism study, not an optimizer or distributed speed benchmark.
No historical experiment output enters this campaign.

## Development and theory provenance

Before this freeze, deterministic quadrature was checked at gamma=9,16,25,
two upper spikes at 1.5 and 3 times the upper-spike threshold, target lambda
equal to one quarter of the fold, and nu/a_minus in {1.25,2,5}. All nine
crossings existed below exposure 6.15. This development search is disclosed,
not treated as independent scientific evidence. The canonical profile is
gamma=16, b=1, spikes=(7.5,15), lambda=.75, nu=18: it is a middle profile,
not chosen using Monte Carlo outcomes. Root-finding determines its time
(about .26538); the limiting exposure is about 2.38844.

The negative physical endpoint branch is attributed to LeJeune et al. (2024).
The new proof target is FT mean-shape matching and a narrow-shell comparison.
All population calculations are diagnostic/oracle calculations. A theorem
about a source-supported mean is not inverse-unbiasedness or an optimizer win.

## Deterministic checks

Save the lifted measure mass/resolvent checks, response curves, crossing,
positive and negative continuum endpoint floors, and shell-width losses for
theta0=10, four equally weighted spikes at theta0*(1+epsilon*u),
u=(-1,-.5,.5,1), epsilon in {.01,.02,.04,.08,.16,.24}.
Check quadrature orders 128,256,512,1024. Use the first bracketed crossing;
failure at the declared exposure cap is an outcome, not permission to
change the model. The shell time comes from the derivative root, not a
direct optimization of its observed loss.

## Fresh Monte Carlo

- H is the specified diagonal covariance / quadratic Hessian. No sampled-X
  layer. Gaussian S_ij~N(0,1/m); d=16*m; m in {16,64}.
- Four normalized Newton-energy sources on coordinates 0,1,2: head=(.5,.5,0),
  single_spike=(1,0,0), mixed=(.375,.375,.25), background=(0,0,1).
  This includes full-action leakage, not only head-coordinate error.
- Five independent sketch replications. Seed base 2026092401, separate RNG
  namespaces for pilot=101, moments=201, rays=301. No data-seed significance
  claim: the same deterministic model is studied in all five replications.
- Pilot 256 workers, independent moments 2048 workers, ray assessment one
  fresh pool of 4096 workers per replication. Nested q={1,16,64,256,1024,4096};
  independent replications, not prefixes, define uncertainty units.
- Arms: fixed population-theory FT; independently pilot-selected signed FT;
  pilot-selected positive FT; pilot-selected guarded admissible endpoint;
  pilot-selected positive endpoint. Every assessment direction uses the
  identical exact quadratic ray scalar. No L-BFGS/CG/MINRES is appropriate
  to this one-step filter diagnostic.
- Signed FT grid: nu in {11.25,18,45}; 13 times between .5 and 1.5 times
  that nu's two-spike matching time. Positive FT: nu=0, 19 times between
  .01 and 4. Endpoints: kappa from 1.025*kappa_f to kappa_positive (25
  geometric points), then kappa_positive to 10*kappa_positive (25 points),
  mapped to physical alpha by the flat-background formula; also alpha=lambda.
  These population-informed grids are diagnostic, not deployed tuning rules.
- Pilot selection maximizes the bias-corrected estimate of deterministic-
  scaled expected quadratic reduction at q_target=4096. Freeze the physical
  parameter and worker rule for ALL assessment q; never use their minimum
  sketch eigenvalue to rebuild a candidate.
- Negative endpoint safety: denominator margin .05, positive fallback
  alpha=lambda. This guarded extension is not the original ICLR algorithm
  and its finite-dimensional mean need not be a pure resolvent. Log guard
  frequencies. FT uses the PURE finite-time response; a cap above the largest
  nu*t on the fixed grid makes its existing guard provably inactive for any
  PSD B. Report realized exposure, not merely the asymptotic lower edge.
- Save candidate scores and pilot moments, selections, full assessment
  moments, sign-symmetry-projected mean estimates, individual q directions,
  scalar coefficients, ray losses, worker seeds, guard rates, timing and
  Hessian-work counts. Shared workspaces across methods are charged once
  to the diagnostic campaign; no per-method runtime win is inferred.

## Verification and interpretation

Unit tests precede execution. Refuse an existing output folder; save source,
contract snapshots and SHA-256 receipts. Replay selected assessment workers
from seeds and verify directions, moments/aggregates and immutable parameters.
Single-spike and background-only sources have zero limiting endpoint ray
floor; the theorem gives no FT mean advantage there. Mixed sources need not
benefit. Larger m tests proportional approximation quality, not an allowed
competitor under an m=16 execution cap. Finite m, finite q and pilot selection
can change rankings. Report all cases and both population/fresh-sample arms.
Smoke uses m=8, one replication, 16 pilot, 32 moment and 64 ray workers.
