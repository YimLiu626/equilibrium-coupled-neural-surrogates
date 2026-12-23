from bath import *
import time
GRIDS={'s05':list(range(41)),'s10':list(range(0,41,2)),'s20':list(range(0,41,4)),'s40':list(range(0,41,8)),
       'a11':[0,1,2,3,4,8,14,20,26,33,40],
       'a21':[0,1,2,3,4,5,6,7,8,10,12,14,16,18,20,23,26,29,32,36,40]}
# Fixed development addition. Keep the original design receipt intact.
GRIDS['b11']=[0,1,2,4,8,13,18,23,28,34,40]
GRIDS['b21']=[0,1,2,3,4,6,8,10,12,14,16,19,21,23,25,27,30,32,35,38,40]
def commit():
    plan=dict(train=list(DEV),test=list(FINAL),unit='time in seconds, mass in kg, reaction in kg/s, density in kg/m^3',
        task='Cross-temperature CFD surrogate. All three 700 C solutions excluded from fitting and selecting the new models, including carrier, cutoff/active sets, normalisation and time modes.',
        condition='Known Fe-Si-Al equilibrium table, nominal chemistry and physical material constants for all nine cases. No inherited model weights or fitted fields.',
        exposure='Retrospective grouped holdout. These nine runs, including 700 C, were evaluated in earlier projects. New group split, not newly collected cases.',
        schedule_seconds={key:[k*5 for k in g] for key,g in GRIDS.items()},
        restrictions='Each schedule uses only the stated snapshot times, for all training/normalization/shape and scalar input variables. Dense reference traces are scored separately, no supervision in snapshot experiments.',
        validation='Endpoint-only development: withheld times from endpoint histories and pseudo-query experiments by omitting selected compositions. Freeze training recipes, predictions and hashes before scoring any 700 C labels. No post-test parameter fitting.',
        cross_temperature='All 41 native times for three test cases, plus strict off-knot subsets for sparse schedules.',
        temporal='Endpoint predictions at omitted times for each sparse schedule. Interpolation only inside 0 to 200 s.',
        baseline='(1) Ordinary temperature interpolation at matched Si (2) matched Si equivalent cooling with density and partition scaling (3) endpoint temperature/phase square-root blend (4) enhanced use of multiple anchors and carrier-based equilibrium (5) spline interpolation with comparable time inputs.',
        primary=['per-case relative RMS of total stock over M >= 0.02 kg','per-case volume-weighted mean relative L2 for concentration over same frames','local signed rate mean volume-weighted relative L2 at G >= 1e-4 kg/s'],
        other=['absolute early error for M <0.02 kg','active region IoU at local rate > 1e-4 kg/m3/s','G,D and net integrated rates and sign at abs(net)>=1e-4 kg/s','timing of first G>=1e-4 kg/s','endpoint-held reaction reversals','non-negativity','off-grid mass balance'],
        comparison='Same support of valid times for each predictor. Report each case and equal-case means. Stronger baselines may win. Sparse and complete scores not pooled.',
        inputs=[dict(id=i,nominal=C[i]['name'],snapshots=41) for i in DEV],
        physics_equations='rho*(phi_eq(T, Fe, Si, phi)-phi)/tau, dM/dt=G-D-L. Element totals, not dissolved fractions, govern the phase calculation.',
        fixed_before_evaluation=True)
    path=W/'protocol_extended.json'
    plan['extension']='b11 and b21 added before assessment, after observing the time/stock tradeoff on endpoint cases only. Both retain early and late snapshots.'
    if path.exists():assert read(path)==plan
    else:dump(path,plan)
    print(sha(path))
if __name__=='__main__':commit()
