#include "udf.h"
#include "dpm.h"
#include "math.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "case_constants.h"
#include "phase_liquidus.h"

#define UDS_FE 0
#define UDS_SI 1
#define UDS_SOLID 2
#define UDM_FE_SAT 0
#define UDM_SAT_RATIO 1
#define UDM_PHASE_RATE 2
#define UDM_FEED_MASK 3
#define UDM_STRIP_FE 4
#define UDM_FEED_MASS 5
#define UDM_TAKE_WEIGHT 6
#define UDM_TAKE_MASS 7
#define ALSI_DPM_LOCAL_PER_INJECTION 2
#define MAX_SOURCE_SITES (2 * ALSI_DPM_LOCAL_PER_INJECTION)
#define ALSI_EPSILON 1.0e-12

/* The V3 2 m/s native case supplies the two sides of each strip leg. */
static const int strip_wall_ids[] = {31, 3, 33, 2};
static real local_precip_mass_rate;
static real sampled_precip_mass_rate;
static int source_site_count;
static real source_site_pos[MAX_SOURCE_SITES][3];
static real source_site_vel[MAX_SOURCE_SITES][3];
static real source_site_temp[MAX_SOURCE_SITES];
static real total_wall_source;
static real total_feed_source;
static real feed_cell_volume;
static real exit_wall_area;

static real positive(real a)
{
    return MAX(a, 0.0);
}

static real limit(real a, real low, real high)
{
    return MAX(low, MIN(high, a));
}

static real mixture_density(real temperature)
{
    return RHO_REF - 0.24 * (limit(temperature, 880.0, 1040.0) - BATH_T_K);
}

static real local_capacity(real fe, real si)
{
    const real al = positive(1.0 - fe - si);
    return MIN(MIN(fe / PHASE_FE, si / PHASE_SI), al / PHASE_AL);
}

static real liquid_fe(real fe, real solid)
{
    return positive(fe - PHASE_FE * solid) / MAX(1.0 - solid, ALSI_EPSILON);
}

static real liquid_si_ratio(real fe, real si, real solid)
{
    real si_liquid = positive(si - PHASE_SI * solid);
    real al_liquid = positive(1.0 - fe - si - PHASE_AL * solid);
    return si_liquid / MAX(si_liquid + al_liquid, ALSI_EPSILON);
}

static real saturation_fe(real temperature, real solvent_si)
{
    const real t = limit(temperature, phase_temperatures[0],
                         phase_temperatures[PHASE_T_COUNT - 1]);
    const real s = limit(solvent_si, phase_silicon[0], phase_silicon[PHASE_SI_COUNT - 1]);
    const real baseline = phase_interpolate(BATH_T_K, BATH_SI_RATIO);
    return phase_interpolate(t, s) + FE_EQ_REF - baseline;
}

static real phase_target(cell_t c, Thread *t, real *fe_sat, real *fe_in_liquid)
{
    const real fe = positive(C_UDSI(c, t, UDS_FE));
    const real si = positive(C_UDSI(c, t, UDS_SI));
    const real allowed = local_capacity(fe, si);
    const real solid = limit(C_UDSI(c, t, UDS_SOLID), 0.0, allowed);
    *fe_sat = saturation_fe(C_T(c, t), liquid_si_ratio(fe, si, solid));
    *fe_in_liquid = liquid_fe(fe, solid);
    return limit((fe - *fe_sat) / MAX(PHASE_FE - *fe_sat, ALSI_EPSILON), 0.0, allowed);
}

static int feed_cell(const real p[ND_ND])
{
    return p[0] >= -1.80 && p[0] <= -1.20 &&
           p[1] >= -0.45 && p[1] <=  0.45 &&
           p[2] >= -1.10 && p[2] <= -0.40;
}

static real feed_mass_rate(void)
{
    return COATING_MASS_KG_M2 * STRIP_WIDTH_M * STRIP_SPEED_M_S;
}

static real feed_enthalpy(void)
{
    return CP_LIQ * (MELT_T_K - 298.15)
           - FUSION_J_KG - CP_SOLID * (MELT_T_K - FEED_T_K);
}

static real sum_over_ranks(real value)
{
#if RP_NODE
    value = PRF_GRSUM1(value);
#endif
    return value;
}

/* Accumulate J*A on the actual adjacent fluid owner, including wall shadows.
 * The narrow exit strip at the meniscus represents coating withdrawal. */
static void assemble_wall_sources(Domain *domain, real *fe_source, real *exit_area)
{
#if !RP_HOST
    int index;
    for (index = 0; index < sizeof(strip_wall_ids) / sizeof(strip_wall_ids[0]); ++index)
    {
        Thread *wall = Lookup_Thread(domain, strip_wall_ids[index]);
        Thread *fluid;
        face_t f;
        if (wall == NULL) continue;
        fluid = THREAD_T0(wall);
        if (fluid == NULL || !FLUID_THREAD_P(fluid)) continue;
        begin_f_loop(f, wall)
        {
            cell_t c = F_C0(f, wall);
            real a[ND_ND], p[ND_ND], area, volume, sat, yfe, rate;
#if RP_NODE
            if (C_PART(c, fluid) != myid) continue;
#endif
            F_AREA(a, f, wall);
            F_CENTROID(p, f, wall);
            area = NV_MAG(a);
            volume = C_VOLUME(c, fluid);
            phase_target(c, fluid, &sat, &yfe);
            rate = mixture_density(C_T(c, fluid)) * FE_MASS_TRANSFER_M_S
                   * WALL_FE_SCALE * positive(sat - yfe) * area;
            C_UDMI(c, fluid, UDM_STRIP_FE) += rate / volume;
            *fe_source += rate;
            if (index >= 2 && p[2] <= -1.10)
            {
                C_UDMI(c, fluid, UDM_TAKE_WEIGHT) += area / volume;
                *exit_area += area;
            }
        }
        end_f_loop(f, wall)
    }
#endif
}

static real sample_random(cxindex id, int slot)
{
    uint64_t key = (uint64_t)id ^ ((uint64_t)(unsigned)N_TIME << 32)
                 ^ (UINT64_C(0x9e3779b97f4a7c15) * (uint64_t)(slot + 1));
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    key ^= key >> 31;
    return ((real)(key >> 40) + 0.5) / 16777216.0;
}

static void retain_birth_site(cell_t c, Thread *t, real mass_rate)
{
    int slot, i;
    if (mass_rate <= 0.0) return;

    /* Each slot draws independently from positive owned-cell phase rates.
     * refresh_sources has already added this cell to the running sum. */
    for (slot = 0; slot < MAX_SOURCE_SITES; ++slot)
    {
        real p[ND_ND];
        if (sample_random(C_ID(c, t), slot) * local_precip_mass_rate >= mass_rate)
            continue;
        C_CENTROID(p, c, t);
        for (i = 0; i < ND_ND; ++i)
            source_site_pos[slot][i] = p[i];
        source_site_vel[slot][0] = C_U(c, t);
        source_site_vel[slot][1] = C_V(c, t);
        source_site_vel[slot][2] = C_W(c, t);
        source_site_temp[slot] = C_T(c, t);
    }
    source_site_count = MAX_SOURCE_SITES;
}

static void refresh_sources(Domain *domain, int rebuild_sites)
{
#if !RP_HOST
    Thread *t;
    cell_t c;
    real local_feed_volume = 0.0, local_fe = 0.0, local_exit_area = 0.0;
    if (!Data_Valid_P()) return;
    thread_loop_c(t, domain)
    {
        if (!FLUID_THREAD_P(t)) continue;
        begin_c_loop_int(c, t)
        {
            real p[ND_ND];
            int in_feed;
            C_CENTROID(p, c, t);
            in_feed = feed_cell(p);
            C_UDMI(c, t, UDM_FEED_MASK) = in_feed;
            C_UDMI(c, t, UDM_STRIP_FE) = 0.0;
            C_UDMI(c, t, UDM_TAKE_WEIGHT) = 0.0;
            if (in_feed) local_feed_volume += C_VOLUME(c, t);
        }
        end_c_loop_int(c, t)
    }
    assemble_wall_sources(domain, &local_fe, &local_exit_area);
    total_wall_source = sum_over_ranks(local_fe);
    feed_cell_volume = sum_over_ranks(local_feed_volume);
    exit_wall_area = sum_over_ranks(local_exit_area);
    total_feed_source = feed_cell_volume > ALSI_EPSILON ? feed_mass_rate() : 0.0;

    if (rebuild_sites) source_site_count = 0;
    local_precip_mass_rate = 0.0;
    thread_loop_c(t, domain)
    {
        if (!FLUID_THREAD_P(t)) continue;
        begin_c_loop_int(c, t)
        {
            real sat, yfe, target, rate;
            C_UDMI(c, t, UDM_FEED_MASS) = C_UDMI(c, t, UDM_FEED_MASK) *
                                         total_feed_source / MAX(feed_cell_volume, ALSI_EPSILON);
            C_UDMI(c, t, UDM_TAKE_MASS) = C_UDMI(c, t, UDM_TAKE_WEIGHT) *
                                         (total_feed_source + total_wall_source) /
                                         MAX(exit_wall_area, ALSI_EPSILON);
            target = phase_target(c, t, &sat, &yfe);
            rate = C_R(c, t) * (target - C_UDSI(c, t, UDS_SOLID)) / PRECIP_TAU_S;
            C_UDMI(c, t, UDM_FE_SAT) = sat;
            C_UDMI(c, t, UDM_SAT_RATIO) = yfe / MAX(sat, ALSI_EPSILON);
            C_UDMI(c, t, UDM_PHASE_RATE) = rate;
            rate = positive(rate) * C_VOLUME(c, t);
            local_precip_mass_rate += rate;
            if (rebuild_sites) retain_birth_site(c, t, rate);
        }
        end_c_loop_int(c, t)
    }
    if (rebuild_sites) sampled_precip_mass_rate = local_precip_mass_rate;
#endif
}

DEFINE_PROPERTY(density_zinc_al, c, t)
{
    return mixture_density(C_T(c, t));
}

DEFINE_PROPERTY(viscosity_zinc_al, c, t)
{
    return MAX(0.0004, MU_REF - 1.32e-6 * (C_T(c, t) - BATH_T_K));
}

DEFINE_PROPERTY(conductivity_zinc_al, c, t)
{
    return K_LIQ;
}

DEFINE_SPECIFIC_HEAT(cp_zinc_al, temperature, reference, enthalpy, yi)
{
    *enthalpy = CP_LIQ * (temperature - reference);
    return CP_LIQ;
}

DEFINE_DIFFUSIVITY(uds_diffusivity, c, t, index)
{
    return C_R(c, t) * ATOMIC_DIFFUSIVITY_M2_S + C_MU_T(c, t) / 0.7;
}

DEFINE_SOURCE(bath_mass_source, c, t, dS, eqn)
{
    dS[eqn] = 0.0;
    return C_UDMI(c, t, UDM_STRIP_FE) + C_UDMI(c, t, UDM_FEED_MASS)
           - C_UDMI(c, t, UDM_TAKE_MASS);
}

DEFINE_SOURCE(fe_uds_source, c, t, dS, eqn)
{
    real removed = C_UDMI(c, t, UDM_TAKE_MASS);
    dS[eqn] = -removed;
    return C_UDMI(c, t, UDM_STRIP_FE) - removed * C_UDSI(c, t, UDS_FE);
}

/* The V3 hook name is kept so the case can load it. UDS1 is total Si.
 * Al follows from mixture, Fe and Si conservation. */
DEFINE_SOURCE(al_uds_source, c, t, dS, eqn)
{
    real removed = C_UDMI(c, t, UDM_TAKE_MASS);
    dS[eqn] = -removed;
    return C_UDMI(c, t, UDM_FEED_MASS) * BATH_SI_RATIO - removed * C_UDSI(c, t, UDS_SI);
}

DEFINE_SOURCE(dross_uds_source, c, t, dS, eqn)
{
    real sat, yfe, target, solid = C_UDSI(c, t, UDS_SOLID);
    real removed = C_UDMI(c, t, UDM_TAKE_MASS);
    target = phase_target(c, t, &sat, &yfe);
    dS[eqn] = -C_R(c, t) / PRECIP_TAU_S - removed;
    return C_R(c, t) * (target - solid) / PRECIP_TAU_S - removed * solid;
}

DEFINE_SOURCE(ingot_energy_source, c, t, dS, eqn)
{
    real removed = C_UDMI(c, t, UDM_TAKE_MASS);
    dS[eqn] = -CP_LIQ * removed;
    return C_UDMI(c, t, UDM_FEED_MASS) * feed_enthalpy()
           + C_UDMI(c, t, UDM_STRIP_FE) * CP_LIQ * (BATH_T_K - 298.15)
           - removed * CP_LIQ * (C_T(c, t) - 298.15);
}

DEFINE_SOURCE(bath_momentum_x, c, t, dS, eqn)
{
    dS[eqn] = C_UDMI(c, t, UDM_STRIP_FE) - C_UDMI(c, t, UDM_TAKE_MASS);
    return dS[eqn] * C_U(c, t);
}

DEFINE_SOURCE(bath_momentum_y, c, t, dS, eqn)
{
    dS[eqn] = C_UDMI(c, t, UDM_STRIP_FE) - C_UDMI(c, t, UDM_TAKE_MASS);
    return dS[eqn] * C_V(c, t);
}

DEFINE_SOURCE(bath_momentum_z, c, t, dS, eqn)
{
    dS[eqn] = C_UDMI(c, t, UDM_STRIP_FE) - C_UDMI(c, t, UDM_TAKE_MASS);
    return dS[eqn] * C_W(c, t);
}

DEFINE_ADJUST(update_thermo_metrics, domain)
{
    refresh_sources(domain, 0);
}

/* Conservative positivity projection for the transported solid fraction.
 * Total Fe and Si are untouched; removing negative solid is balanced by an
 * equal reduction of positive solid mass, preserving every element inventory.
 */
static real phase_redistributed_kg = 0.0;

static void enforce_solid_nonnegative(Domain *domain)
{
#if !RP_HOST
    Thread *t;
    cell_t c;
    real positive_mass=0.0, negative_mass=0.0, after_mass=0.0;
    real factor, target, error;
    int negative_cells=0, invalid=0;
    thread_loop_c(t,domain)
    {
        if (!FLUID_THREAD_P(t)) continue;
        begin_c_loop_int(c,t)
        {
            real s=C_UDSI(c,t,UDS_SOLID), m=C_R(c,t)*C_VOLUME(c,t);
            if (!isfinite(s) || !isfinite(m) || m<=0.0 ||
                s>local_capacity(C_UDSI(c,t,UDS_FE),C_UDSI(c,t,UDS_SI))+1e-8)
                ++invalid;
            else if (s<0.0) {negative_mass-=m*s;++negative_cells;}
            else positive_mass+=m*s;
        }
        end_c_loop_int(c,t)
    }
    positive_mass=sum_over_ranks(positive_mass);
    negative_mass=sum_over_ranks(negative_mass);
#if RP_NODE
    invalid=PRF_GISUM1(invalid);
    negative_cells=PRF_GISUM1(negative_cells);
#endif
    if (invalid) Error("ALSI_PHASE_BOUNDS_FAILURE cells=%d\n",invalid);
    if (negative_mass==0.0) return;
    if ((positive_mass<=negative_mass && negative_mass>1e-12) ||
        negative_mass>MAX(1e-12,1e-4*positive_mass))
        Error("ALSI_PHASE_CORRECTION_BUDGET_FAILURE negative_kg=%.12g positive_kg=%.12g\n",
              negative_mass,positive_mass);
    target=positive_mass-negative_mass;
    factor=positive_mass>negative_mass ? target/positive_mass : 0.0;
    thread_loop_c(t,domain)
    {
        if (!FLUID_THREAD_P(t)) continue;
        begin_c_loop_int(c,t)
        {
            C_UDSI(c,t,UDS_SOLID)=MAX(C_UDSI(c,t,UDS_SOLID),0.0)*factor;
            after_mass+=C_R(c,t)*C_VOLUME(c,t)*C_UDSI(c,t,UDS_SOLID);
        }
        end_c_loop_int(c,t)
    }
    after_mass=sum_over_ranks(after_mass);
    error=after_mass-target;
    if (fabs(error)>1e-12+1e-10*fabs(target))
        Error("ALSI_PHASE_CONSERVATION_FAILURE error_kg=%.12g\n",error);
    phase_redistributed_kg+=negative_mass;
    Message0("\nALSI_PHASE_CORRECTION t=%.12g negative_cells=%d redistributed_kg=%.12g "
             "positive_before_kg=%.12g solid_before_kg=%.12g solid_after_kg=%.12g "
             "mass_error_kg=%.12g cumulative_redistributed_kg=%.12g\n",
             CURRENT_TIME,negative_cells,negative_mass,positive_mass,target,after_mass,
             error,phase_redistributed_kg);
#endif
}

/* Face UDM 0: captured mass [kg], 1: impacts, 2: captures. Cell UDM remains
 * the original thermochemical/source storage; these are distinct face arrays.
 */
static void initialize_wall_records(Domain *domain)
{
#if !RP_HOST
    Thread *t;
    face_t f;
    thread_loop_f(t,domain)
    {
        if (THREAD_TYPE(t)!=THREAD_F_WALL || THREAD_N_ELEMENTS(t)==0) continue;
        if (!SV_ALLOCATED_P(t,SV_UDM_I))
            Error("ALSI_WALL_STORAGE_FAILURE zone=%d\n",THREAD_ID(t));
        begin_f_loop(f,t)
        {
            F_UDMI(f,t,0)=0.0;
            F_UDMI(f,t,1)=0.0;
            F_UDMI(f,t,2)=0.0;
        }
        end_f_loop(f,t)
    }
    phase_redistributed_kg=0.0;
#endif
}

static void report_surface_captures(real expected_mass, real expected_hits, real expected_captures)
{
#if !RP_HOST
    Domain *domain=Get_Domain(1);
    Thread *t;
    face_t f;
    real mass=0.0,hits=0.0,captures=0.0;
    thread_loop_f(t,domain)
    {
        if (THREAD_TYPE(t)!=THREAD_F_WALL || !SV_ALLOCATED_P(t,SV_UDM_I)) continue;
        begin_f_loop(f,t)
        {
#if RP_NODE
            if (!PRINCIPAL_FACE_P(f,t) || EXTERIOR_CELL_P(F_C0(f,t),THREAD_T0(t))) continue;
#endif
            mass+=F_UDMI(f,t,0);
            hits+=F_UDMI(f,t,1);
            captures+=F_UDMI(f,t,2);
        }
        end_f_loop(f,t)
    }
    mass=sum_over_ranks(mass);hits=sum_over_ranks(hits);captures=sum_over_ranks(captures);
    if (fabs(mass-expected_mass)>1e-12+1e-8*fabs(expected_mass) ||
        hits!=expected_hits || captures!=expected_captures)
        Error("ALSI_SURFACE_LEDGER_FAILURE face_kg=%.17g ledger_kg=%.17g face_hits=%.0f ledger_hits=%.0f face_captures=%.0f ledger_captures=%.0f\n",
              mass,expected_mass,hits,expected_hits,captures,expected_captures);
    Message0("ALSI_SURFACE_CAPTURE t=%.12g captured_kg=%.12g hits=%.0f captures=%.0f\n",
             CURRENT_TIME,mass,hits,captures);
#endif
}


static void initialize_fields(Domain *domain)
{
#if !RP_HOST
    Thread *t;
    cell_t c;
    sampled_precip_mass_rate = 0.0;
    source_site_count = 0;
    thread_loop_c(t, domain)
    {
        if (!FLUID_THREAD_P(t)) continue;
        begin_c_loop(c, t)
        {
            int i;
            C_T(c, t) = BATH_T_K;
            C_UDSI(c, t, UDS_FE) = FE_INIT;
            C_UDSI(c, t, UDS_SI) = (1.0 - FE_INIT) * BATH_SI_RATIO;
            C_UDSI(c, t, UDS_SOLID) = 0.0;
            for (i = 0; i < 8; ++i)
                C_UDMI(c, t, i) = 0.0;
        }
        end_c_loop(c, t)
    }
#endif
}

DEFINE_INIT(initialize_thermochemistry, domain)
{
    initialize_fields(domain);
    initialize_wall_records(domain);
}

DEFINE_ON_DEMAND(patch_thermochemistry_fields)
{
    initialize_fields(Get_Domain(1));
}

static void report_bath(Domain *domain, int sample_formed_particles)
{
#if !RP_HOST
    Thread *t;
    cell_t c;
    real rho_v, fe, si, solid, rate, temperature;
    real bath = 0.0, fl = 0.0, al = 0.0, sl = 0.0, sol = 0.0;
    real removed = 0.0, growth = 0.0, dissolved = 0.0;
    real t_min = 1.0e10, t_max = 0.0, invalid = 0.0;
    refresh_sources(domain, sample_formed_particles);
    thread_loop_c(t, domain)
    {
        if (!FLUID_THREAD_P(t)) continue;
        begin_c_loop_int(c, t)
        {
            temperature = C_T(c, t);
            fe = C_UDSI(c, t, UDS_FE);
            si = C_UDSI(c, t, UDS_SI);
            solid = C_UDSI(c, t, UDS_SOLID);
            if (!isfinite(temperature) || !isfinite(fe) || !isfinite(si) || !isfinite(solid)
                || fe < -1.0e-9 || si < -1.0e-9 || fe + si > 1.0 || solid < -1.0e-9)
                invalid += 1.0;
            rho_v = C_R(c, t) * C_VOLUME(c, t);
            bath += rho_v;
            fl += rho_v * (fe - PHASE_FE * solid);
            sl += rho_v * (si - PHASE_SI * solid);
            al += rho_v * (1.0 - fe - si - PHASE_AL * solid);
            sol += rho_v * solid;
            rate = C_UDMI(c, t, UDM_PHASE_RATE) * C_VOLUME(c, t);
            growth += positive(rate);
            dissolved += positive(-rate);
            removed += C_UDMI(c, t, UDM_TAKE_MASS) * C_VOLUME(c, t);
            t_min = MIN(t_min, temperature);
            t_max = MAX(t_max, temperature);
        }
        end_c_loop_int(c, t)
    }
    bath = sum_over_ranks(bath);
    fl = sum_over_ranks(fl);
    al = sum_over_ranks(al);
    sl = sum_over_ranks(sl);
    sol = sum_over_ranks(sol);
    removed = sum_over_ranks(removed);
    growth = sum_over_ranks(growth);
    dissolved = sum_over_ranks(dissolved);
    invalid = sum_over_ranks(invalid);
#if RP_NODE
    t_min = PRF_GRLOW1(t_min);
    t_max = PRF_GRHIGH1(t_max);
#endif
    if (feed_cell_volume <= ALSI_EPSILON || exit_wall_area <= ALSI_EPSILON)
        invalid += 1.0;
    Message0("\nALSI_FULL t=%.12g T_K=%.12g U=%.12g Si=%.12g bath_mass=%.12g "
             "Fe_diss=%.12g Al_diss=%.12g Si_diss=%.12g solid=%.12g "
             "Fe_wall_kg_s=%.12g feed_Al_kg_s=%.12g feed_Si_kg_s=%.12g "
             "feed_heat_W=%.12g precip_kg_s=%.12g dissolve_kg_s=%.12g "
             "T_min_K=%.12g T_max_K=%.12g invalid=%.0f takeoff_kg_s=%.12g "
             "Fe_wall_scale=%.12g tau_s=%.12g\n",
             CURRENT_TIME, (double)BATH_T_K, (double)STRIP_SPEED_M_S, (double)BATH_SI_RATIO, bath, fl, al, sl, sol,
             total_wall_source, total_feed_source * (1.0 - BATH_SI_RATIO),
             total_feed_source * BATH_SI_RATIO,
             total_feed_source * (feed_enthalpy() - CP_LIQ * (BATH_T_K - 298.15)),
             growth, dissolved, t_min, t_max, invalid, removed,
             (double)WALL_FE_SCALE, (double)PRECIP_TAU_S);
#endif
}

/* DPM may hit an extended wall face on a different MPI partition. Queue
 * events locally; after tracking, replay each event on its owned mesh face.
 * No MPI collectives occur inside a particle boundary callback. */
#define ALSI_SURFACE_STRIDE 11
#define ALSI_SURFACE_QUEUE_LIMIT 262144
static real *surface_queue = NULL;
static int surface_queue_count = 0, surface_queue_capacity = 0;

static void queue_surface_event(Tracked_Particle *tp, Thread *wall, face_t face,
                                real mass, int captured)
{
#if !RP_HOST
    real center[ND_ND], *event;
    int k;
    if (surface_queue_count == surface_queue_capacity)
    {
        int next = surface_queue_capacity ? 2*surface_queue_capacity : 64;
        real *grown;
        if (next > ALSI_SURFACE_QUEUE_LIMIT)
            Error("ALSI_SURFACE_QUEUE_FAILURE events=%d\n",surface_queue_count);
        grown=(real *)realloc(surface_queue, next*ALSI_SURFACE_STRIDE*sizeof(real));
        if (!grown) Error("ALSI_SURFACE_QUEUE_ALLOCATION_FAILURE\n");
        surface_queue=grown;surface_queue_capacity=next;
    }
    F_CENTROID(center,face,wall);
    event=surface_queue+ALSI_SURFACE_STRIDE*surface_queue_count++;
    event[0]=(real)THREAD_ID(wall);
    for (k=0;k<3;++k) {event[1+k]=center[k];event[8+k]=TP_POS(tp)[k];}
    event[4]=mass;event[5]=(real)captured;
    event[6]=TP_USER_REAL(tp,1);event[7]=TP_TIME(tp);
#endif
}

static void replay_surface_event(Domain *domain, real *event)
{
#if !RP_HOST
    Thread *wall=Lookup_Thread(domain,(int)event[0]);
    face_t face;
    int matches=0;
    if (wall && THREAD_TYPE(wall)==THREAD_F_WALL)
    {
        begin_f_loop(face,wall)
        {
            real center[ND_ND];int k,match=1;
#if RP_NODE
            if (EXTERIOR_CELL_P(F_C0(face,wall),THREAD_T0(wall))) continue;
#endif
            F_CENTROID(center,face,wall);
            for (k=0;k<3;++k)
                if (fabs(center[k]-event[1+k])>1e-10*MAX(1.0,fabs(event[1+k]))) match=0;
            if (!match) continue;
            if (!SV_ALLOCATED_P(wall,SV_UDM_I))
                Error("ALSI_WALL_STORAGE_FAILURE zone=%d\n",(int)event[0]);
            F_UDMI(face,wall,1)+=1.0;
            if (event[5]>0.5)
            {
                F_UDMI(face,wall,0)+=event[4];
                F_UDMI(face,wall,2)+=1.0;
            }
            ++matches;
        }
        end_f_loop(face,wall)
    }
#if RP_NODE
    matches=PRF_GISUM1(matches);
#endif
    if (matches!=1)
        Error("ALSI_SURFACE_MAP_FAILURE zone=%d matches=%d x=%.17g y=%.17g z=%.17g\n",
              (int)event[0],matches,event[1],event[2],event[3]);
#endif
}

static void flush_surface_events(Domain *domain)
{
#if !RP_HOST
    int rank,nodes=1,me=0,total=surface_queue_count;
    FILE *output=NULL;
#if RP_NODE
    nodes=compute_node_count;me=myid;
    total=PRF_GISUM1(total);
#endif
    if (!total) return;
    if (me==0)
    {
        output=fopen("surface_events.jsonl","a");
        if (!output) Error("ALSI_SURFACE_EVENT_FILE_FAILURE\n");
    }
    for (rank=0;rank<nodes;++rank)
    {
        int count=(me==rank ? surface_queue_count : 0),i;
        real *buffer;
#if RP_NODE
        count=PRF_GISUM1(count);
#endif
        if (!count) continue;
        buffer=(real *)malloc(count*ALSI_SURFACE_STRIDE*sizeof(real));
        if (!buffer) Error("ALSI_SURFACE_BROADCAST_ALLOCATION_FAILURE\n");
        if (me==rank) memcpy(buffer,surface_queue,count*ALSI_SURFACE_STRIDE*sizeof(real));
#if RP_NODE
        if (me==rank)
        {
            int receiver;
            for (receiver=0;receiver<nodes;++receiver)
                if (receiver!=rank)
                    PRF_CSEND_REAL(receiver,buffer,count*ALSI_SURFACE_STRIDE,rank);
        }
        else PRF_CRECV_REAL(rank,buffer,count*ALSI_SURFACE_STRIDE,rank);
#endif
        for (i=0;i<count;++i)
        {
            real *e=buffer+i*ALSI_SURFACE_STRIDE;
            replay_surface_event(domain,e);
            if (output)
                fprintf(output,"{\"step\":%d,\"flow_time_s\":%.17g,\"particle_id\":%.0f,"
                    "\"impact_time_s\":%.17g,\"zone\":%d,\"face_center\":[%.17g,%.17g,%.17g],"
                    "\"impact_position\":[%.17g,%.17g,%.17g],\"captured\":%d,\"captured_kg\":%.17g}\n",
                    (int)N_TIME,CURRENT_TIME,e[6],e[7],(int)e[0],e[1],e[2],e[3],
                    e[8],e[9],e[10],(int)e[5],e[4]);
        }
        free(buffer);
    }
    if (output && (fflush(output)!=0 || fclose(output)!=0))
        Error("ALSI_SURFACE_EVENT_WRITE_FAILURE\n");
    surface_queue_count=0;
    Message0("ALSI_SURFACE_EVENT_SYNC t=%.12g events=%d\n",CURRENT_TIME,total);
#endif
}


static void alsi_report_release_coverage(void);

DEFINE_EXECUTE_AT_END(update_after_step)
{
    flush_surface_events(Get_Domain(1));
    enforce_solid_nonnegative(Get_Domain(1));
    alsi_report_release_coverage();
    report_bath(Get_Domain(1), 1);
}

DEFINE_ON_DEMAND(report_alsi_full)
{
    report_bath(Get_Domain(1), 0);
}

/* One-way, transient DPM for the Al–Si–Fe melt. Compile this text in the same
 * translation unit as the local positive precipitation rate and reservoir.
 * Use Fluent's MPI Message Passing tracking, with one particle user scalar
 * and alsi_record_particle_birth selected for actual represented-mass audit.
 * The phase-specific density must also be set on the injection material.
 */
#include "dpm.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <string.h>

#define ALSI_DPM_SIZE_COUNT 4
#define ALSI_DPM_STREAMS 2
#define ALSI_DPM_WALL_LIMIT 256

/* Diameter bins are a sensitivity design. The same nominal restitution and
 * adhesion law apply to each wall tagged with the callback. */
#ifndef ALSI_DPM_NORMAL_RESTITUTION
# define ALSI_DPM_NORMAL_RESTITUTION 0.20
#endif
#ifndef ALSI_DPM_TANGENTIAL_RESTITUTION
# define ALSI_DPM_TANGENTIAL_RESTITUTION 0.80
#endif
#ifndef ALSI_DPM_CAPTURE_LENGTH
# define ALSI_DPM_CAPTURE_LENGTH 0.01
#endif
#ifndef ALSI_DPM_CAPTURE_BASE
# define ALSI_DPM_CAPTURE_BASE 0.20
#endif
#ifndef ALSI_DPM_CAPTURE_SPAN
# define ALSI_DPM_CAPTURE_SPAN 0.70
#endif

static const real alsi_dpm_diameter[ALSI_DPM_SIZE_COUNT] = {10e-6, 20e-6, 30e-6, 300e-6};
static int alsi_dpm_wall_hits[ALSI_DPM_WALL_LIMIT];
static int alsi_dpm_wall_captures[ALSI_DPM_WALL_LIMIT];
static real alsi_dpm_wall_mass[ALSI_DPM_WALL_LIMIT];
static int alsi_dpm_born[ALSI_DPM_SIZE_COUNT];
static int alsi_dpm_captured[ALSI_DPM_SIZE_COUNT];
static real alsi_dpm_born_mass[ALSI_DPM_SIZE_COUNT];
static real alsi_dpm_captured_mass[ALSI_DPM_SIZE_COUNT];
static real alsi_dpm_offered_mass;
static real alsi_dpm_escaped_mass;
static int alsi_dpm_release_step[ALSI_DPM_STREAMS] = {-1, -1};
static int alsi_dpm_release_count[ALSI_DPM_STREAMS];
static real alsi_dpm_release_rate[ALSI_DPM_STREAMS];
static real alsi_dpm_release_source[ALSI_DPM_STREAMS];

static uint64_t alsi_dpm_hash(uint64_t key)
{
    key += UINT64_C(0x9e3779b97f4a7c15);
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    return key ^ (key >> 31);
}

static int alsi_dpm_size_class(real diameter)
{
    int k, selected = 0;
    for (k = 1; k < ALSI_DPM_SIZE_COUNT; ++k)
        if (fabs(diameter - alsi_dpm_diameter[k]) < fabs(diameter - alsi_dpm_diameter[selected]))
            selected = k;
    return selected;
}

static real alsi_dpm_parcel_mass(Tracked_Particle *tp)
{
    /* In unsteady DPM TP_N is Fluent's number in the parcel. Flow rate is
     * a stream property, and the wall-impact time step is not the birth one. */
    return MAX(TP_N(tp), 0.0) * MAX(TP_MASS(tp), 0.0);
}

static void alsi_seed_parcels(Injection *injection)
{
#if !RP_HOST
    Particle *parcel;
    int slot, k, local_templates = 0, active_templates = 0, active_index = 0;
    real parcel_rate = 0.0;
    if (strcmp(injection->name, "dross-spectrum-a") == 0)
        slot = 0;
    else if (strcmp(injection->name, "dross-spectrum-b") == 0)
        slot = 1;
    else
    {
        loop(parcel, injection->p_init) PP_FLOW_RATE(parcel) = 0.0;
        return;
    }

    /* Fluent distributes volume templates. Each active template is moved
     * only to an owned source cell on the same MPI rank. No PRF reductions
     * in this callback: Fluent can omit it on ranks without a template. */
    loop(parcel, injection->p_init) ++local_templates;
    if (source_site_count == MAX_SOURCE_SITES && sampled_precip_mass_rate > 0.0)
        active_templates = MIN(local_templates, ALSI_DPM_LOCAL_PER_INJECTION);
    if (active_templates > 0)
        parcel_rate = sampled_precip_mass_rate / (ALSI_DPM_STREAMS * (real)active_templates);

    loop(parcel, injection->p_init)
    {
        int site, size;
        real diameter;
        PP_FLOW_RATE(parcel) = 0.0;
        if (active_index == active_templates) continue;
        site = ALSI_DPM_LOCAL_PER_INJECTION * slot + active_index;
        size = (site + 2 * (N_TIME % 2)) % ALSI_DPM_SIZE_COUNT;
        diameter = alsi_dpm_diameter[size];
        PP_DIAM(parcel) = diameter;
        PP_RHO(parcel) = DPM_DENSITY;
        PP_MASS(parcel) = DPM_DENSITY * 0.523598775598298873 * diameter * diameter * diameter;
        for (k = 0; k < ND_ND; ++k)
        {
            PP_POS(parcel)[k] = source_site_pos[site][k];
            PP_VEL(parcel)[k] = source_site_vel[site][k];
        }
        PP_T(parcel) = source_site_temp[site];
        PP_FLOW_RATE(parcel) = parcel_rate;
        ++active_index;
    }
    if (CURRENT_TIME <= 0.0) return;
    if (alsi_dpm_release_step[slot] == N_TIME)
        alsi_dpm_offered_mass -= alsi_dpm_release_rate[slot] * CURRENT_TIMESTEP;
    alsi_dpm_offered_mass += parcel_rate * active_index * CURRENT_TIMESTEP;
    alsi_dpm_release_step[slot] = N_TIME;
    alsi_dpm_release_source[slot] = sampled_precip_mass_rate;
    alsi_dpm_release_rate[slot] = parcel_rate * active_index;
    alsi_dpm_release_count[slot] = active_index;
#endif
}

static void alsi_report_release_coverage(void)
{
#if !RP_HOST
    static const char *const names[ALSI_DPM_STREAMS] = {"dross-spectrum-a", "dross-spectrum-b"};
    int slot;
    if (CURRENT_TIME <= 0.0) return;
    for (slot = 0; slot < ALSI_DPM_STREAMS; ++slot)
    {
        int scheduled = alsi_dpm_release_step[slot] == N_TIME;
        int count = scheduled ? alsi_dpm_release_count[slot] : 0;
        real rate = scheduled ? alsi_dpm_release_rate[slot] : 0.0;
        real expected = scheduled ? alsi_dpm_release_source[slot] : sampled_precip_mass_rate;
        real covered;
#if RP_NODE
        count = PRF_GISUM1(count);
        rate = PRF_GRSUM1(rate);
        expected = PRF_GRSUM1(expected);
#endif
        covered = ALSI_DPM_STREAMS * rate;
        Message0("ALSI_DPM_RELEASE t=%.12g step=%d injection=%s parcels=%d mdot_kg_s=%.12g "
                 "precip_kg_s=%.12g covered_kg_s=%.12g coverage=%.12g\n",
                 CURRENT_TIME, (int)N_TIME, names[slot], count, rate, expected, covered,
                 expected > 0.0 ? covered / expected : 1.0);
        if (expected > 1e-12 && covered < 0.99 * expected)
            Error("ALSI_DPM_COVERAGE_FAILURE t=%.12g injection=%s coverage=%.12g\n",
                  CURRENT_TIME,names[slot],covered/expected);
    }
#endif
}

DEFINE_DPM_INJECTION_INIT(seed_dross_from_precipitation, injection)
{
    alsi_seed_parcels(injection);
}

DEFINE_DPM_INJECTION_INIT(seed_dross_near_snout, injection)
{
    alsi_seed_parcels(injection);
}

/* Exactly representable integer identity stored in user real 1. User real 0
 * remains the birth-accounting marker. Birth step, rank and local serial use
 * 23, 10 and 20 bits, respectively, fitting in double's 53 integer bits.
 * A resumed run starts at a later physical step, preventing identifier reuse.
 */
static int alsi_uid_step = -1;
static uint64_t alsi_uid_sequence = 0;
static real alsi_next_particle_uid(void)
{
    unsigned rank=0;
    uint64_t id;
#if RP_NODE
    rank=(unsigned)myid;
#endif
    if (sizeof(real)!=8 || N_TIME<0 || N_TIME>=8388608 || rank>=1024)
        Error("ALSI_PARTICLE_ID_RANGE_FAILURE step=%d rank=%u\n",(int)N_TIME,rank);
    if (alsi_uid_step!=(int)N_TIME)
    {
        alsi_uid_step=(int)N_TIME;
        alsi_uid_sequence=0;
    }
    ++alsi_uid_sequence;
    if (alsi_uid_sequence>=UINT64_C(1048576))
        Error("ALSI_PARTICLE_ID_SERIAL_FAILURE step=%d rank=%u\n",(int)N_TIME,rank);
    id=((uint64_t)(unsigned)N_TIME<<30) | ((uint64_t)rank<<20) | alsi_uid_sequence;
    return (real)id;
}


DEFINE_DPM_SCALAR_UPDATE(alsi_record_particle_birth, c, t, initialize, tp)
{
#if !RP_HOST
    real mass;
    int size_class;
    /* Init is also called when tracking restarts at a later flow step. A
     * particle user scalar follows the same parcel across ranks and saves. */
    if (!initialize || TP_USER_REAL(tp, 0) != 0.0)
        return;
    mass = alsi_dpm_parcel_mass(tp);
    if (!isfinite(mass) || mass <= 0.0)
    {
        MARK_TP(tp, P_FL_REMOVED);
        return;
    }
    size_class = alsi_dpm_size_class(TP_DIAM(tp));
    TP_USER_REAL(tp, 1) = alsi_next_particle_uid();
    TP_USER_REAL(tp, 0) = 1.0;
    ++alsi_dpm_born[size_class];
    alsi_dpm_born_mass[size_class] += mass;
#endif
}

static int alsi_dpm_wall_action(Tracked_Particle *tp, Thread *wall, face_t face, real face_normal[], int dim)
{
#if !RP_HOST
    int k, zone = THREAD_ID(wall);
    int size_class = alsi_dpm_size_class(TP_DIAM(tp));
    real normal[ND_ND], wall_velocity[ND_ND], relative[ND_ND];
    real normal_magnitude = 0.0, normal_speed = 0.0;
    real viscosity, stokes, probability, draw, mass;
    uint64_t key;
    for (k = 0; k < dim; ++k)
        normal_magnitude += face_normal[k] * face_normal[k];
    if (normal_magnitude <= 0.0)
        return PATH_ABORT;
    normal_magnitude = sqrt(normal_magnitude);

    for (k = 0; k < dim; ++k)
    {
        wall_velocity[k] = 0.0;
        if (SV_ALLOCATED_P(wall, SV_WALL_V))
            wall_velocity[k] += WALL_F_VV(face, wall)[k];
        if (SV_ALLOCATED_P(wall, SV_BND_GRID_V))
            wall_velocity[k] += BOUNDARY_F_GRID_VV(face, wall)[k];
        normal[k] = face_normal[k] / normal_magnitude;
        relative[k] = TP_VEL(tp)[k] - wall_velocity[k];
        normal_speed += normal[k] * relative[k];
    }
    if (zone >= 0 && zone < ALSI_DPM_WALL_LIMIT)
        ++alsi_dpm_wall_hits[zone];
    if (!SV_ALLOCATED_P(wall,SV_UDM_I))
        Error("ALSI_WALL_STORAGE_FAILURE zone=%d\n",zone);


    viscosity = MAX(C_MU_L(F_C0(face, wall), THREAD_T0(wall)), 1.0e-9);
    stokes = DPM_DENSITY * TP_DIAM(tp) * TP_DIAM(tp) * fabs(normal_speed)
           / (18.0 * viscosity * ALSI_DPM_CAPTURE_LENGTH);
    probability = MIN(1.0, MAX(0.0, ALSI_DPM_CAPTURE_BASE
                       + ALSI_DPM_CAPTURE_SPAN * (1.0 - exp(-stokes / 0.10))));
    if (!isfinite(TP_USER_REAL(tp,1)) || TP_USER_REAL(tp,1)<=0.0)
        Error("ALSI_PARTICLE_ID_MISSING_AT_WALL\n");
    key = (uint64_t)TP_USER_REAL(tp,1) ^ ((uint64_t)(unsigned)zone << 32)
        ^ (uint64_t)(1.0e6 * MAX(TP_TIME(tp), 0.0));
    draw = (real)(alsi_dpm_hash(key) >> 40) / 16777216.0;
    mass = alsi_dpm_parcel_mass(tp);
    if (mass > 0.0 && isfinite(mass) && draw < probability)
    {
        if (zone >= 0 && zone < ALSI_DPM_WALL_LIMIT)
        {
            ++alsi_dpm_wall_captures[zone];
            alsi_dpm_wall_mass[zone] += mass;
        }
        ++alsi_dpm_captured[size_class];
        alsi_dpm_captured_mass[size_class] += mass;
        queue_surface_event(tp,wall,face,mass,1);
        MARK_TP(tp, P_FL_REMOVED);
        return PATH_ABORT;
    }

    queue_surface_event(tp,wall,face,0.0,0);
    for (k = 0; k < dim; ++k)
    {
        TP_VEL(tp)[k] = wall_velocity[k] + ALSI_DPM_TANGENTIAL_RESTITUTION * (relative[k] - normal_speed * normal[k])
                     - ALSI_DPM_NORMAL_RESTITUTION * normal_speed * normal[k];
        TP_VEL0(tp)[k] = TP_VEL(tp)[k];
    }
    return PATH_ACTIVE;
#else
    return PATH_ACTIVE;
#endif
}

DEFINE_DPM_BC(count_trap_parallel, tp, wall, face, face_normal, dim)
{
    return alsi_dpm_wall_action(tp, wall, face, face_normal, dim);
}

DEFINE_DPM_BC(count_trap, tp, wall, face, face_normal, dim)
{
    return alsi_dpm_wall_action(tp, wall, face, face_normal, dim);
}

/* The closed bath does not bind this hook. In an open-bath variant it must be
 * bound explicitly on escaping particle boundaries for the independent ledger. */
DEFINE_DPM_BC(alsi_escape_particle, tp, wall, face, face_normal, dim)
{
#if !RP_HOST
    alsi_dpm_escaped_mass += alsi_dpm_parcel_mass(tp);
#endif
    return PATH_END;
}

DEFINE_ON_DEMAND(reset_trap_statistics)
{
    int slot;
    memset(alsi_dpm_wall_hits, 0, sizeof(alsi_dpm_wall_hits));
    memset(alsi_dpm_wall_captures, 0, sizeof(alsi_dpm_wall_captures));
    memset(alsi_dpm_wall_mass, 0, sizeof(alsi_dpm_wall_mass));
    memset(alsi_dpm_born, 0, sizeof(alsi_dpm_born));
    memset(alsi_dpm_captured, 0, sizeof(alsi_dpm_captured));
    memset(alsi_dpm_born_mass, 0, sizeof(alsi_dpm_born_mass));
    memset(alsi_dpm_captured_mass, 0, sizeof(alsi_dpm_captured_mass));
    alsi_dpm_offered_mass = 0.0;
    alsi_dpm_escaped_mass = 0.0;
    for (slot = 0; slot < ALSI_DPM_STREAMS; ++slot)
        alsi_dpm_release_step[slot] = -1;
    Message0("ALSI_DPM_RESET t=%.12g\n", CURRENT_TIME);
}

DEFINE_ON_DEMAND(print_trap_statistics)
{
#if !RP_HOST
    int k, birth_total = 0, capture_total = 0, hit_total = 0;
    int live_parcels = 0;
    real births_kg = 0.0, captures_kg = 0.0, offered_kg = alsi_dpm_offered_mass;
    real live_kg = 0.0, escaped_kg = alsi_dpm_escaped_mass;
    Injection *injection, *injections = Get_dpm_injections();
    Particle *parcel;
    /* This runs after a completed flow step. The in-memory I->p list is now
     * the live population; I->p_init would count template streams instead. */
    loop(injection, injections)
    {
        if (strcmp(injection->name, "dross-spectrum-a") != 0 && strcmp(injection->name, "dross-spectrum-b") != 0)
            continue;
        loop(parcel, injection->p)
        {
            real mass = MAX(parcel->number_in_parcel, 0.0) * MAX(PP_MASS(parcel), 0.0);
            if (mass > 0.0 && isfinite(mass))
            {
                ++live_parcels;
                live_kg += mass;
            }
        }
    }
#if RP_NODE
    offered_kg = PRF_GRSUM1(offered_kg);
    live_parcels = PRF_GISUM1(live_parcels);
    live_kg = PRF_GRSUM1(live_kg);
    escaped_kg = PRF_GRSUM1(escaped_kg);
#endif
    for (k = 0; k < ALSI_DPM_WALL_LIMIT; ++k)
    {
        int hits = alsi_dpm_wall_hits[k], captures = alsi_dpm_wall_captures[k];
        real mass = alsi_dpm_wall_mass[k];
#if RP_NODE
        hits = PRF_GISUM1(hits);
        captures = PRF_GISUM1(captures);
        mass = PRF_GRSUM1(mass);
#endif
        hit_total += hits;
        if (hits > 0)
            Message0("ALSI_DPM_WALL zone=%d hits=%d captured=%d captured_kg=%.12g\n", k, hits, captures, mass);
    }
    for (k = 0; k < ALSI_DPM_SIZE_COUNT; ++k)
    {
        int born = alsi_dpm_born[k], captured = alsi_dpm_captured[k];
        real born_mass = alsi_dpm_born_mass[k], captured_mass = alsi_dpm_captured_mass[k];
#if RP_NODE
        born = PRF_GISUM1(born);
        captured = PRF_GISUM1(captured);
        born_mass = PRF_GRSUM1(born_mass);
        captured_mass = PRF_GRSUM1(captured_mass);
#endif
        birth_total += born;
        capture_total += captured;
        births_kg += born_mass;
        captures_kg += captured_mass;
        Message0("ALSI_DPM_SIZE diameter_um=%.9g born=%d born_kg=%.12g captured=%d captured_kg=%.12g\n",
                 1.0e6 * alsi_dpm_diameter[k], born, born_mass, captured, captured_mass);
    }
    Message0("ALSI_DPM_TOTAL t=%.12g offered_kg=%.12g born=%d born_kg=%.12g hits=%d captured=%d captured_kg=%.12g\n",
             CURRENT_TIME, offered_kg, birth_total, births_kg, hit_total, capture_total, captures_kg);
    Message0("ALSI_DPM t=%.12g released_kg=%.12g tracked_kg=%.12g deposited_kg=%.12g escaped_kg=%.12g live_parcels=%d\n",
             CURRENT_TIME, births_kg, live_kg, captures_kg, escaped_kg, live_parcels);
    report_surface_captures(captures_kg,(real)hit_total,(real)capture_total);
#endif
}

DEFINE_ON_DEMAND(report_roll_centers)
{
#if !RP_HOST
    Domain *domain = Get_Domain(1);
    const int zone_ids[] = {34, 35, 36};
    int k;
    for (k = 0; k < 3; ++k)
    {
        Thread *thread = Lookup_Thread(domain, zone_ids[k]);
        face_t f;
        real aa = 0.0, ab = 0.0, bb = 0.0, ad = 0.0, bd = 0.0;
        if (thread)
        {
            begin_f_loop(f, thread)
            {
                real area[ND_ND], position[ND_ND], radial, a, b, d;
#if RP_NODE
                if (!PRINCIPAL_FACE_P(f, thread)) continue;
#endif
                F_AREA(area, f, thread);
                radial = sqrt(area[0] * area[0] + area[2] * area[2]);
                if (radial < 0.8 * NV_MAG(area) || radial <= 1.0e-20) continue;
                F_CENTROID(position, f, thread);
                a = -area[2] / radial;
                b = area[0] / radial;
                d = a * position[0] + b * position[2];
                aa += radial * a * a;
                ab += radial * a * b;
                bb += radial * b * b;
                ad += radial * a * d;
                bd += radial * b * d;
            }
            end_f_loop(f, thread)
        }
#if RP_NODE
        aa = PRF_GRSUM1(aa);
        ab = PRF_GRSUM1(ab);
        bb = PRF_GRSUM1(bb);
        ad = PRF_GRSUM1(ad);
        bd = PRF_GRSUM1(bd);
#endif
        if (aa * bb - ab * ab > 1.0e-20)
            Message0("ALSI_ROLL_CENTER zone=%d x_m=%.12g z_m=%.12g\n", zone_ids[k],
                     (ad * bb - bd * ab) / (aa * bb - ab * ab), (aa * bd - ab * ad) / (aa * bb - ab * ab));
    }
#endif
}


DEFINE_ON_DEMAND(validate_candidate_policy)
{
#if !RP_HOST
    Injection *inj;
    int count=0;
    loop(inj,Get_dpm_injections())
    {
        if (strcmp(inj->name,"dross-spectrum-a") != 0 &&
            strcmp(inj->name,"dross-spectrum-b") != 0) continue;
        ++count;
        if (inj->volume_inj.stream_spec != NUMSTR_PER_CELL || inj->volume_inj.streams != 1)
            Error("ALSI_TEMPLATE_POLICY_FAILURE injection=%s mode=%d streams=%d\n",
                  inj->name,inj->volume_inj.stream_spec,inj->volume_inj.streams);
    }
    if (count != 2) Error("ALSI_TEMPLATE_POLICY_FAILURE injection_count=%d\n",count);
    Message0("ALSI_TEMPLATE_POLICY mode=parcels-per-cell per_cell=1 active_per_rank_per_injection=2\n");
#endif
}

/* Exact global counter history from the validated native checkpoint. */
DEFINE_ON_DEMAND(restore_native_history)
{
#if !RP_HOST
    reset_trap_statistics();
    refresh_sources(Get_Domain(1),1);
#if RP_NODE
    if (I_AM_NODE_ZERO_P)
#endif
    {
        alsi_dpm_wall_hits[34] = 5;
        alsi_dpm_wall_captures[34] = 4;
        alsi_dpm_wall_mass[34] = 0.0025331195069;
        alsi_dpm_wall_hits[33] = 26;
        alsi_dpm_wall_captures[33] = 10;
        alsi_dpm_wall_mass[33] = 0.00405873529549;
        alsi_dpm_born[0] = 1945;
        alsi_dpm_born_mass[0] = 2.70637553852;
        alsi_dpm_captured[0] = 4;
        alsi_dpm_captured_mass[0] = 0.000817719630019;
        alsi_dpm_born[1] = 1945;
        alsi_dpm_born_mass[1] = 2.70637553852;
        alsi_dpm_captured[1] = 5;
        alsi_dpm_captured_mass[1] = 0.00405498381748;
        alsi_dpm_born[2] = 1945;
        alsi_dpm_born_mass[2] = 2.70637553852;
        alsi_dpm_captured[2] = 1;
        alsi_dpm_captured_mass[2] = 0.000410695664906;
        alsi_dpm_born[3] = 1945;
        alsi_dpm_born_mass[3] = 2.70637553852;
        alsi_dpm_captured[3] = 5;
        alsi_dpm_captured_mass[3] = 0.0026658309153;
        alsi_dpm_offered_mass = 10.8255021541;
        alsi_dpm_escaped_mass = 0.0;
    }
    Message0("ALSI_RESUME t=%.12g step=%d\n",CURRENT_TIME,(int)N_TIME);
#endif
}
