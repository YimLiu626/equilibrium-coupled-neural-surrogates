/* MatCalc CALPHAD first-solid Fe thresholds. Si is normalized to Al + Si. */
#ifndef ALSI_PHASE_LIQUIDUS_H
#define ALSI_PHASE_LIQUIDUS_H
#define PHASE_T_COUNT 5
#define PHASE_SI_COUNT 3
static const real phase_temperatures[PHASE_T_COUNT] = {933.15, 953.15, 973.15, 1000.15, 1023.15};
static const real phase_silicon[PHASE_SI_COUNT] = {0.08, 0.10, 0.12};
static const real phase_values[PHASE_T_COUNT][PHASE_SI_COUNT] = {
    {0.02916001523599, 0.02996359415521, 0.02935018171995},
    {0.0373037487604, 0.03842226277865, 0.0399195596778},
    {0.04660658633804, 0.04805375444436, 0.04989940706274},
    {0.05522360262963, 0.05636478563743, 0.05846316014591},
    {0.06286588704425, 0.06378954673254, 0.06577997304735}
};

static real phase_interpolate(real t, real s)
{
    int i = 0, j = 0;
    real tx, sx, a, b;
    while (i < PHASE_T_COUNT-2 && t > phase_temperatures[i+1]) ++i;
    while (j < PHASE_SI_COUNT-2 && s > phase_silicon[j+1]) ++j;
    tx = (t - phase_temperatures[i])/(phase_temperatures[i+1] - phase_temperatures[i]);
    sx = (s - phase_silicon[j])/(phase_silicon[j+1] - phase_silicon[j]);
    a = phase_values[i][j]*(1.0-sx) + phase_values[i][j+1]*sx;
    b = phase_values[i+1][j]*(1.0-sx) + phase_values[i+1][j+1]*sx;
    return a*(1.0-tx) + b*tx;
}
#endif
