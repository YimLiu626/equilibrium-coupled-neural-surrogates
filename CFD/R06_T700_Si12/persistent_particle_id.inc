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
