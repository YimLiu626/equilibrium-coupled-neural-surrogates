// A graph recurrence with local equilibrium relaxation on the 700 C / 10 % Si bath.
// State = (temperature deficit, scaled Fe deficit, scaled Si increment, solid kg/m3).
__device__ __forceinline__ float equilibrium(float h,float f,float s,float m){
    const float rho = 2368.444f+0.24f*h;
    const float phi = fmaxf(m,0.0f)/rho;
    const float fe0 = 0.04781348567213732f;
    const float w = 0.325533861950956f;
    const float f0 = 0.0480537544443591f;
    const float den = 1.f-fe0+0.0001f*f-(1.f-w)*phi;
    const float ds = (0.00001f*s-0.00001f*f+(0.1f*(1.f-w)-0.100504144768532f)*phi)/den;
    const float t = fminf(1.f,fmaxf(0.f,h*0.05f));
    const float slope = ds>0.f ? 0.092282630919f + t*(0.0748648500075f-0.092282630919f) :
                      0.072358403316f+t*(0.0559257009125f-0.072358403316f);
    const float adj = -t*(0.04805375444436f-0.03842226277865f)+slope*ds;
    const float excess = -0.00024026877222178f - 0.0001f*f - adj;
    return fmaxf(0.f,rho*excess/(w-f0-adj));
}
extern "C" __global__ void update(const int n, const int *__restrict__ ptr, const int *__restrict__ col,
    const float2 *__restrict__ trans, const float2 *__restrict__ invd, const float4 *__restrict__ src,
    const float4 *__restrict__ initial, const float4 *__restrict__ in, float4 *__restrict__ out,
    const float dt, const float reaction){
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float4 b=initial[i],g=src[i],a=in[i];float2 inv=invd[i];
    float h=g.x,f=g.y,s=g.z,m=g.w;
    for(int k=ptr[i];k<ptr[i+1];++k){
        float4 y=in[col[k]];float2 r=trans[k];
        h=fmaf(y.x,r.x,h);
        f=fmaf(y.y,r.y,f);
        s=fmaf(y.z,r.y,s);
        m=fmaf(y.w,r.y,m);
    }
    h=fmaxf(0.f,fmaf(dt,h,b.x)*inv.x);
    f=fmaf(dt,f,b.y)*inv.y;
    s=fmaf(dt,s,b.z)*inv.y;
    float eq=equilibrium(h,f,s,a.w);
    m=fmaxf(0.f,fmaf(dt,m+reaction*eq,b.w)*(inv.y/(1.f+dt*reaction*inv.y)));
    out[i]=make_float4(h,f,s,m);
}
