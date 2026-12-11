struct MtpArena {
    Problem* problem;U16 *decoded,*operand;float* raw;
    float *cat,*z,*xn,*part,*residual,*routed,*shared,*logits,*rates;
    U32* ids;void *dsa,*moe;std::size_t dsa_bytes,moe_bytes,size;
    MtpArena(void* p,unsigned rows,unsigned cap){std::size_t off=0;auto take=[&](std::size_t n){auto at=off;off+=(n+255)&~std::size_t(255);return p?static_cast<char*>(p)+at:nullptr;};
        problem=(Problem*)take(sizeof(Problem));decoded=(U16*)take(std::size_t(mtp_cat_width)*mtp_hidden*2);operand=(U16*)take(std::size_t(rows)*mtp_cat_width*2);raw=(float*)take(std::size_t(rows)*mtp_hidden*4);
        cat=(float*)take(std::size_t(rows)*mtp_cat_width*4);
        auto hidden=[&](){return (float*)take(std::size_t(rows)*mtp_hidden*4);};
        z=hidden();xn=hidden();part=hidden();residual=hidden();routed=hidden();shared=hidden();
        logits=(float*)take(std::size_t(rows)*mtp_moe_experts*4);rates=(float*)take(std::size_t(rows)*mtp_moe_top_k*4);ids=(U32*)take(std::size_t(rows)*mtp_moe_top_k*4);
        dsa_bytes=dsa_workspace_bytes(rows,cap);dsa=take(dsa_bytes);
        moe_bytes=std::max({workspace_bytes_cutlass(rows,mtp_moe_experts,mtp_hidden,mtp_moe_intermediate,mtp_moe_top_k),
            workspace_bytes_cutlass(rows,mtp_shared_experts,mtp_hidden,mtp_shared_intermediate,1),
            workspace_bytes(rows,mtp_moe_experts,mtp_hidden,mtp_moe_intermediate,mtp_moe_top_k),
            workspace_bytes_dense(rows,mtp_hidden,mtp_shared_intermediate)});moe=take(moe_bytes);size=off;
    }
};
__global__ void mtp_cat(const float* e,const float* h,float* cat,unsigned rows) {auto j=std::size_t(blockIdx.x)*256+threadIdx.x;if(j<std::size_t(rows)*mtp_hidden){unsigned r=j/mtp_hidden,d=j%mtp_hidden;cat[std::size_t(r)*mtp_cat_width+d]=e[j];cat[std::size_t(r)*mtp_cat_width+mtp_hidden+d]=h[j];}}
__global__ void mtp_add(const float* a,const float* b,float* y,unsigned rows,unsigned* flag){auto j=std::size_t(blockIdx.x)*256+threadIdx.x;if(j<std::size_t(rows)*mtp_hidden){float v=a[j]+b[j];finite(v,flag);y[j]=v;}}
// MTP router logits: the shared serial-lane route projection (src/cuda/core/router_logit_projection_serial.cuh), each expert's
// ascending fmaf chain over the mtp_hidden inputs from +0 (FP16 weights widened exactly); this epilogue keeps the logit and
// raises the nonfinite flag.
struct MtpRouteLogit{
    float* logits;unsigned* flag;
    __device__ void operator()(std::size_t r,unsigned e,float v)const{finite(v,flag);logits[r*mtp_moe_experts+e]=v;}
};
__global__ void router_select(const float* logits,const float* bias,U32* ids,float* rates) {
    __shared__ float sg[mtp_moe_experts];__shared__ U32 keys[mtp_moe_experts];unsigned r=blockIdx.x,e=threadIdx.x;
    if(e<mtp_moe_experts){float v=sig(logits[std::size_t(r)*mtp_moe_experts+e]);sg[e]=v;keys[e]=ordered(v+bias[e]);}__syncthreads();if(e!=0)return;
    bool used[mtp_moe_experts]{};unsigned pick[mtp_moe_top_k];for(unsigned j=0;j<mtp_moe_top_k;++j){unsigned best=mtp_moe_experts;for(unsigned k=0;k<mtp_moe_experts;++k)if(!used[k]&&(best==mtp_moe_experts||keys[k]>keys[best]))best=k;pick[j]=best;used[best]=true;}
    for(unsigned j=1;j<mtp_moe_top_k;++j)for(unsigned k=j;k&&pick[k-1]>pick[k];--k){unsigned t=pick[k-1];pick[k-1]=pick[k];pick[k]=t;}
    float den=0;for(unsigned j=0;j<mtp_moe_top_k;++j)den+=sg[pick[j]];den+=mtp_route_renorm_eps;
    for(unsigned j=0;j<mtp_moe_top_k;++j){ids[std::size_t(r)*mtp_moe_top_k+j]=pick[j];rates[std::size_t(r)*mtp_moe_top_k+j]=sg[pick[j]]/den*mtp_route_scale;}
}
