// OracleBox National15 v6 | C++17 | see README.md
// OracleBox National15 v6 — 本地900秒，4 GiB内存预算，整局保留MCTS树，Optimized FP32。
// 默认：100万节点、1048576项两路NN缓存（272 MiB）、主Exact TT 1024 MiB。
// 同局正常推进不因换根未命中/定期/75%容量而删树；3.5 GiB软阈值、约3.8 GiB紧急阈值。
// 先回收与真实棋盘不兼容的旧状态；容量或紧急压力持续时保留当前可达树，再保留根前沿。
// 4 GiB是进程内存管理预算，不是操作系统强制限额；采样与预估结合，保留回收临时余量。
// 保留v5时间管理、Exact门限、证明规则、可取消搜索、Ponder、Optimized FP32和原UI。
// 独立NN/Exact缓存不随MCTS回收；撤回/新局仍按原规则清除未来MCTS统计。
#include <atomic>
static std::atomic<unsigned long long> national_epoch{0};
static unsigned long long national_active_epoch=0;
static inline bool national_cancelled(){return national_epoch.load(std::memory_order_relaxed)!=national_active_epoch;}
#define OB_LIBRARY
#define RESEARCH_GATE_LEFT 44
#define RESEARCH_GATE_SAFE 24
// OracleBox Cycle3548 SWA — optimized FP32-only Botzone edition.
// Default & only allowed NN inference mode: optimized_fp32 (no BF16 quantization).
// Same KGCKPT03 checkpoint: data/katagomo_cycle3548_swa.bin.
// Keep original NN+MCTS+Exact algorithms, Top6x4 root coverage, 0.95s budget.
// Linux: g++ -std=c++17 -O3 -pipe -o oraclebox_fp32 source.cpp
// Debug locally: ./oraclebox_fp32 --debug --root-debug --model <path> --once.
// 上传这一个 CPP；继续使用原有 data/katagomo_cycle3548_swa.bin。
// 原网络规模、KGCKPT03、165 个 FP32 张量及 checkpoint 身份校验保持不变。
// 所有层均保留 FP32；没有 BF16 转换或降精度运算。
// CPU 或编译器不支持 BF16 时自动回退 FP32；不需要 OpenBLAS 或自定义头文件。
// Botzone 自带 Eigen；若缺少 Eigen，则 FP32 矩阵计算回退原生内核。
// 保留 Top6x4、0.95 秒目标、Keep Running、原精确解/搜索预算逻辑。
// 编译：GNU C++17，不要额外给整个程序加 -march=native / -mavx2 / -mfma。
#include <bits/stdc++.h>
#include <immintrin.h>

// Force FP32 at compile time (including if a build server passes a BF16 mode).
#ifdef OB_NN_ACCEL_DEFAULT
#undef OB_NN_ACCEL_DEFAULT
#endif
#define OB_NN_ACCEL_DEFAULT 4
#ifndef OB_NN_DISABLE_BF16
#define OB_NN_DISABLE_BF16 1
#endif

#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11 && !defined(OB_NN_DISABLE_BF16)
#define OB_SINGLE_HAS_BF16_CODE 1
#else
#define OB_SINGLE_HAS_BF16_CODE 0
#endif

#if !defined(OB_NN_DISABLE_EIGEN)
# if defined(__has_include)
#  if __has_include(<Eigen/Core>)
#   define OB_SINGLE_HAS_EIGEN 1
#   define OB_SINGLE_EIGEN_HEADER <Eigen/Core>
#  elif __has_include(<eigen3/Eigen/Core>)
#   define OB_SINGLE_HAS_EIGEN 1
#   define OB_SINGLE_EIGEN_HEADER <eigen3/Eigen/Core>
#  else
#   define OB_SINGLE_HAS_EIGEN 0
#  endif
# else
#  define OB_SINGLE_HAS_EIGEN 1
#  define OB_SINGLE_EIGEN_HEADER <Eigen/Core>
# endif
#else
# define OB_SINGLE_HAS_EIGEN 0
#endif

// ISA 限定只作用于 Eigen 区域；原搜索和原 AVX2/no-fma 内核不受影响。
#if OB_SINGLE_HAS_EIGEN
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#pragma GCC optimize("O3","fp-contract=off")
#pragma push_macro("__AVX__")
#pragma push_macro("__AVX2__")
#pragma push_macro("__FMA__")
#ifndef __AVX__
#define __AVX__ 1
#endif
#ifndef __AVX2__
#define __AVX2__ 1
#endif
#ifndef __FMA__
#define __FMA__ 1
#endif
#define EIGEN_DONT_PARALLELIZE
#define EIGEN_MPL2_ONLY
#include OB_SINGLE_EIGEN_HEADER
namespace obnn_detail {
__attribute__((noinline))
bool fp32_linear(const float*src,const float*w,int rows,int in,int out,float*dst){
    using Mat=Eigen::Matrix<float,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
    Eigen::Map<const Mat>a(src,rows,in),b(w,out,in);
    Eigen::Map<Mat>c(dst,rows,out);c.noalias()=a*b.transpose();return true;
}
}
#pragma pop_macro("__FMA__")
#pragma pop_macro("__AVX2__")
#pragma pop_macro("__AVX__")
#pragma GCC pop_options
#else
namespace obnn_detail {
bool fp32_linear(const float*,const float*,int,int,int,float*){return false;}
}
#endif


// ===== Embedded acceleration context =====
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace accel {
enum Mode { NATIVE, PREVIOUS_FP32, WORKSPACE_FP32, FUSED_FP32, OPT_FP32,
    BF16_ALL, BF16_FFN, BF16_INNER, BF16_FFN_INNER, PREVIOUS_BF16, COUNT };
inline const char* name(Mode m){
    const char* names[]={"native_fp32","previous_fast_fp32","workspace_fp32","fused_fp32",
        "optimized_fp32","optimized_bf16_all","optimized_bf16_ffn","optimized_bf16_inner",
        "optimized_bf16_ffn_inner","previous_bf16"};
    return names[int(m)];
}
bool has_avx2_fma();
bool has_bf16();
void convert_bf16(const float*,std::uint16_t*,int);
void bf16_reference(const std::uint16_t*,const std::uint16_t*,int,int,int,float*);
void bf16_tiled(const std::uint16_t*,const std::uint16_t*,int,int,int,float*);
inline std::uint16_t to_bf16(float x){
    std::uint32_t bits;std::memcpy(&bits,&x,4);bits+=0x7fffU+((bits>>16)&1U);return std::uint16_t(bits>>16);
}
struct Workspace {
    std::vector<float> sp,gl,trunk,x,norm,q,k,v,attended,key_columns,proj,a,gate,qkv,upgate;
    std::vector<float> pp,pg,pooled,poolmap,plog,vconv,vpool,hidden,output;
    std::vector<std::uint16_t> bf16_input;
};
struct Packed {int in=0,out=0,block=0;bool ffn=false;std::vector<std::uint16_t> bf16,interleaved;};
inline std::vector<std::uint16_t> interleave(const std::uint16_t* w,int in,int out){
    std::vector<std::uint16_t> result(in*out);
    for(int o=0;o<out;o+=32)for(int j=0;j<in;j+=2)for(int z=0;z<32;z++){
        size_t index=size_t(o)*in+size_t(j)*32+z*2;
        result[index]=w[(o+z)*in+j];result[index+1]=w[(o+z)*in+j+1];
    }
    return result;
}
struct StemTerm {int edge=0,kernel=0;};
struct Context {
    Mode mode=OPT_FP32;
    bool allow_bf16=true;
    mutable Workspace workspace;
    std::array<std::vector<float>,16> qkv_weights,upgate_weights;
    std::unordered_map<const float*,Packed> packed;
    std::array<std::vector<StemTerm>,60> stem_terms;
    std::vector<float> stem_constant;
    const float* spatial_weights=nullptr;
    Context(){if(!has_avx2_fma())mode=NATIVE;}
    void select(Mode requested){
        mode=requested;
        if(!has_avx2_fma())mode=NATIVE;
        if(mode>=BF16_ALL&&!bf16_supported())mode=OPT_FP32;
    }
    bool bf16_supported()const{return allow_bf16&&has_bf16();}
    bool reuse()const{return mode>=WORKSPACE_FP32&&mode!=PREVIOUS_BF16;}
    bool fused()const{return mode>=FUSED_FP32&&mode!=OPT_FP32&&mode!=PREVIOUS_BF16;}
    bool sparse()const{return mode>=OPT_FP32&&mode!=PREVIOUS_BF16;}
    void pack(const float* weights,int in,int out,int block,bool ffn){
        Packed p;p.in=in;p.out=out;p.block=block;p.ffn=ffn;p.bf16.resize(in*out);
        for(int j=0;j<in*out;j++)p.bf16[j]=to_bf16(weights[j]);
        p.interleaved=interleave(p.bf16.data(),in,out);
        packed.emplace(weights,std::move(p));
    }
    template<class Network> void prepare(const Network& net){
        packed.clear();
        for(int b=0;b<16;b++){
            std::string prefix="blocks."+std::to_string(b)+".";
            auto& qkv=qkv_weights[b];qkv.clear();qkv.reserve(384*128);
            for(const char* key:{"q_proj.weight","k_proj.weight","v_proj.weight"}){
                const float* w=net.get(prefix+key);qkv.insert(qkv.end(),w,w+128*128);pack(w,128,128,b,false);
            }
            auto& up=upgate_weights[b];up.clear();up.reserve(640*128);
            for(const char* key:{"ffn_linear1.weight","ffn_linear_gate.weight"}){
                const float* w=net.get(prefix+key);up.insert(up.end(),w,w+320*128);pack(w,128,320,b,true);
            }
            pack(qkv.data(),128,384,b,false);pack(up.data(),128,640,b,true);
            pack(net.get(prefix+"out_proj.weight"),128,128,b,false);
            pack(net.get(prefix+"ffn_linear2.weight"),320,128,b,true);
        }
        spatial_weights=net.get("conv_spatial.weight");
        stem_constant.assign(60*128,0.f);
        for(int t=0;t<60;t++){
            stem_terms[t].clear();int pos=net.odd_positions[t],y=pos/11,x=pos%11;
            for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++){
                int yy=y+ky-1,xx=x+kx-1;
                if((unsigned)yy>=11||(unsigned)xx>=11)continue;
                if((xx+yy)&1){
                    int edge=0;while(edge<60&&net.odd_positions[edge]!=yy*11+xx)++edge;
                    if(edge<60)stem_terms[t].push_back({edge,ky*3+kx});
                }
            }
            for(int c=0;c<128;c++){
                float z=0;
                for(int ic=0;ic<3;ic++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++){
                    int yy=y+ky-1,xx=x+kx-1;
                    if((unsigned)yy>=11||(unsigned)xx>=11)continue;
                    bool one=ic==0||(ic==1&&!(xx&1)&&!(yy&1))||(ic==2&&(xx&1)&&(yy&1));
                    if(one)z+=spatial_weights[(c*22+ic)*9+ky*3+kx];
                }
                stem_constant[t*128+c]=z;
            }
        }
    }
    template<class Board> void stem(const Board& b,std::uint64_t state,const float* global,std::vector<float>& x)const{
        // Input V7 has nonzero spatial channels 0..3 only. Channels 0..2 are constant.
        // Transformer consumes odd positions only. No unneeded even positions are evaluated.
        std::uint64_t active=0;
        for(int e=0;e<b.E;e++)if(state>>e&1ULL){
            int pos=b.y[e]*11+b.x[e],token=0;
            for(int y=0;y<11;y++)for(int xx=0;xx<11;xx++)if((xx+y)&1){
                if(y*11+xx==pos)active|=1ULL<<token;++token;
            }
        }
        x.resize(60*128);
        for(int t=0;t<60;t++)for(int c=0;c<128;c++){
            float z=global[c]+stem_constant[t*128+c];
            for(const auto& term:stem_terms[t])if(active>>term.edge&1ULL)
                z+=spatial_weights[(c*22+3)*9+term.kernel];
            x[t*128+c]=z;
        }
    }
    bool linear(const float* src,const float* w,const float* bias,int rows,int in,int out,std::vector<float>& dst)const{
        if(mode==NATIVE)return false;
        auto it=packed.find(w);
        bool low=mode>=BF16_ALL&&it!=packed.end()&&bf16_supported();
        if(low&&(mode==BF16_FFN||mode==BF16_FFN_INNER)&&!it->second.ffn)low=false;
        if(low&&(mode==BF16_INNER||mode==BF16_FFN_INNER)&&(it->second.block==0||it->second.block==15))low=false;
        if(low){
            std::vector<std::uint16_t> local;
            auto& input=reuse()?workspace.bf16_input:local;input.resize(rows*in);
            convert_bf16(src,input.data(),rows*in);
            if(mode==PREVIOUS_BF16)bf16_reference(input.data(),it->second.bf16.data(),rows,in,out,dst.data());
            else bf16_tiled(input.data(),it->second.interleaved.data(),rows,in,out,dst.data());
         }else if(!obnn_detail::fp32_linear(src,w,rows,in,out,dst.data()))return false;
        if(bias)for(int r=0;r<rows;r++)for(int o=0;o<out;o++)dst[r*out+o]+=bias[o];
        return true;
    }
};
}

// ===== Embedded ISA kernels =====
#include <immintrin.h>
namespace accel {
bool has_avx2_fma(){__builtin_cpu_init();return __builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");}
#if OB_SINGLE_HAS_BF16_CODE
bool has_bf16(){__builtin_cpu_init();return __builtin_cpu_supports("avx512bf16")&&__builtin_cpu_supports("avx512bw");}
__attribute__((target("avx512f,avx512bw,avx512bf16")))
void convert_bf16(const float* src,std::uint16_t* dst,int n){
    int i=0;
    for(;i+16<=n;i+=16)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+i),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(src+i)));
    for(;i<n;i++)dst[i]=to_bf16(src[i]);
}
__attribute__((target("avx512f,avx512bw,avx512bf16")))
void bf16_reference(const std::uint16_t* a,const std::uint16_t* w,int rows,int in,int out,float* dst){
    for(int r=0;r<rows;r++)for(int o=0;o<out;o+=4){
        __m512 acc[4]={_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps(),_mm512_setzero_ps()};
        for(int j=0;j<in;j+=32){
            auto x=(__m512bh)_mm512_loadu_si512(a+r*in+j);
            for(int z=0;z<4;z++)acc[z]=_mm512_dpbf16_ps(acc[z],x,(__m512bh)_mm512_loadu_si512(w+(o+z)*in+j));
        }
        for(int z=0;z<4;z++)dst[r*out+o+z]=_mm512_reduce_add_ps(acc[z]);
    }
}
__attribute__((target("avx512f,avx512bw,avx512bf16")))
void bf16_tiled(const std::uint16_t* a,const std::uint16_t* w,int rows,int in,int out,float* dst){
    // Weights: [output tile32][input pair][output32][pair2]. Each lane is
    // an output channel, so no horizontal reduction is needed. Four rows
    // share weight loads; eight independent accumulators hide instruction latency.
    for(int r=0;r<rows;r+=4)for(int o=0;o<out;o+=32){
        __m512 c00=_mm512_setzero_ps(),c01=c00,c10=c00,c11=c00,c20=c00,c21=c00,c30=c00,c31=c00;
        const int r1=std::min(r+1,rows-1),r2=std::min(r+2,rows-1),r3=std::min(r+3,rows-1);
        for(int j=0;j<in;j+=2){
            const auto* wp=w+size_t(o)*in+j*32;
            __m512bh w0=(__m512bh)_mm512_loadu_si512(wp),w1=(__m512bh)_mm512_loadu_si512(wp+32);
            std::uint32_t b0,b1,b2,b3;
            std::memcpy(&b0,a+r*in+j,4);std::memcpy(&b1,a+r1*in+j,4);
            std::memcpy(&b2,a+r2*in+j,4);std::memcpy(&b3,a+r3*in+j,4);
            __m512bh x0=(__m512bh)_mm512_set1_epi32(b0),x1=(__m512bh)_mm512_set1_epi32(b1);
            __m512bh x2=(__m512bh)_mm512_set1_epi32(b2),x3=(__m512bh)_mm512_set1_epi32(b3);
            c00=_mm512_dpbf16_ps(c00,x0,w0);c01=_mm512_dpbf16_ps(c01,x0,w1);
            c10=_mm512_dpbf16_ps(c10,x1,w0);c11=_mm512_dpbf16_ps(c11,x1,w1);
            c20=_mm512_dpbf16_ps(c20,x2,w0);c21=_mm512_dpbf16_ps(c21,x2,w1);
            c30=_mm512_dpbf16_ps(c30,x3,w0);c31=_mm512_dpbf16_ps(c31,x3,w1);
        }
        _mm512_storeu_ps(dst+r*out+o,c00);_mm512_storeu_ps(dst+r*out+o+16,c01);
        if(r+1<rows){_mm512_storeu_ps(dst+(r+1)*out+o,c10);_mm512_storeu_ps(dst+(r+1)*out+o+16,c11);}
        if(r+2<rows){_mm512_storeu_ps(dst+(r+2)*out+o,c20);_mm512_storeu_ps(dst+(r+2)*out+o+16,c21);}
        if(r+3<rows){_mm512_storeu_ps(dst+(r+3)*out+o,c30);_mm512_storeu_ps(dst+(r+3)*out+o+16,c31);}
    }
}
#else
bool has_bf16(){return false;}
void convert_bf16(const float*src,std::uint16_t*dst,int n){for(int i=0;i<n;i++)dst[i]=to_bf16(src[i]);}
void bf16_reference(const std::uint16_t*,const std::uint16_t*,int,int,int,float*){
    throw std::logic_error("BF16 unavailable in this compiler; FP32 fallback is required");
}
void bf16_tiled(const std::uint16_t*,const std::uint16_t*,int,int,int,float*){
    throw std::logic_error("BF16 unavailable in this compiler; FP32 fallback is required");
}
#endif
}

// ===== Original complete Botzone program with NN acceleration =====
// Botzone: OracleBox B0 (lazy incremental full-depth Twin) + KataGomo cycle3548 SWA weights.
// Full 5x5 NN/MCTS/Exact, Top-6 x 4 root coverage, 0.95s request cap, Keep Running.
// Upload data/katagomo_cycle3548_swa.bin into Botzone user storage before running.
// B0 Twin; B4 representative classification remains DISABLED. Root coverage is enabled.
// New checkpoint format KGCKPT03 (165 FP32 tensors), strictly validated at startup.
// Missing or incompatible weights: fail loudly, NEVER silently downgrade to non-NN.
#ifndef TYPEB_REP_CLASSIFY
#define TYPEB_REP_CLASSIFY 0
#endif
// Phase V: new ablation switches. Based on validated Phase IV lazy-Twin full NN engine.
#ifndef TYPEB_FAST_CLASS_KEYS
#define TYPEB_FAST_CLASS_KEYS 0
#endif
#ifndef TYPEB_SMALL_COMPONENT_ORBITS
#define TYPEB_SMALL_COMPONENT_ORBITS 0
#endif
#ifndef TYPEB_COMPONENT_MAX_FREE
#define TYPEB_COMPONENT_MAX_FREE 43
#endif
// Phase-IV candidate: full v9 NN/MCTS with audited lazy incremental full-depth Twin.
// Correctness-validated research candidate, NOT proven stronger in 1-second full PK.
#define FUSE_TWIN_MAX_FREE 60
#define TYPEB_TWIN_INCREMENTAL 1
#define TYPEB_TWIN_LAZY 1
#define TYPEB_TT_CHILD_CERT 0
// Phase IV: incremental Twin and verified TT child-bound witness ablations.
#ifndef TYPEB_TWIN_INCREMENTAL
#define TYPEB_TWIN_INCREMENTAL 0
#endif
#ifndef TYPEB_TWIN_LAZY
#define TYPEB_TWIN_LAZY 0
#endif
#ifndef TYPEB_TT_CHILD_CERT
#define TYPEB_TT_CHILD_CERT 0
#endif
#ifndef TYPEB_TWIN_CACHE
#define TYPEB_TWIN_CACHE 1
#endif
#ifndef TYPEB_GENERAL_ISO
#define TYPEB_GENERAL_ISO 0
#endif
#ifndef TYPEB_ISO_MIN_FREE
#define TYPEB_ISO_MIN_FREE 16
#endif
#ifndef TYPEB_ISO_MAX_FREE
#define TYPEB_ISO_MAX_FREE 42
#endif
#ifndef TYPEB_ISO_ROOT_ONLY
#define TYPEB_ISO_ROOT_ONLY 0
#endif
#ifndef TYPEB_CHILD_D4
#define TYPEB_CHILD_D4 0
#endif
// ProofRepair RELEASE candidate, 2026-10-16. Based on partial V9 fusion.
// Strict root bounds and executable-move certificates are distinct.
// A proof-first witness is NEVER overwritten by optional exact-margin refinement.
// Switchable ablations: PROOF_REPAIR_REFINE_WIN, PROOF_REPAIR_REUSE_ROOT,
// PROOF_REPAIR_STATIC_WIN_ACTION. See PROOF_REPAIR_EVALUATION.md.
// FUSION: audited late exact search transfer from BEST_VERIFIED_BASELINE.
// Ablation switches: -DFUSE_DEGREE_ORDER=0 and -DFUSE_FAST_SAFE_GATE=0
#ifndef FUSE_TWIN_ORBITS
#define FUSE_TWIN_ORBITS 1
#endif
#ifndef FUSE_TWIN_MAX_FREE
#define FUSE_TWIN_MAX_FREE 14
#endif
#ifndef FUSE_DEGREE_ORDER
#define FUSE_DEGREE_ORDER 1
#endif
#ifndef FUSE_FAST_SAFE_GATE
#define FUSE_FAST_SAFE_GATE 0
#endif
#define OB_DEBUG_DEFAULT 0
// OracleBox B0: KataGomo cycle3548 SWA checkpoint, native FP32 NN inference.
// Full 165-tensor architecture matches v9; KGCKPT03 checkpoint format is verified.
// Per-turn Botzone budget 0.95 seconds, including charged initialization and finish reserve.
// Model path: data/katagomo_cycle3548_swa.bin (upload this file separately).
// No ONNX or framework required at runtime.
#ifndef OB_NN_CHECKPOINT_ID_HEX
#define OB_NN_CHECKPOINT_ID_HEX "b7c969b623daebcca292b4f1bae7438415669d1e3d9b21dcc015a3f67527e846"
#endif
#if defined(__GNUC__)
#pragma GCC optimize("O3")
#endif

/*
MIT License

Copyright (c) 2026 OracleBox contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The vendored nlohmann/json header has its own MIT license in src/vendor/LICENSE.json.

This license covers only original OracleBox code. It does not relicense the user-supplied V7.3.2 source or its derivatives in opponents/. Rights in those portions remain with their respective rights holders.
*/

#define main ob_unused_original_v7_main
// ================================================================
// pencil_allcock_V7_3_2_botzone_1s_integrated_reuse.cpp
// Botzone 1s integrated profile:
// - keep V7.3.2 Root-RAVE / score-canonical DAG / D4 root pruning / cross-turn Tree Reuse;
// - import the proven 1s infrastructure from round12_optimized:
//   incremental Board masks, fixed-array hot paths, adaptive deferred widening,
//   48/8 chain-plan with local deadlines, SafePhase wall-clock cap,
//   fixed open-address LateExact TT + exact-leaf cache reuse, and 0.95s request budget.
// - LateExact starts at used>=28, cap 0.50s, leaving >=0.30s fallback room.
// Search evaluation/UCB/RAVE/theory semantics are otherwise preserved from V7.3.2.
// ================================================================
// ================================================================
// pencil_allcock_V7_3_2_stableinfra.cpp
// V7.3.2-SI：在 V7.3.2 KataGo-style Tree/DAG Reuse + Root D4 pruning 上，
// 回移 V5.4.2a 的平台稳定时间基础设施与 MCTS Node 内存瘦身；不改变核心搜索策略。
// V7.3.2：以实战 27:13 优于 V7.2.2（K2）的 V7.3.1 为基线，新增“Root Score-Canonical
// D4 Symmetry Pruning”。沿用 KataGo rootSymmetryPruning 的核心原则：只在根节点屏蔽对称等价
// 动作，不改变内部树搜索。相比旧 V6.4.2 仅前4步/零得分/quiet-safe 的保守合并，本版利用
// K1 已验证的未来等价语义，把根状态对称判定压缩为 (D4(used), score0, score1, player)：
// 1) 默认覆盖 used=0..21，即完整 Root-RAVE + 中期 MCTS；used>=22 的 LateExact 主阶段不扩展范围；
// 2) 历史已完成盒子的 own[0]/own[1] 空间分布不参与 stabilizer，因为未来合法动作与增量价值只
//    依赖 used、双方当前 score 与 player；因此得分后仍可识别严格未来等价的 D4 根对称；
// 3) 根裁剪采用更强的 successor-canonical 判定：即使父局面本身不完全对称，只要两个根动作
//    落下后得到的 (D4-canonical used, score0, score1, next_player) 完全相同，就只搜索一个代表；
//    parent stabilizer 仍用于旧式对称 RAVE 聚合，额外 successor 等价类不把 AMAF 样本强行混合；
// 4) 不修改 UCB、RAVE beta、Rollout、候选生成、Tree Reuse、Exact/LateExact 或根终选公式；
// 5) 可用 -DENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING=0 恢复 V7.3.1 原本的前4步保守
//    Root Symmetry Merge，便于单变量 A/B。
//
// V7.3.1：以实战显著优于 K1 的 V7.2.2（K2）为唯一基线，引入“仅中期 MCTS”
// 的跨己方回合 Tree/DAG Reuse；前期 Root-RAVE 搜索严格冷启动，不复用其树。
// 设计借鉴 KataGo 的 child-to-root promotion + reachable-subtree sweep，但适配本引擎
// 单线程、根玩家视角 value、父动作 EdgeStats 与状态 DAG 分离的结构：
// 1) used < ROOT_RAVE_MAX_USED_EDGES：每次 MCTS 与 K2 完全一样 reset，RAVE 树永不跨回合；
// 2) 默认 used=6..21：上一轮本方中期 MCTS 若在 DAG 中已搜索到当前真实状态，则尝试复用；
// 3) 不把旧子树 Node 直接当根。先用当前真实 Board 重新 init(root=true)，重新计算根候选、
//    theory/near forecast/根元数据，再按 literal edge 只嫁接旧节点中严格匹配的本父 EdgeStats；
// 4) 只保留这些嫁接动作以下真正可达的 DAG 子树，其余旧分支 sweep 掉；DAG key 原样重建；
// 5) 新根的 visits/action_visits/value/margin 只由成功嫁接的根 EdgeStats 重构，避免把旧状态级
//    rollout 计数误当作新根本地动作样本；子树内部统计完整保留；
// 6) 只有同一 engine player、真实 used 严格前进、且至少带回少量本地动作样本时才复用；
//    key/压缩后棋盘一致性校验失败、未命中、样本过少时自动退化为 K2 冷启动；
// 7) 不继承 KataGo 的 carried-over time 折扣：本回合 K2 原时间预算保持不变，旧树是纯搜索增益；
// 8) used>=22 默认进入 LateExact 主阶段，Tree Reuse 关闭；可用 -DENABLE_MIDGAME_TREE_REUSE=0
//    恢复 K2 每次 MCTS reset 的行为，便于单变量 A/B。
//
// V7.2.2（K2）：以已验证正收益的 V7.2-K1 为基线，只强化普通 ExactSolver 的
// 转置表与走法排序，不改变 MCTS / Rollout / Allcock / 根终选策略：
// 1) ExactSolver TT 状态按 (D4-canonical used, score0, score1, player) 合并，
//    忽略历史已完成盒子的具体归属位置；这是与 K1 相同的严格未来等价压缩；
// 2) TT 从“只缓存未剪枝精确值”升级为 EXACT/LOWER/UPPER 区间边界，
//    Alpha-Beta cutoff 产生的有效边界不再丢弃；
// 3) TT 记录 canonical best move，命中后映射回当前朝向并优先搜索，增强剪枝；
// 4) LateExact 复用已有 canonical best move 做递归 TT move ordering，并用 8-bit
//    D4 变换查表替代逐 bit 对称变换，降低高频 canonicalization 成本；
// 5) 所有改动都只影响精确搜索速度/顺序，不改变叶值、候选集合或证明条件；
// 6) 可用 -DENABLE_K2_EXACT_TT=0 严格恢复 K1 的两套 Exact 搜索路径，便于单变量 A/B。
//
// V7.2-K1：仅修改 MCTS-DAG 等价状态键。对相同 used、双方当前 score、player 的合法状态，
// 历史已完成盒子的具体归属位置不影响任何未来合法动作、成盒结构或最终增量价值；
// 因而 DAG 可忽略 own[0]/own[1] 的空间分布，只保留 score0/score1/player。
// 可用 -DENABLE_MCTS_SCORE_CANONICAL_KEY=0 严格恢复 V7.2 原 DAG 键，便于单变量 A/B。
// V7.2：以 V7.1 为稳定基线，将 Rollout 尾部“小 Minimax”改写为结果等价的
// Alpha-Beta 搜索。候选动作、叶节点评价、根玩家最大化/对手最小化规则、
// 形状排序、平局处理和 128 节点防御预算全部保持不变；新增词典序
// (utility, margin) Alpha-Beta 窗口与 EXACT/LOWER/UPPER 转置表边界。
// 完整搜索时应与原 Minimax 选择相同动作，剪枝仅减少不可能改变结果的分支；
// 节点预算耗尽仍整体回退原形状 Rollout，不使用半成品值。
// 可用 -DENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA=0 单独关闭，恢复 V7.1 的
// 普通记忆化 Minimax，便于严格单变量 A/B 测试。
//
// V7.1：以 V6.4.8 为稳定基线，实现“小 Minimax 阶段1”战略牺牲挑战者。
// 当 Rollout 只剩 1~3 条 quiet-safe、且小 Minimax 已完整选出最佳安全边时，
// 额外提名至多一条高可信危险边作为 challenger：优先考虑一步后可被统一
// Allcock Oracle 精确识别的动作，其次考虑严格 2-chain 中间边与 unique_edge
// 推荐边。随后使用节点预算受限的两动作 AB+，只比较“最佳安全边”和
// “战略牺牲边”。只有两个分支均完整求解时才允许 challenger 覆盖安全边；
// 预算耗尽、候选不可靠或求解失败时，严格保留原小 Minimax 结果，不采用
// 半成品值，也不把所有危险边加入 Minimax，从而控制 Rollout 时间开销。
// 可用 -DENABLE_SAFE_MINIMAX_CHALLENGER=0 单独关闭，恢复 V6.4.8 行为。
//
// 完整保留 V6.4.8 的一般无 quiet-safe AB+：FC1 公共前缀压缩及统一 Allcock
// Oracle 均未能精确结束时，仅在普通安全发展边耗尽、残局规模通过保守门控、
// 且当前不是已交给第一阶段 DCAB1 的严格 double-cross 分叉时，使用节点预算
// 受限的完整 AB+ 尝试求当前状态精确价值。完整完成才采用，预算耗尽则回退。
//
// 同时完整保留 V6.4.7 的 Oracle 去重优化：连续吃格模块在每次落子后若统一
// 链环 Oracle 已精确命中，直接携带 SimulationResult 返回外层；若本次 Oracle
// 未命中，则记录最终已检查状态，下一轮 FC1 未改变棋盘时跳过同状态失败检查。
// “第一阶段”精确化：Graph 确认 2-chain / 4-loop 留手分叉后，先由统一
// Allcock 链环 Oracle 判断吃完还是留手；Oracle 无法证明时，仅比较
// take 与 handout 两个根动作的专用小预算 AB+。只有 AB+完整搜索两分支后
// 才采用结果；预算耗尽则完整回退原 25% handout 抽样，不使用半成品值。
//
// 同时完整保留 FC1 的全局“已证明免费捕获”压缩：只压缩简单 opened chain
// 超过最后 2 格的部分、严格 opened loop 超过最后 4 格的部分；quiet-safe
// 是否存在、全局有几个捕获入口均不作为禁用条件，每吃一格都重新证明。
//
// 完整保留 V6.4.3 的根对称-RAVE、Rollout 尾部安全边 Minimax、MCTS-DAG、
// 主动构链、根安全阶段预测、渐进拓宽、根终选和 LateExact。新增模块只在
// Rollout 的无 quiet-safe 残局中，先压缩可严格确认的战略无关吃格公共前缀：
// 1) 当前必须恰好只有一条立即得分边，且该边只吃 1 格；
// 2) Graph 必须确认它属于 opened long-chain / opened loop 的 capture front；
// 3) 当前不能已经存在 2-chain 或 4-loop 的 double-cross / handout 决策；
// 4) 每吃一格都重新建图和复核，3-chain 停在剩 2 格、loop 停在剩 4 格；
// 5) 压缩后再调用统一 LateExact 理论 Oracle；若仍不精确，则继续原 Rollout；
// 6) 任一结构条件不满足即停止，不猜测、不压缩多个得分入口、不处理 gain=2；
// 7) 可用 -DENABLE_ROLLOUT_FORCED_PREFIX=0 单独关闭，恢复 V6.4.3 行为。
// ================================================================*/
#include<bits/stdc++.h>
using namespace std;

const int RED=0;
const int NIL=-1;
const int UPP=50000000;
const int MAXNODE=600000;

// -------------------- Botzone / LongRunning 1s 搜索配置 --------------------
// 所有参数均可通过编译器 -D 覆盖。
#ifndef ENABLE_TIME_MANAGEMENT
#define ENABLE_TIME_MANAGEMENT 1
#endif
#ifndef ENABLE_PROGRESSIVE_WIDENING
#define ENABLE_PROGRESSIVE_WIDENING 1
#endif
#ifndef ENABLE_STOP_EARLY
#define ENABLE_STOP_EARLY 0
#endif
#ifndef ENABLE_CANDIDATE_SHUFFLE
#define ENABLE_CANDIDATE_SHUFFLE 0
#endif
#ifndef SAU_DEBUG
#define SAU_DEBUG 0
#endif
#ifndef SAU_DEBUG_STDERR
#define SAU_DEBUG_STDERR 0
#endif
#ifndef SAU_MAX_MOVE_SECONDS
#define SAU_MAX_MOVE_SECONDS 1.80
#endif
// Botzone C/C++ 默认每回合 1s，整场第一次运行放宽到 2x。
// 搜索层主动留出平台/JSON/flush/极端尾调用余量：首手 1.80s，后续 0.90s。
#ifndef FIRST_SEARCH_MAX_SECONDS
#define FIRST_SEARCH_MAX_SECONDS 1.80
#endif
#ifndef COMPLEX_SEARCH_MAX_SECONDS
#define COMPLEX_SEARCH_MAX_SECONDS 0.95
#endif
#ifndef TIME_MANAGER_DEBUG
#define TIME_MANAGER_DEBUG 0
#endif
#ifndef MCTS_UCB_K
#define MCTS_UCB_K 0.25
#endif
// -------------------- 根节点前6次落边保守 RAVE --------------------
#ifndef ENABLE_ROOT_RAVE
#define ENABLE_ROOT_RAVE 1
#endif
// 已画边数严格小于该值时启用：默认覆盖整盘的前 6 次落边。
#ifndef ROOT_RAVE_MAX_USED_EDGES
#define ROOT_RAVE_MAX_USED_EDGES 6
#endif
// 从根动作开始，最多记录这么多个真实动作；达到上限后停止继续共享。
#ifndef ROOT_RAVE_TRACE_MOVES
#define ROOT_RAVE_TRACE_MOVES 8
#endif
// RAVE 对根 UCB exploitation 的最高占比。最终根终选仍只看真实 EdgeStats。
#ifndef ROOT_RAVE_BETA_MAX
#define ROOT_RAVE_BETA_MAX 0.20
#endif
#ifndef ROOT_RAVE_K
#define ROOT_RAVE_K 64.0
#endif
// RAVE 样本很少时抑制权重，避免一次偶然模拟造成强烈偏置。
#ifndef ROOT_RAVE_SAMPLE_DAMPING
#define ROOT_RAVE_SAMPLE_DAMPING 8.0
#endif
// -------------------- V7.3.1 仅中期跨己方回合 Tree/DAG Reuse --------------------
#ifndef ENABLE_MIDGAME_TREE_REUSE
#define ENABLE_MIDGAME_TREE_REUSE 1
#endif
// 与 Root-RAVE 边界无缝衔接：used<6 的搜索绝不被带入复用链。
#ifndef TREE_REUSE_MIN_USED_EDGES
#define TREE_REUSE_MIN_USED_EDGES ROOT_RAVE_MAX_USED_EDGES
#endif
// 默认只覆盖 LateExact 主阶段之前的中期 MCTS。
#ifndef TREE_REUSE_MAX_USED_EDGES
#define TREE_REUSE_MAX_USED_EDGES 27
#endif
// 命中状态若只有极少本地出边样本，复制/压缩旧树得不偿失，直接冷启动。
#ifndef TREE_REUSE_MIN_CARRIED_ACTION_VISITS
#define TREE_REUSE_MIN_CARRIED_ACTION_VISITS 8
#endif
// -------------------- V7.3.2 Root Score-Canonical D4 Symmetry Pruning --------------------
// 关闭时严格回退 V7.3.1 原有“前4步/零得分/quiet-safe”根对称合并。
#ifndef ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
#define ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING 1
#endif
// 与 Botzone 的 28 边 LateExact 硬接管点一致：used<28 时允许根 score-canonical 对称裁剪。
#ifndef ROOT_SCORE_CANONICAL_SYMMETRY_MAX_USED_EDGES
#define ROOT_SCORE_CANONICAL_SYMMETRY_MAX_USED_EDGES 28
#endif

// -------------------- V6.4.2 前4步根候选严格对称合并（V7.3.1 fallback） --------------------
#ifndef ENABLE_ROOT_SYMMETRY_MERGE
#define ENABLE_ROOT_SYMMETRY_MERGE 1
#endif
// 已画边数严格小于该值时才尝试；默认仍只覆盖前4次落边。
#ifndef ROOT_SYMMETRY_MAX_USED_EDGES
#define ROOT_SYMMETRY_MAX_USED_EDGES 4
#endif
// 只合并在父局面仍为 quiet-safe 的动作，避免次序敏感战术动作被共享。
#ifndef ROOT_SYMMETRY_QUIET_SAFE_ONLY
#define ROOT_SYMMETRY_QUIET_SAFE_ONLY 1
#endif
// 启用完整运行时校验；失败时自动回退到未合并候选。
#ifndef ROOT_SYMMETRY_RUNTIME_VALIDATE
#define ROOT_SYMMETRY_RUNTIME_VALIDATE 1
#endif
// -------------------- V5.3.2 保守 MCTS-DAG / 开地址索引配置 --------------------
// 可通过 -DENABLE_MCTS_DAG=0 关闭状态合并，但仍保留父动作 EdgeStats 结构用于 A/B 测试。
#ifndef ENABLE_MCTS_DAG
#define ENABLE_MCTS_DAG 1
#endif
// V7.2-K1：严格未来等价 DAG 键；关闭即恢复 (used,own0,own1,player)。
#ifndef ENABLE_MCTS_SCORE_CANONICAL_KEY
#define ENABLE_MCTS_SCORE_CANONICAL_KEY 1
#endif
// 每次根搜索独立清空。达到上限后，新状态退化为普通独立节点，已有 DAG 节点继续复用。
#ifndef MCTS_DAG_MAX_ENTRIES
#define MCTS_DAG_MAX_ENTRIES 150000
#endif
// 固定开地址表槽数，必须是 2 的幂。默认 2^19=524288，登记 300000 状态时负载约 57.2%。
#ifndef MCTS_DAG_HASH_CAPACITY
#define MCTS_DAG_HASH_CAPACITY 262144
#endif
// 后继共享状态最多向当前父动作提供多少个“其他父路径”价值先验样本。
#ifndef MCTS_DAG_STATE_PRIOR_VISIT_CAP
#define MCTS_DAG_STATE_PRIOR_VISIT_CAP 32
#endif
// DAG 已经复用后继状态与子树。默认不再叠加共享状态价值伪样本，避免二次共享。
// 仅用于实验时可通过 -DMCTS_DAG_STATE_PRIOR_WEIGHT=0.10 等小值开启。
#ifndef MCTS_DAG_STATE_PRIOR_WEIGHT
#define MCTS_DAG_STATE_PRIOR_WEIGHT 0.0
#endif
// 至少有这么多其他父路径样本时，才在 exploitation 中启用状态先验。
#ifndef MCTS_DAG_MIN_EXTERNAL_VISITS
#define MCTS_DAG_MIN_EXTERNAL_VISITS 2
#endif
// -------------------- V5.3 Rollout Graph 复用配置 --------------------
// 关闭后恢复 V5.1 的 Rollout 调用路径，用于单变量 A/B 测试。
#ifndef ENABLE_ROLLOUT_GRAPH_REUSE
#define ENABLE_ROLLOUT_GRAPH_REUSE 1
#endif
#ifndef PW_C
#define PW_C 2.40
#endif
#ifndef PW_ALPHA
#define PW_ALPHA 0.35
#endif
// 仅对极宽主候选节点使用更保守的渐进拓宽；窄节点继续沿用 V3.4.2。
#ifndef WIDE_PW_PRIMARY_THRESHOLD
#define WIDE_PW_PRIMARY_THRESHOLD 40
#endif
#ifndef WIDE_PW_C
#define WIDE_PW_C 2.30
#endif
#ifndef WIDE_PW_ALPHA
#define WIDE_PW_ALPHA 0.34
#endif
#ifndef ROOT_WARMUP_FRACTION
#define ROOT_WARMUP_FRACTION 0.10
#endif
// 根节点不再永久删除安全边；5x5 棋盘最多 60 条边，因此 60 等价于全部保留。
#ifndef ROOT_MAX_SAFE_CANDIDATES
#define ROOT_MAX_SAFE_CANDIDATES 60
#endif
// 子树仍需控制宽度，但由原来的 20 放宽到 32。
#ifndef TREE_MAX_SAFE_CANDIDATES
#define TREE_MAX_SAFE_CANDIDATES 32
#endif
#ifndef ROOT_MAX_STRATEGIC_CANDIDATES
#define ROOT_MAX_STRATEGIC_CANDIDATES 12
#endif
#ifndef TREE_MAX_STRATEGIC_CANDIDATES
#define TREE_MAX_STRATEGIC_CANDIDATES 8
#endif
// 根动作选择：达到该真实访问数后，优先比较胜率。
#ifndef ROOT_SELECTION_MIN_VISITS
#define ROOT_SELECTION_MIN_VISITS 24
#endif
// 根节点总访问数越高，对“可靠高胜率”分支要求越高；最多提升到 128 次。
#ifndef ROOT_SELECTION_MAX_DYNAMIC_VISITS
#define ROOT_SELECTION_MAX_DYNAMIC_VISITS 128
#endif
#ifndef ROOT_SELECTION_VISIT_FRACTION
#define ROOT_SELECTION_VISIT_FRACTION 0.002
#endif
// 两个分支胜率相差不超过 1 个百分点时，认为接近，改用访问数打破平局。
#ifndef ROOT_SELECTION_WIN_EPS
#define ROOT_SELECTION_WIN_EPS 0.01
#endif
// 胜率接近时使用最终净胜格差作为第二目标。margin 已归一化到 [-1,1]。
#ifndef ROOT_SELECTION_MARGIN_EPS
#define ROOT_SELECTION_MARGIN_EPS 0.02
#endif
// 仅当两个根分支胜率都很低时启用“少输”次级目标，避免影响正常争胜。
#ifndef LOSS_MARGIN_WIN_THRESHOLD
#define LOSS_MARGIN_WIN_THRESHOLD 0.12
#endif
// 根候选预热最多使用的秒数。
#ifndef ROOT_WARMUP_MAX_SECONDS
#define ROOT_WARMUP_MAX_SECONDS 3.0
#endif
// -------------------- V6.4.4-FC1-DCAB1 Rollout double-cross 专用 AB+ --------------------
// Graph 已确认 2-chain / 4-loop handout，且 Allcock Oracle 无法证明动作时，
// 只比较“继续吃 take”与“留手 handout”两个根动作。可单独关闭做 A/B 测试。
#ifndef ENABLE_ROLLOUT_DC_AB
#define ENABLE_ROLLOUT_DC_AB 1
#endif
// 两个根分支合计最多展开的 AB+ 节点数。预算耗尽时禁止使用半成品结果。
#ifndef ROLLOUT_DC_AB_NODE_BUDGET
#define ROLLOUT_DC_AB_NODE_BUDGET 512
#endif
// 专用求解器单次调用的转置表上限；第一阶段保持局部 TT，不跨 Rollout 共享。
#ifndef ROLLOUT_DC_AB_TT_LIMIT
#define ROLLOUT_DC_AB_TT_LIMIT 32768
#endif
// -------------------- V6.4.8 Rollout 一般无安全边 AB+ --------------------
// Allcock Oracle 失败后，只在 quiet-safe==0 的受控残局尝试完整状态价值求解。
// 可单独关闭恢复 V6.4.7，便于与第一阶段 DCAB1 做单变量 A/B 测试。
#ifndef ENABLE_ROLLOUT_NO_SAFE_AB
#define ENABLE_ROLLOUT_NO_SAFE_AB 1
#endif
// 普通受控残局的节点预算；预算耗尽时禁止使用半成品结果。
#ifndef ROLLOUT_NO_SAFE_AB_NODE_BUDGET
#define ROLLOUT_NO_SAFE_AB_NODE_BUDGET 768
#endif
// 更深残局提高一次尝试预算；仅在剩余盒数或未画边数很小时启用。
#ifndef ROLLOUT_NO_SAFE_AB_DEEP_NODE_BUDGET
#define ROLLOUT_NO_SAFE_AB_DEEP_NODE_BUDGET 2048
#endif
// 单次一般 no-safe AB+ 的局部转置表上限，第二阶段暂不跨 Rollout 共享。
#ifndef ROLLOUT_NO_SAFE_AB_TT_LIMIT
#define ROLLOUT_NO_SAFE_AB_TT_LIMIT 65536
#endif
// 保守复杂度门控：两个条件必须同时满足，避免前中盘大量失败尝试。
#ifndef ROLLOUT_NO_SAFE_AB_MAX_REMAINING_BOXES
#define ROLLOUT_NO_SAFE_AB_MAX_REMAINING_BOXES 14
#endif
#ifndef ROLLOUT_NO_SAFE_AB_MAX_FREE_EDGES
#define ROLLOUT_NO_SAFE_AB_MAX_FREE_EDGES 22
#endif
// 达到任一深残局阈值后使用 DEEP_NODE_BUDGET。
#ifndef ROLLOUT_NO_SAFE_AB_DEEP_REMAINING_BOXES
#define ROLLOUT_NO_SAFE_AB_DEEP_REMAINING_BOXES 8
#endif
#ifndef ROLLOUT_NO_SAFE_AB_DEEP_FREE_EDGES
#define ROLLOUT_NO_SAFE_AB_DEEP_FREE_EDGES 14
#endif
// 严格 double-cross 已有“Allcock -> 两分支 DCAB1 -> 概率回退”专门流程；
// 默认跳过一般 AB+，避免同一状态先做完整 AB+、失败后又做 DCAB1 的双重开销。
#ifndef ROLLOUT_NO_SAFE_AB_SKIP_DOUBLE_CROSS
#define ROLLOUT_NO_SAFE_AB_SKIP_DOUBLE_CROSS 1
#endif
// 只有一条立即得分边且不存在专用 handout 时，先让现有强制吃格宏推进并重新
// 调用 Oracle，通常比从该状态直接启动完整 AB+更便宜。多捕获入口仍允许 AB+。
#ifndef ROLLOUT_NO_SAFE_AB_SKIP_SINGLE_CAPTURE
#define ROLLOUT_NO_SAFE_AB_SKIP_SINGLE_CAPTURE 1
#endif
// 专用 AB+无法完整证明时的最终兜底。默认仍以 25% 概率留手，避免固定贪吃偏差。
#ifndef ROLLOUT_DC_SAC_PERCENT
#define ROLLOUT_DC_SAC_PERCENT 25
#endif
// 延迟候选开放阈值：低访问阶段保持 V3.4 的搜索集中度。
#ifndef DEFERRED_SAFE_OPEN_VISITS
#define DEFERRED_SAFE_OPEN_VISITS 7000
#endif
#ifndef DEFERRED_DANGER_OPEN_VISITS
#define DEFERRED_DANGER_OPEN_VISITS 22000
#endif
// 1s profile: fixed 7000/22000 thresholds are too late, so open deferred actions by local width.
#ifndef ENABLE_ADAPTIVE_DEFERRED_WIDENING
#define ENABLE_ADAPTIVE_DEFERRED_WIDENING 1
#endif
#ifndef TREE_DEFERRED_SAFE_MIN_VISITS
#define TREE_DEFERRED_SAFE_MIN_VISITS 48
#endif
#ifndef TREE_DEFERRED_DANGER_MIN_VISITS
#define TREE_DEFERRED_DANGER_MIN_VISITS 160
#endif
#ifndef ROOT_DEFERRED_SAFE_MIN_VISITS
#define ROOT_DEFERRED_SAFE_MIN_VISITS 128
#endif
#ifndef ROOT_DEFERRED_DANGER_MIN_VISITS
#define ROOT_DEFERRED_DANGER_MIN_VISITS 512
#endif
#ifndef DEFERRED_PW_C
#define DEFERRED_PW_C 1.35
#endif
#ifndef DEFERRED_PW_ALPHA
#define DEFERRED_PW_ALPHA 0.30
#endif
#ifndef TWO_CHAIN_MIN_VISITS
#define TWO_CHAIN_MIN_VISITS 12
#endif
#ifndef NORMAL_SAC_MIN_VISITS
#define NORMAL_SAC_MIN_VISITS 30
#endif
// 仅在 Bot::get_action 的根局面启用完整扩展链环理论。
#ifndef ENABLE_ROOT_ONLY_THEORY
#define ENABLE_ROOT_ONLY_THEORY 1
#endif
// 在启动根理论前执行低成本必要条件筛选。
#ifndef ENABLE_THEORY_PREFILTER
#define ENABLE_THEORY_PREFILTER 1
#endif
// -------------------- V4.3 主动构链 / 理论引导候选扩展 --------------------
#ifndef ENABLE_CHAIN_PLANNING
#define ENABLE_CHAIN_PLANNING 1
#endif
// 当前根局面用于建立/刷新大方向的补全样本数。
#ifndef ROOT_CHAIN_PLAN_BASE_SAMPLES
#define ROOT_CHAIN_PLAN_BASE_SAMPLES 48
#endif
// 每条根安全候选用于比较未来长链分布的补全样本数。
#ifndef ROOT_CHAIN_PLAN_EDGE_SAMPLES
#define ROOT_CHAIN_PLAN_EDGE_SAMPLES 8
#endif
// 1s profile: root chain planning receives a strict local wall-clock slice.
#ifndef ROOT_CHAIN_PLAN_MAX_SECONDS
#define ROOT_CHAIN_PLAN_MAX_SECONDS 0.045
#endif
#ifndef ROOT_CHAIN_PLAN_NEAR_MAX_SECONDS
#define ROOT_CHAIN_PLAN_NEAR_MAX_SECONDS 0.015
#endif
// Rollout 在有普通安全边时，从形状评分前 K 条中抽样。
#ifndef ROLLOUT_SHAPE_TOPK
#define ROLLOUT_SHAPE_TOPK 3
#endif
#ifndef ROLLOUT_SHAPE_PICK_PERCENT
#define ROLLOUT_SHAPE_PICK_PERCENT 72
#endif
// -------------------- V6.4.3 Rollout 尾部小预算安全阶段 Minimax --------------------
#ifndef ENABLE_ROLLOUT_SAFE_MINIMAX
#define ENABLE_ROLLOUT_SAFE_MINIMAX 1
#endif
// V7.2：将同一候选集合、同一叶评价的小 Minimax 等价改写为 Alpha-Beta。
// 关闭后严格恢复 V7.1 的普通记忆化 Minimax，便于单变量 A/B 测试。
#ifndef ENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA
#define ENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA 1
#endif
// 仅在 quiet-safe 边数量处于 [1, MAX] 时尝试。默认 5 对应至多约 2^5 个安全子集。
#ifndef ROLLOUT_SAFE_MINIMAX_MAX_QUIET
#define ROLLOUT_SAFE_MINIMAX_MAX_QUIET 5
#endif
// 高频 Rollout 内的防御预算。搜索未完整完成时禁止使用半成品结果。
#ifndef ROLLOUT_SAFE_MINIMAX_NODE_BUDGET
#define ROLLOUT_SAFE_MINIMAX_NODE_BUDGET 128
#endif
// 无法由严格链环理论评价的叶节点，执行多少次禁用重入的尾部 Rollout。
#ifndef ROLLOUT_SAFE_MINIMAX_LEAF_SAMPLES
#define ROLLOUT_SAFE_MINIMAX_LEAF_SAMPLES 1
#endif
// 胜率是第一目标；最终格差只作为同类胜率下的次级信号。
#ifndef ROLLOUT_SAFE_MINIMAX_WIN_WEIGHT
#define ROLLOUT_SAFE_MINIMAX_WIN_WEIGHT 12.0
#endif
#ifndef ROLLOUT_SAFE_MINIMAX_MARGIN_WEIGHT
#define ROLLOUT_SAFE_MINIMAX_MARGIN_WEIGHT 0.20
#endif
// -------------------- V7.1 小 Minimax 战略牺牲挑战者 --------------------
// 只在小 Minimax 已完整给出最佳安全边后尝试；关闭即可严格恢复 V6.4.8。
#ifndef ENABLE_SAFE_MINIMAX_CHALLENGER
#define ENABLE_SAFE_MINIMAX_CHALLENGER 1
#endif
// 第一阶段仅覆盖安全边即将耗尽的局面，避免高频前中盘额外搜索。
#ifndef SAFE_MINIMAX_CHALLENGER_MAX_QUIET
#define SAFE_MINIMAX_CHALLENGER_MAX_QUIET 3
#endif
// 非理论精确候选最多允许预计送出这么多格；理论一步可解候选不受该阈值限制。
#ifndef SAFE_MINIMAX_CHALLENGER_MAX_FORCED_GAIN
#define SAFE_MINIMAX_CHALLENGER_MAX_FORCED_GAIN 4
#endif
// “最佳安全边 vs 一条 challenger”两个根分支合计节点预算。
#ifndef SAFE_MINIMAX_CHALLENGER_AB_NODE_BUDGET
#define SAFE_MINIMAX_CHALLENGER_AB_NODE_BUDGET 768
#endif
// 单次挑战比较使用局部 TT；第一阶段不跨 Rollout 共享，便于单变量 A/B 测试。
#ifndef SAFE_MINIMAX_CHALLENGER_AB_TT_LIMIT
#define SAFE_MINIMAX_CHALLENGER_AB_TT_LIMIT 65536
#endif
// -------------------- V6.4.4-FC1 Rollout 全局已证明免费捕获压缩 --------------------
#ifndef ENABLE_ROLLOUT_FORCED_PREFIX
#define ENABLE_ROLLOUT_FORCED_PREFIX 1
#endif
// FC1 默认在所有局面检查。设为 1 可恢复 FC0 的“无 quiet-safe 才检查”保守门槛。
#ifndef ROLLOUT_FORCED_PREFIX_REQUIRE_NO_QUIET
#define ROLLOUT_FORCED_PREFIX_REQUIRE_NO_QUIET 0
#endif
// 单次 Rollout 顶部最多压缩的吃格数；每步都重新检查，默认上限仅作防御。
#ifndef ROLLOUT_FORCED_PREFIX_MAX_CAPTURES
#define ROLLOUT_FORCED_PREFIX_MAX_CAPTURES 20
#endif
// 只压缩 gain=1 的组件端点捕获；同时完成两格的边保留给 Oracle / 原逻辑。
#ifndef ROLLOUT_FORCED_PREFIX_SINGLE_BOX_ONLY
#define ROLLOUT_FORCED_PREFIX_SINGLE_BOX_ONLY 1
#endif
// 长链/构形理论只负责推荐与搜索预算分配，不进入 UCB 数值。
#ifndef THEORY_RECOMMENDED_ROOT_LIMIT
#define THEORY_RECOMMENDED_ROOT_LIMIT 8
#endif
#ifndef THEORY_RECOMMENDED_TREE_LIMIT
#define THEORY_RECOMMENDED_TREE_LIMIT 5
#endif
// 根节点推荐候选获得更多真实预热样本；普通候选仍至少争取一个样本。
#ifndef RECOMMENDED_ROOT_WARMUP_SAMPLES
#define RECOMMENDED_ROOT_WARMUP_SAMPLES 6
#endif
#ifndef RECOMMENDED_ROOT_EARLY_SAMPLES
#define RECOMMENDED_ROOT_EARLY_SAMPLES 3
#endif
#ifndef NORMAL_ROOT_WARMUP_SAMPLES
#define NORMAL_ROOT_WARMUP_SAMPLES 1
#endif
// 初次偏离传统长链奇偶方向、以及后续改变已锁定方向的滞后阈值。
#ifndef CHAIN_PLAN_INITIAL_OVERRIDE_MARGIN
#define CHAIN_PLAN_INITIAL_OVERRIDE_MARGIN 1.40
#endif
#ifndef CHAIN_PLAN_SWITCH_MARGIN
#define CHAIN_PLAN_SWITCH_MARGIN 1.00
#endif
#ifndef CHAIN_PLAN_SWITCH_PROB
#define CHAIN_PLAN_SWITCH_PROB 0.75
#endif
#ifndef CHAIN_PLAN_MIN_VALID_RATIO
#define CHAIN_PLAN_MIN_VALID_RATIO 0.35
#endif
// -------------------- V4.3 最后安全阶段对抗预测 --------------------
#ifndef ENABLE_SAFE_PHASE_FORECAST
#define ENABLE_SAFE_PHASE_FORECAST 1
#endif
// 仅在普通安全边不超过该值时做完整安全阶段 minimax；状态数近似为 2^Q。
#ifndef SAFE_PHASE_FORECAST_MAX_QUIET
#define SAFE_PHASE_FORECAST_MAX_QUIET 7
#endif
// 无法严格桥接到 A±v(G) 的叶节点，使用若干次理论增强 rollout 降低噪声。
#ifndef SAFE_PHASE_LEAF_ROLLOUTS
#define SAFE_PHASE_LEAF_ROLLOUTS 8
#endif
#ifndef SAFE_PHASE_NODE_BUDGET
#define SAFE_PHASE_NODE_BUDGET 4096
#endif
// SafePhase has both node and wall-clock budgets in the 1s profile.
#ifndef SAFE_PHASE_MAX_SECONDS
#define SAFE_PHASE_MAX_SECONDS 0.045
#endif
#ifndef SAFE_PHASE_RESERVE_SECONDS
#define SAFE_PHASE_RESERVE_SECONDS 0.055
#endif
// 近残局根候选至少获得的真实样本数；只在时间允许时执行。
#ifndef SAFE_PHASE_ROOT_WARMUP_SAMPLES
#define SAFE_PHASE_ROOT_WARMUP_SAMPLES 4
#endif
// MCTS 胜率接近时，允许近残局对抗预测参与最终比较。
#ifndef SAFE_PHASE_MCTS_CLOSE_EPS
#define SAFE_PHASE_MCTS_CLOSE_EPS 0.035
#endif
#ifndef SAFE_PHASE_FORECAST_WIN_EPS
#define SAFE_PHASE_FORECAST_WIN_EPS 0.08
#endif
#ifndef SAFE_PHASE_FORECAST_MARGIN_EPS
#define SAFE_PHASE_FORECAST_MARGIN_EPS 0.50
#endif
// 至多两条普通安全边且结构接近链环时，允许 ExactSolver 提前介入。
#ifndef EXACT_NEAR_SAFE_LIMIT
#define EXACT_NEAR_SAFE_LIMIT 2
#endif
#ifndef EXACT_NEAR_SAFE_CAP_SECONDS
#define EXACT_NEAR_SAFE_CAP_SECONDS 8.0
#endif

// -------------------- V7.2.2 / K2 普通 ExactSolver TT 强化 --------------------
// 关闭后严格恢复 K1 的 unordered_map<DFSKey,int> + “仅未剪枝节点入表”实现。
#ifndef ENABLE_K2_EXACT_TT
#define ENABLE_K2_EXACT_TT 1
#endif
// 仅调试输出，不影响比赛版。
#ifndef ENABLE_K2_EXACT_DEBUG
#define ENABLE_K2_EXACT_DEBUG SAU_DEBUG_STDERR
#endif
// 普通 ExactSolver 的 K2 bound TT 上限；满表后继续正确搜索，只停止登记新状态。
#ifndef K2_EXACT_TT_LIMIT
#define K2_EXACT_TT_LIMIT 1048576
#endif

// -------------------- Botzone 26/28 边分层精确求解配置 --------------------
// “步数”按已经画出的边数统计，即 popcount(board.used)。
#ifndef ENABLE_LATE_EXACT_SOLVER
#define ENABLE_LATE_EXACT_SOLVER 1
#endif
#ifndef LATE_EXACT_START_EDGES
#define LATE_EXACT_START_EDGES 28
#endif
// Botzone 1s profile: full LateExact starts only at used>=28.
// The solver gets at most 0.50s and must leave a substantial MCTS fallback window.
#ifndef LATE_EXACT_MAX_SECONDS
#define LATE_EXACT_MAX_SECONDS 0.50
#endif
#ifndef LATE_EXACT_TT_LIMIT
#define LATE_EXACT_TT_LIMIT 600000
#endif
// 仅在本步总预算不足时生效，为回退决策和平台通信保留极少时间。
#ifndef LATE_EXACT_FALLBACK_RESERVE_SECONDS
#define LATE_EXACT_FALLBACK_RESERVE_SECONDS 0.30
#endif

#ifdef FAST_TEST
const double LIM1=0.02,LIM2=0.02;
#else
// 禁用时间管理时使用的回退时限。
const double LIM1=8.0,LIM2=16.0;
#endif
int dx[4]={-1,0,1,0};
int dy[4]={0,-1,0,1};
int id[11][11],ex[60],ey[60],ecnt,legacyExactId[60];
int bx[25],by[25],boxEdge[25][4],boxNbr[25][4];
int edgeBox[60][2],edgeBoxCnt[60];
unsigned long long boxMask[25];
const unsigned long long BOARD_FULL_MASK=(1ull<<60)-1;
#ifdef BENCH_SEED
mt19937 rng((unsigned)BENCH_SEED);
#else
mt19937 rng((unsigned)chrono::steady_clock::now().time_since_epoch().count());
#endif

bool inside(int x,int y){return 0<=x&&x<11&&0<=y&&y<11;}
int rnd(int l,int r){return uniform_int_distribution<int>(l,r)(rng);} 
int box_id(int x,int y){return ((x-1)/2)*5+(y-1)/2;}

struct Vec4{
    int a[4],n;
    Vec4(){n=0;}
    void push(int x){a[n++]=x;}
    int size()const{return n;}
    int operator[](int i)const{return a[i];}
    int* begin(){return a;}
    int* end(){return a+n;}
    const int* begin()const{return a;}
    const int* end()const{return a+n;}
};

void init_map(){
    memset(id,-1,sizeof id);ecnt=0;
    for(int x=0;x<11;x++){
        for(int y=((x&1)^1);y<11;y+=2){
            id[x][y]=ecnt;ex[ecnt]=x;ey[ecnt]=y;ecnt++;
        }
    }
    // Incrementally maintain the exact-solver mask in Board::do_action.
    for(int e=0;e<ecnt;e++){
        int x=ex[e],y=ey[e];
        if((y&1)==0) legacyExactId[e]=(y/2)*5+(x-1)/2;
        else legacyExactId[e]=30+(x/2)*5+(y-1)/2;
    }
    memset(edgeBox,-1,sizeof edgeBox);
    memset(edgeBoxCnt,0,sizeof edgeBoxCnt);
    memset(boxMask,0,sizeof boxMask);
    for(int r=0;r<5;r++) for(int c=0;c<5;c++){
        int b=r*5+c;
        bx[b]=2*r+1;by[b]=2*c+1;
        for(int k=0;k<4;k++){
            int nx=bx[b]+dx[k],ny=by[b]+dy[k];
            int e=id[nx][ny];
            boxEdge[b][k]=e;
            boxMask[b]|=1ull<<e;
            int xx=bx[b]+2*dx[k],yy=by[b]+2*dy[k];
            boxNbr[b][k]=(inside(xx,yy)&&((xx&1)&&(yy&1)))?box_id(xx,yy):NIL;
            int &cnt=edgeBoxCnt[e];
            if(cnt<2) edgeBox[e][cnt++]=b;
        }
    }
}

struct Board{
    unsigned long long used,exact_used;
    unsigned long long good_mask,bad_mask;
    unsigned int own[2];
    int score[2];
    int predict_edge;
    Board(){
        used=exact_used=good_mask=bad_mask=0;
        own[0]=own[1]=0;score[0]=score[1]=0;predict_edge=NIL;
    }
    unsigned long long free_mask()const{return BOARD_FULL_MASK^used;}
    bool edge_used(int e)const{return (used>>e)&1ull;}
    bool box_owned(int b)const{return ((own[0]|own[1])>>b)&1u;}
    int count_box_id(int b)const{return __builtin_popcountll(used&boxMask[b]);}
    Vec4 get_free_id(int b)const{
        Vec4 edges;
        for(int k=0;k<4;k++){
            int e=boxEdge[b][k];
            if(!edge_used(e)) edges.push(e);
        }
        return edges;
    }
    int get_free1_id(int b)const{
        for(int k=0;k<4;k++){
            int e=boxEdge[b][k];
            if(!edge_used(e)) return e;
        }
        return NIL;
    }
    void refresh_edge_state(int e){
        unsigned long long bit=1ull<<e;
        if(edge_used(e)){good_mask&=~bit;bad_mask&=~bit;return;}
        bool good=false,bad=false;
        for(int i=0;i<edgeBoxCnt[e];i++){
            int b=edgeBox[e][i];
            if(b==NIL||box_owned(b)) continue;
            int c=count_box_id(b);
            good|=(c==3);
            bad|=(c==2);
        }
        if(good) good_mask|=bit;else good_mask&=~bit;
        if(bad) bad_mask|=bit;else bad_mask&=~bit;
    }
    void refresh_around_edge(int e){
        unsigned long long touch=1ull<<e;
        for(int i=0;i<edgeBoxCnt[e];i++){
            int b=edgeBox[e][i];
            if(b==NIL) continue;
            for(int k=0;k<4;k++) touch|=1ull<<boxEdge[b][k];
        }
        while(touch){
            int x=__builtin_ctzll(touch);touch&=touch-1;
            refresh_edge_state(x);
        }
    }
    int do_action(int player,int e){
        if(e==NIL) return player^1;
        used|=1ull<<e;
        exact_used|=1ull<<legacyExactId[e];
        bool scored=false;
        for(int i=0;i<edgeBoxCnt[e];i++){
            int b=edgeBox[e][i];
            if(b!=NIL&&!box_owned(b)&&count_box_id(b)==4){
                own[player]|=1u<<b;
                score[player]++;
                scored=true;
            }
        }
        refresh_around_edge(e);
        return player^1^scored;
    }
    void undo_action(int player,int e){
        if(e==NIL) return;
        used&=~(1ull<<e);
        exact_used&=~(1ull<<legacyExactId[e]);
        for(int i=0;i<edgeBoxCnt[e];i++){
            int b=edgeBox[e][i];
            if(b!=NIL&&count_box_id(b)<4&&((own[player]>>b)&1u)){
                own[player]&=~(1u<<b);
                score[player]--;
            }
        }
        refresh_around_edge(e);
    }
    bool is_end()const{return score[0]+score[1]==25;}
    bool good_edge_check(int e)const{return (good_mask>>e)&1ull;}
    bool bad_edge_check(int e)const{return (bad_mask>>e)&1ull;}
    int gain_edge(int e)const{
        int res=0;
        for(int i=0;i<edgeBoxCnt[e];i++){
            int b=edgeBox[e][i];
            if(b!=NIL&&!box_owned(b)&&count_box_id(b)==3) res++;
        }
        return res;
    }
    int best_good_edge()const{
        unsigned long long x=good_mask&free_mask();
        int res=NIL,best=0;
        while(x){
            int e=__builtin_ctzll(x);x&=x-1;
            int g=gain_edge(e);
            if(g>best){best=g;res=e;}
        }
        return res;
    }
    int good_edge()const{return best_good_edge();}
    int first_good_edge()const{return best_good_edge();}
    int not_bad_edge()const{
        unsigned long long x=free_mask()&~bad_mask;
        int res=NIL,cnt=0;
        while(x){
            int e=__builtin_ctzll(x);x&=x-1;
            cnt++;if(rnd(1,cnt)==1) res=e;
        }
        return res;
    }
    int random_edge()const{
        unsigned long long x=free_mask();
        int res=NIL,cnt=0;
        while(x){
            int e=__builtin_ctzll(x);x&=x-1;
            cnt++;if(rnd(1,cnt)==1) res=e;
        }
        return res;
    }
    bool is_final()const{return (free_mask()&~bad_mask)==0;}
    int get_winner()const{
        if(score[0]>=13) return 0;
        if(score[1]>=13) return 1;
        return -1;
    }
};


// ====================== V6.4.2 根局面 D4 严格对称工具 ======================
// 使用主棋盘 legacy 边编号。所有映射在 init_map() 完成后惰性初始化。
static int g_root_sym_edge[8][60];
static int g_root_sym_inv_edge[8][60];
#if ENABLE_K2_EXACT_TT
static unsigned long long g_root_sym_byte_mask[8][8][256];
#endif
static int g_root_sym_box[8][25];
static bool g_root_sym_ready=false;
static bool g_root_sym_maps_valid=false;

inline void root_sym_transform_coord(int sym,int &x,int &y){
    int k=sym&3;
    if(sym>=4) y=10-y;
    while(k--){
        int nx=y,ny=10-x;
        x=nx;y=ny;
    }
}

void ensure_root_symmetry_maps(){
    if(g_root_sym_ready) return;
    g_root_sym_ready=true;
    g_root_sym_maps_valid=(ecnt==60);

    for(int sym=0;sym<8;sym++){
        bool seen_edge[60]={0};
        bool seen_box[25]={0};
        for(int e=0;e<60;e++) g_root_sym_inv_edge[sym][e]=e;
        for(int e=0;e<60;e++){
            int x=ex[e],y=ey[e];
            root_sym_transform_coord(sym,x,y);
            int to=(inside(x,y)?id[x][y]:NIL);
            if(to<0||to>=60||seen_edge[to]){
                g_root_sym_maps_valid=false;
                to=e;
            }
            g_root_sym_edge[sym][e]=to;
            if(0<=to&&to<60){
                seen_edge[to]=true;
                g_root_sym_inv_edge[sym][to]=e;
            }
        }
        for(int b=0;b<25;b++){
            int x=bx[b],y=by[b];
            root_sym_transform_coord(sym,x,y);
            int to=((x&1)&&(y&1)&&inside(x,y))?box_id(x,y):NIL;
            if(to<0||to>=25||seen_box[to]){
                g_root_sym_maps_valid=false;
                to=b;
            }
            g_root_sym_box[sym][b]=to;
            if(0<=to&&to<25) seen_box[to]=true;
        }
        for(int e=0;e<60;e++) if(!seen_edge[e]) g_root_sym_maps_valid=false;
        for(int b=0;b<25;b++) if(!seen_box[b]) g_root_sym_maps_valid=false;
    }
#if ENABLE_K2_EXACT_TT
    if(g_root_sym_maps_valid){
        for(int sym=0;sym<8;sym++) for(int chunk=0;chunk<8;chunk++) for(int v=0;v<256;v++){
            unsigned long long mask=0;
            for(int bit=0;bit<8;bit++) if((v>>bit)&1){
                int e=chunk*8+bit;
                if(e<60) mask|=1ull<<g_root_sym_edge[sym][e];
            }
            g_root_sym_byte_mask[sym][chunk][v]=mask;
        }
    }
#endif
}

struct RootSymStateKey{
    unsigned long long used=0;
    unsigned int own0=0,own1=0;
    unsigned char score0=0,score1=0,player=0;
};

inline bool root_sym_key_equal(const RootSymStateKey &a,const RootSymStateKey &b){
    return a.used==b.used&&a.own0==b.own0&&a.own1==b.own1&&
           a.score0==b.score0&&a.score1==b.score1&&a.player==b.player;
}

RootSymStateKey root_sym_state_key(const Board &b,int player,int sym){
    RootSymStateKey key;
    unsigned long long x=b.used;
    while(x){
        int e=__builtin_ctzll(x);
        x&=x-1;
        int to=g_root_sym_edge[sym][e];
        if(0<=to&&to<60) key.used|=1ull<<to;
    }
    unsigned int o0=b.own[0];
    while(o0){
        int box=__builtin_ctz(o0);
        o0&=o0-1;
        int to=g_root_sym_box[sym][box];
        if(0<=to&&to<25) key.own0|=1u<<to;
    }
    unsigned int o1=b.own[1];
    while(o1){
        int box=__builtin_ctz(o1);
        o1&=o1-1;
        int to=g_root_sym_box[sym][box];
        if(0<=to&&to<25) key.own1|=1u<<to;
    }
    key.score0=(unsigned char)clamp(b.score[0],0,25);
    key.score1=(unsigned char)clamp(b.score[1],0,25);
    key.player=(unsigned char)(player&1);
    return key;
}

inline RootSymStateKey root_sym_identity_key(const Board &b,int player){
    RootSymStateKey key;
    key.used=b.used;
    key.own0=b.own[0];
    key.own1=b.own[1];
    key.score0=(unsigned char)clamp(b.score[0],0,25);
    key.score1=(unsigned char)clamp(b.score[1],0,25);
    key.player=(unsigned char)(player&1);
    return key;
}

vector<int> root_symmetry_stabilizer_exact(const Board &b,int player){
    ensure_root_symmetry_maps();
    vector<int> stabilizer;
    if(!g_root_sym_maps_valid) return stabilizer;
    RootSymStateKey base=root_sym_identity_key(b,player);
    for(int sym=0;sym<8;sym++){
        if(root_sym_key_equal(root_sym_state_key(b,player,sym),base))
            stabilizer.push_back(sym);
    }
    return stabilizer;
}

// K1 语义下的未来状态键：历史 own 的空间分布不影响剩余游戏，只保留 used/score/player。
struct RootSymFutureKey{
    unsigned long long used=0;
    unsigned char score0=0,score1=0,player=0;
};

inline bool root_sym_future_key_equal(const RootSymFutureKey &a,const RootSymFutureKey &b){
    return a.used==b.used&&a.score0==b.score0&&a.score1==b.score1&&a.player==b.player;
}

RootSymFutureKey root_sym_future_state_key(const Board &b,int player,int sym){
    RootSymFutureKey key;
    unsigned long long x=b.used;
    while(x){
        int e=__builtin_ctzll(x);
        x&=x-1;
        int to=g_root_sym_edge[sym][e];
        if(0<=to&&to<60) key.used|=1ull<<to;
    }
    key.score0=(unsigned char)clamp(b.score[0],0,25);
    key.score1=(unsigned char)clamp(b.score[1],0,25);
    key.player=(unsigned char)(player&1);
    return key;
}

inline RootSymFutureKey root_sym_future_identity_key(const Board &b,int player){
    RootSymFutureKey key;
    key.used=b.used;
    key.score0=(unsigned char)clamp(b.score[0],0,25);
    key.score1=(unsigned char)clamp(b.score[1],0,25);
    key.player=(unsigned char)(player&1);
    return key;
}

vector<int> root_symmetry_stabilizer_future(const Board &b,int player){
    ensure_root_symmetry_maps();
    vector<int> stabilizer;
    if(!g_root_sym_maps_valid) return stabilizer;
    RootSymFutureKey base=root_sym_future_identity_key(b,player);
    for(int sym=0;sym<8;sym++){
        if(root_sym_future_key_equal(root_sym_future_state_key(b,player,sym),base))
            stabilizer.push_back(sym);
    }
    return stabilizer;
}

inline bool root_sym_future_key_less(const RootSymFutureKey &a,const RootSymFutureKey &b){
    if(a.used!=b.used) return a.used<b.used;
    if(a.score0!=b.score0) return a.score0<b.score0;
    if(a.score1!=b.score1) return a.score1<b.score1;
    return a.player<b.player;
}

RootSymFutureKey root_symmetry_successor_canonical_key(const Board &parent,int player,int e){
    Board child=parent;
    int next=child.do_action(player,e);
    RootSymFutureKey best;
    bool have=false;
    for(int sym=0;sym<8;sym++){
        RootSymFutureKey key=root_sym_future_state_key(child,next,sym);
        if(!have||root_sym_future_key_less(key,best)){best=key;have=true;}
    }
    return best;
}

inline bool root_symmetry_successors_canonical_equivalent(
    const Board &parent,int player,int a,int b){
    if(a==b) return true;
    if(a<0||a>=ecnt||b<0||b>=ecnt||parent.edge_used(a)||parent.edge_used(b)) return false;
    return root_sym_future_key_equal(
        root_symmetry_successor_canonical_key(parent,player,a),
        root_symmetry_successor_canonical_key(parent,player,b));
}

vector<int> root_symmetry_stabilizer(const Board &b,int player){
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
    return root_symmetry_stabilizer_future(b,player);
#else
    return root_symmetry_stabilizer_exact(b,player);
#endif
}

inline bool root_symmetry_quiet_safe(const Board &b,int e){
    return e>=0&&e<ecnt&&!b.edge_used(e)&&
           !b.good_edge_check(e)&&!b.bad_edge_check(e);
}

// V7.3.1 fallback：完整 own 空间分布也必须对称。
bool root_symmetry_actions_equivalent_exact(const Board &parent,int player,int from,int to,
                                            const vector<int> &stabilizer){
    if(from==to) return true;
    if(from<0||from>=ecnt||to<0||to>=ecnt) return false;
    if(parent.edge_used(from)||parent.edge_used(to)) return false;
#if ROOT_SYMMETRY_QUIET_SAFE_ONLY
    if(!root_symmetry_quiet_safe(parent,from)||!root_symmetry_quiet_safe(parent,to))
        return false;
#endif
    Board child_from=parent,child_to=parent;
    int next_from=child_from.do_action(player,from);
    int next_to=child_to.do_action(player,to);
    if(next_from!=next_to) return false;
    RootSymStateKey target=root_sym_identity_key(child_to,next_to);
    for(int sym:stabilizer){
        if(g_root_sym_edge[sym][from]!=to) continue;
        if(root_sym_key_equal(root_sym_state_key(child_from,next_from,sym),target))
            return true;
    }
    return false;
}

// V7.3.2 强校验：对称必须保持父 future-key，并把 from 映到 to；走子后的
// (used,score0,score1,next_player) 也必须严格互为 D4 映像。由此允许历史 own 位置不同。
bool root_symmetry_actions_equivalent_future(const Board &parent,int player,int from,int to,
                                             const vector<int> &stabilizer){
    if(from==to) return true;
    if(from<0||from>=ecnt||to<0||to>=ecnt) return false;
    if(parent.edge_used(from)||parent.edge_used(to)) return false;
    Board child_from=parent,child_to=parent;
    int next_from=child_from.do_action(player,from);
    int next_to=child_to.do_action(player,to);
    if(next_from!=next_to) return false;
    RootSymFutureKey target=root_sym_future_identity_key(child_to,next_to);
    for(int sym:stabilizer){
        if(g_root_sym_edge[sym][from]!=to) continue;
        if(root_sym_future_key_equal(root_sym_future_state_key(child_from,next_from,sym),target))
            return true;
    }
    return false;
}

bool root_symmetry_actions_equivalent(const Board &parent,int player,int from,int to,
                                      const vector<int> &stabilizer){
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
    return root_symmetry_actions_equivalent_future(parent,player,from,to,stabilizer);
#else
    return root_symmetry_actions_equivalent_exact(parent,player,from,to,stabilizer);
#endif
}


// ====================== LateExact Alpha-Beta 精确求解器 ======================
// 本模块移植自 dots_boxes_alpha_beta_solver_extended，独立使用标准 5x5 边编号。
// SAU Board 的 legacy edge id 只在入口和出口转换，避免改动原 MCTS 数据结构。
namespace LateExact{
using ull=unsigned long long;

// V5.4.2a stable：整个 Bot::get_action 共用一个墙钟 deadline。
// Theory verifier / Rollout / MCTS 深层路径都可查询，避免内部子搜索穿透单手上限。
static bool external_deadline_active=false;
static chrono::steady_clock::time_point external_deadline;

void set_external_deadline(chrono::steady_clock::time_point tp){
    external_deadline=tp;
    external_deadline_active=true;
}
void clear_external_deadline(){external_deadline_active=false;}
bool external_time_up(){
    return national_cancelled()||(external_deadline_active&&chrono::steady_clock::now()>=external_deadline);
}
int external_remaining_ms(){
    if(!external_deadline_active) return 0;
    auto d=chrono::duration_cast<chrono::milliseconds>(external_deadline-chrono::steady_clock::now()).count();
    if(d<=0) return 0;
    return (int)min<long long>(d,INT_MAX);
}

const int BOX_N=5;
const int DOT_N=6;
const int BOX_CNT=25;
const int EDGE_CNT=60;
const int INF=40;

int boxEdge[BOX_CNT][4],boxNbr[BOX_CNT][4];
int edgeBox[EDGE_CNT][2],edgeBoxCnt[EDGE_CNT];
ull boxMask[BOX_CNT],FULL_MASK;
int symEdge[8][EDGE_CNT],invSymEdge[8][EDGE_CNT];
#if ENABLE_K2_EXACT_TT
ull symChunk[8][6][1024];
#endif
int legacyToExact[EDGE_CNT],exactToLegacy[EDGE_CNT];
bool edgeMapReady=false;

int hid(int r,int c){return r*5+c;}
int vid(int c,int r){return 30+c*5+r;}




void transform_point(int s,int &x,int &y){
    int k=s&3;
    if(s>=4) y=DOT_N-1-y;
    while(k--){
        int nx=y,ny=DOT_N-1-x;
        x=nx;y=ny;
    }
}

int edge_from_points(int x1,int y1,int x2,int y2){
    if(x1==x2) return hid(x1,min(y1,y2));
    return vid(y1,min(x1,x2));
}

void init_all(){
    FULL_MASK=(1ull<<60)-1;
    memset(edgeBox,-1,sizeof(edgeBox));
    memset(edgeBoxCnt,0,sizeof(edgeBoxCnt));
    memset(boxMask,0,sizeof(boxMask));
    int dr[4]={-1,1,0,0};
    int dc[4]={0,0,-1,1};
    for(int r=0;r<5;r++) for(int c=0;c<5;c++){
        int b=r*5+c;
        boxEdge[b][0]=hid(r,c);
        boxEdge[b][1]=hid(r+1,c);
        boxEdge[b][2]=vid(c,r);
        boxEdge[b][3]=vid(c+1,r);
        for(int k=0;k<4;k++){
            int e=boxEdge[b][k];
            boxMask[b]|=1ull<<e;
            int nr=r+dr[k],nc=c+dc[k];
            boxNbr[b][k]=(0<=nr&&nr<5&&0<=nc&&nc<5)?nr*5+nc:-1;
            edgeBox[e][edgeBoxCnt[e]++]=b;
        }
    }
    for(int e=0;e<60;e++){
        int x1,y1,x2,y2;
        if(e<30){
            int r=e/5,c=e%5;
            x1=r;y1=c;x2=r;y2=c+1;
        }else{
            int t=e-30,c=t/5,r=t%5;
            x1=r;y1=c;x2=r+1;y2=c;
        }
        for(int s=0;s<8;s++){
            int a=x1,b=y1,c=x2,d=y2;
            transform_point(s,a,b);
            transform_point(s,c,d);
            symEdge[s][e]=edge_from_points(a,b,c,d);
        }
    }
    for(int s=0;s<8;s++) for(int e=0;e<60;e++) invSymEdge[s][symEdge[s][e]]=e;
#if ENABLE_K2_EXACT_TT
    // 10-bit chunk D4 lookup: 6 ORs per symmetry, no per-node bit walk.
    memset(symChunk,0,sizeof(symChunk));
    for(int ss=0;ss<8;ss++) for(int ch=0;ch<6;ch++) for(int mask=1;mask<1024;mask++){
        int lb=__builtin_ctz(mask);
        int pm=mask&(mask-1);
        int e=ch*10+lb;
        symChunk[ss][ch][mask]=symChunk[ss][ch][pm]|(1ull<<symEdge[ss][e]);
    }
#endif
}

bool box_done(ull used,int b){return (used&boxMask[b])==boxMask[b];}
int box_drawn(ull used,int b){return __builtin_popcountll(used&boxMask[b]);}

int completed_boxes(ull used){
    int res=0;
    for(int b=0;b<25;b++) res+=box_done(used,b);
    return res;
}

int gain_edge(ull used,int e){
    if((used>>e)&1ull) return 0;
    int res=0;
    for(int i=0;i<edgeBoxCnt[e];i++){
        int b=edgeBox[e][i];
        if(b!=-1&&box_drawn(used,b)==3) res++;
    }
    return res;
}

int danger_edge(ull used,int e){
    int res=0;
    for(int i=0;i<edgeBoxCnt[e];i++){
        int b=edgeBox[e][i];
        if(b!=-1&&!box_done(used,b)&&box_drawn(used,b)==2) res++;
    }
    return res;
}

// 已打开的1链：某个未完成格只差一条棋盘边界边。
// 立即拿下该格严格占优，可在任何局面中作为精确强制着处理。
int forced_open_one_edge(ull used){
    for(int b=0;b<25;b++) if(!box_done(used,b)&&4-box_drawn(used,b)==1){
        for(int k=0;k<4;k++){
            int e=boxEdge[b][k];
            if(!((used>>e)&1ull)&&edgeBoxCnt[e]==1) return e;
        }
    }
    return -1;
}

int center_dis(int e){
    if(e<30){
        int r=e/5,c=e%5;
        return abs(2*r-5)+abs(2*c+1-5);
    }
    e-=30;
    int c=e/5,r=e%5;
    return abs(2*r+1-5)+abs(2*c-5);
}




struct Component{
    int loop,len,middle_edge;
    vector<int> boxes,edges;
    Component(){loop=0;len=0;middle_edge=-1;}
};

struct ComponentList{
    Component a[25];
    int n=0;
    void clear(){n=0;}
    void push_back(const Component &x){a[n++]=x;}
    int size()const{return n;}
    bool empty()const{return n==0;}
    Component* begin(){return a;}
    Component* end(){return a+n;}
    const Component* begin()const{return a;}
    const Component* end()const{return a+n;}
    Component& operator[](int i){return a[i];}
    const Component& operator[](int i)const{return a[i];}
};

bool extract_extended_loony(ull used,ComponentList &comps,bool *has_short_ptr=nullptr){
    comps.clear();
    bool has_short=false;
    bool alive[25]={0},vis[25]={0};
    int alive_cnt=0;
    for(int b=0;b<25;b++) if(!box_done(used,b)){
        alive[b]=true;alive_cnt++;
        if(4-box_drawn(used,b)!=2) return false;
    }
    if(alive_cnt==0) return false;

    for(int st=0;st<25;st++) if(alive[st]&&!vis[st]){
        Component cp;
        int q[25],head=0,tail=0;
        q[tail++]=st;vis[st]=true;
        while(head<tail){
            int b=q[head++];
            cp.boxes.push_back(b);
            for(int k=0;k<4;k++){
                int e=boxEdge[b][k],nb=boxNbr[b][k];
                if((used>>e)&1ull) continue;
                if(nb!=-1&&alive[nb]&&!vis[nb]){vis[nb]=true;q[tail++]=nb;}
            }
        }

        cp.len=(int)cp.boxes.size();
        int cnt0=0,cnt1=0,cnt2=0;
        bool edge_seen[EDGE_CNT]={0};
        bool in_comp[BOX_CNT]={0};
        for(int b:cp.boxes) in_comp[b]=true;
        for(int b:cp.boxes){
            int deg=0,boundary=0;
            for(int k=0;k<4;k++){
                int e=boxEdge[b][k],nb=boxNbr[b][k];
                if((used>>e)&1ull) continue;
                edge_seen[e]=true;
                if(nb!=-1&&alive[nb]) deg++;
                else boundary++;
            }
            if(deg==0&&boundary==2) cnt0++;
            else if(deg==1&&boundary==1) cnt1++;
            else if(deg==2&&boundary==0) cnt2++;
            else return false;
        }

        if(cp.len==1&&cnt0==1){
            cp.loop=0;has_short=true;
        }else if(cnt2==cp.len){
            if(cp.len<4||(cp.len&1)) return false;
            cp.loop=1;
        }else if(cp.len>=2&&cnt1==2&&cnt1+cnt2==cp.len){
            cp.loop=0;
            if(cp.len==2) has_short=true;
        }else return false;

        for(int e=0;e<EDGE_CNT;e++) if(edge_seen[e]) cp.edges.push_back(e);
        if(!cp.loop&&cp.len==2){
            for(int e:cp.edges){
                if(edgeBoxCnt[e]!=2) continue;
                int x=edgeBox[e][0],y=edgeBox[e][1];
                if(in_comp[x]&&in_comp[y]){cp.middle_edge=e;break;}
            }
            if(cp.middle_edge<0) return false;
        }
        comps.push_back(std::move(cp));
    }
    if(has_short_ptr) *has_short_ptr=has_short;
    return !comps.empty();
}

enum OpenEndgameType{
    OPEN_NONE=0,
    OPEN_CHAIN_1,
    OPEN_CHAIN_2_MIDDLE,
    OPEN_CHAIN_2_OUTER,
    OPEN_CHAIN_LONG,
    OPEN_LOOP_LONG
};

struct HalfChainInfo{
    int len,free1_box;
};

bool boxes_share_drawn_edge(ull used,int a,int b){
    for(int k=0;k<4;k++) if(boxNbr[a][k]==b){
        int e=boxEdge[a][k];
        return (used>>e)&1ull;
    }
    return false;
}

bool extract_open_extended_loony(ull used,int &open_type,int &open_len,
                                 ComponentList &rest,bool *has_short_ptr=nullptr){
    rest.clear();open_type=OPEN_NONE;open_len=0;
    bool has_short=false;
    bool alive[25]={0},vis[25]={0};
    int alive_cnt=0,free1_all=0;
    for(int b=0;b<25;b++) if(!box_done(used,b)){
        alive[b]=true;alive_cnt++;
        int f=4-box_drawn(used,b);
        if(f<1||f>2) return false;
        free1_all+=(f==1);
    }
    if(alive_cnt==0||free1_all==0) return false;

    int open_loop_cnt=0,open_loop_len=0;
    vector<HalfChainInfo> half;
    half.reserve(2);
    for(int st=0;st<25;st++) if(alive[st]&&!vis[st]){
        Component cp;
        int q[25],head=0,tail=0;
        q[tail++]=st;vis[st]=true;
        while(head<tail){
            int b=q[head++];cp.boxes.push_back(b);
            for(int k=0;k<4;k++){
                int e=boxEdge[b][k],nb=boxNbr[b][k];
                if((used>>e)&1ull) continue;
                if(nb!=-1&&alive[nb]&&!vis[nb]){vis[nb]=true;q[tail++]=nb;}
            }
        }
        cp.len=(int)cp.boxes.size();
        int tf1=0,boundary_sum=0,deg0=0,deg1=0,deg2=0;
        int free1_box=-1;
        bool edge_seen[EDGE_CNT]={0};
        bool in_comp[BOX_CNT]={0};
        for(int b:cp.boxes) in_comp[b]=true;
        for(int b:cp.boxes){
            int deg=0,boundary=0,freecnt=0;
            for(int k=0;k<4;k++){
                int e=boxEdge[b][k],nb=boxNbr[b][k];
                if((used>>e)&1ull) continue;
                freecnt++;edge_seen[e]=true;
                if(nb!=-1&&alive[nb]) deg++;
                else boundary++;
            }
            if(freecnt==1){tf1++;free1_box=b;}
            boundary_sum+=boundary;
            deg0+=(deg==0);deg1+=(deg==1);deg2+=(deg==2);
        }
        for(int e=0;e<EDGE_CNT;e++) if(edge_seen[e]) cp.edges.push_back(e);

        if(tf1==0){
            if(cp.len==1&&deg0==1&&boundary_sum==2){
                cp.loop=0;has_short=true;rest.push_back(std::move(cp));
            }else if(deg2==cp.len&&boundary_sum==0){
                if(cp.len<4||(cp.len&1)) return false;
                cp.loop=1;rest.push_back(std::move(cp));
            }else if(cp.len>=2&&deg1==2&&deg1+deg2==cp.len&&boundary_sum==2){
                cp.loop=0;
                if(cp.len==2){
                    has_short=true;
                    for(int e:cp.edges) if(edgeBoxCnt[e]==2){
                        int x=edgeBox[e][0],y=edgeBox[e][1];
                        if(in_comp[x]&&in_comp[y]){cp.middle_edge=e;break;}
                    }
                    if(cp.middle_edge<0) return false;
                }
                rest.push_back(std::move(cp));
            }else return false;
        }else if(tf1==2&&boundary_sum==0&&deg1==2&&deg1+deg2==cp.len){
            if(cp.len<4||(cp.len&1)) return false;
            open_loop_cnt++;open_loop_len=cp.len;
        }else if(tf1==1&&boundary_sum==1){
            bool shape=(cp.len==1)?(deg0==1):(deg1==2&&deg1+deg2==cp.len);
            if(!shape||free1_box<0) return false;
            half.push_back({cp.len,free1_box});
        }else return false;
    }

    if(open_loop_cnt==1&&half.empty()){
        open_type=OPEN_LOOP_LONG;open_len=open_loop_len;
    }else if(open_loop_cnt==0&&half.size()==1){
        open_len=half[0].len;
        if(open_len==1) open_type=OPEN_CHAIN_1;
        else if(open_len==2) open_type=OPEN_CHAIN_2_OUTER;
        else open_type=OPEN_CHAIN_LONG;
    }else if(open_loop_cnt==0&&half.size()==2){
        if(!boxes_share_drawn_edge(used,half[0].free1_box,half[1].free1_box)) return false;
        open_len=half[0].len+half[1].len;
        if(open_len==2&&half[0].len==1&&half[1].len==1) open_type=OPEN_CHAIN_2_MIDDLE;
        else if(open_len>=3) open_type=OPEN_CHAIN_LONG;
        else return false;
    }else return false;

    if(has_short_ptr){
        bool open_short=(open_type==OPEN_CHAIN_1||open_type==OPEN_CHAIN_2_MIDDLE||open_type==OPEN_CHAIN_2_OUTER);
        *has_short_ptr=has_short||open_short;
    }
    return true;
}

unordered_map<ull,int> loonyMemo;

ull component_key(vector<pair<int,int>> a){
    sort(a.begin(),a.end());
    ull key=a.size();
    for(auto x:a){
        int token=(x.first?32:0)+x.second;
        key=key*64+token;
    }
    return key;
}

int loony_value(vector<pair<int,int>> a){
    if(a.empty()) return 0;
    ull key=component_key(a);
    auto it=loonyMemo.find(key);
    if(it!=loonyMemo.end()) return it->second;
    sort(a.begin(),a.end());
    int best=INF;
    for(int i=0;i<(int)a.size();i++){
        if(i&&a[i]==a[i-1]) continue;
        vector<pair<int,int>> b=a;
        pair<int,int> c=b[i];
        b.erase(b.begin()+i);
        int sub=loony_value(b),cur;
        if(c.first) cur=c.second-4+abs(sub-4);
        else cur=c.second-2+abs(sub-2);
        best=min(best,cur);
    }
    return loonyMemo[key]=best;
}


int extended_loony_value(const ComponentList &comps){
    int cnt1=0,cnt2=0;
    vector<pair<int,int>> long_comps;
    for(auto &c:comps){
        if(!c.loop&&c.len==1) cnt1++;
        else if(!c.loop&&c.len==2) cnt2++;
        else long_comps.push_back({c.loop,c.len});
    }
    int x=loony_value(long_comps);
    if(cnt1&1){
        if(cnt2&1) return x-1;
        return 1-x;
    }
    if(cnt2&1) return 2-x;
    return x;
}

int opened_extended_value(int open_type,int open_len,const ComponentList &rest){
    int x=extended_loony_value(rest);
    if(open_type==OPEN_CHAIN_1) return 1-x;
    if(open_type==OPEN_CHAIN_2_MIDDLE) return 2-x;
    if(open_type==OPEN_CHAIN_2_OUTER) return abs(x-2);
    if(open_type==OPEN_CHAIN_LONG) return open_len-2+abs(x-2);
    if(open_type==OPEN_LOOP_LONG) return open_len-4+abs(x-4);
    return -INF;
}

struct CanonInfo{
    ull key;
    int sym;
};

CanonInfo canonical_info(ull used){
    ull free_mask=FULL_MASK^used;
    bool transform_used=__builtin_popcountll(used)<__builtin_popcountll(free_mask);
    ull source=transform_used?used:free_mask;
    ull best=ULLONG_MAX;
    int best_sym=0;
    for(int s=0;s<8;s++){
        ull t=0;
#if ENABLE_K2_EXACT_TT
        ull x=source;
        for(int ch=0;ch<6;ch++){
            t|=symChunk[s][ch][x&1023ull];
            x>>=10;
        }
#else
        ull x=source;
        while(x){
            int e=__builtin_ctzll(x);
            x&=x-1;
            t|=1ull<<symEdge[s][e];
        }
#endif
        if(transform_used) t=FULL_MASK^t;
        if(t<best){best=t;best_sym=s;}
    }
    return {best,best_sym};
}


struct TTEntry{
    signed char lo,hi,best;
    TTEntry(){lo=-INF;hi=INF;best=-1;}
};

struct TTSlot{
    ull key=0;
    TTEntry val;
    unsigned char used=0;
};

struct FixedTT{
    vector<TTSlot> tab;
    int mask=0,limit=0,entries=0;
    static ull mix(ull x){
        x+=0x9e3779b97f4a7c15ull;
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
        x=(x^(x>>27))*0x94d049bb133111ebull;
        return x^(x>>31);
    }
    void init(int lim,int reserve_hint=-1){
        limit=max(1,lim);
        if(reserve_hint>=0) limit=min(limit,max(1024,reserve_hint));
        entries=0;
        int cap=1024;
        while(cap<limit*5/3&&cap<(1<<21)) cap<<=1;
        tab.assign(cap,TTSlot());
        mask=cap-1;
    }
    TTEntry* find(ull key){
        if(tab.empty()) return nullptr;
        int p=(int)(mix(key)&mask);
        for(int step=0;step<=mask;step++,p=(p+1)&mask){
            TTSlot &sl=tab[p];
            if(!sl.used) return nullptr;
            if(sl.key==key) return &sl.val;
        }
        return nullptr;
    }
    const TTEntry* find(ull key)const{
        if(tab.empty()) return nullptr;
        int p=(int)(mix(key)&mask);
        for(int step=0;step<=mask;step++,p=(p+1)&mask){
            const TTSlot &sl=tab[p];
            if(!sl.used) return nullptr;
            if(sl.key==key) return &sl.val;
        }
        return nullptr;
    }
    TTEntry* get_or_insert(ull key){
        if(tab.empty()) return nullptr;
        int p=(int)(mix(key)&mask),empty=-1;
        for(int step=0;step<=mask;step++,p=(p+1)&mask){
            TTSlot &sl=tab[p];
            if(!sl.used){empty=p;break;}
            if(sl.key==key) return &sl.val;
        }
        if(empty<0||entries>=limit) return nullptr;
        TTSlot &sl=tab[empty];sl.used=1;sl.key=key;sl.val=TTEntry();entries++;
        return &sl.val;
    }
    int size()const{return entries;}
};


struct OrderedMoveList{
    int edge[EDGE_CNT];
    int n=0;
    int* begin(){return edge;}
    int* end(){return edge+n;}
    const int* begin()const{return edge;}
    const int* end()const{return edge+n;}
};

struct MoveRank{
    int cls,sub,edge;
};

struct Solver{
    FixedTT tt;
    int tt_limit;
    unsigned long long nodes,tt_hit,tt_cut,loony_hit;
    unsigned long long long_loony_hit,short_loony_hit,open_loony_hit,open_short_hit;
    unsigned long long tt_move_order;
    unsigned long long forced_short_hit;
    bool timeout;
    bool node_budget_exhausted;
    unsigned long long node_limit;
    int time_ms;
    chrono::steady_clock::time_point start,deadline;

    Solver(){tt_limit=LATE_EXACT_TT_LIMIT;node_limit=0;node_budget_exhausted=false;}

    // node_budget=0 表示不设节点上限。根 LateExact 仍只使用时间预算；
    // Rollout 专用 AB+ 使用 time_ms=0 + 小节点预算，保证策略跨机器可复现。
    void begin(int ms,int reserve_hint=-1,unsigned long long node_budget=0){
        time_ms=ms;
        node_limit=node_budget;
        nodes=tt_hit=tt_cut=loony_hit=0;
        long_loony_hit=short_loony_hit=open_loony_hit=open_short_hit=0;
        tt_move_order=0;
        forced_short_hit=0;
        timeout=false;
        node_budget_exhausted=false;
        start=chrono::steady_clock::now();
        if(ms>0) deadline=start+chrono::milliseconds(ms);
        tt.init(tt_limit,reserve_hint);
        loonyMemo.clear();loonyMemo.reserve(1<<12);
    }

    bool stopped()const{return timeout||node_budget_exhausted;}

    bool time_up(){
        if(national_cancelled()){timeout=true;return true;}
        if(timeout) return true;
        if((nodes&255ull)!=0) return false;
        auto now=chrono::steady_clock::now();
        if(external_deadline_active&&now+chrono::milliseconds(8)>=external_deadline){
            timeout=true;return true;
        }
        if(time_ms>0&&now>=deadline) timeout=true;
        return timeout;
    }

    OrderedMoveList ordered_moves(ull used,int preferred=-1){
        MoveRank rank[EDGE_CNT];
        int cnt=0;
        ull free_mask=FULL_MASK^used;
        while(free_mask){
            int e=__builtin_ctzll(free_mask);
            free_mask&=free_mask-1;
            int g=gain_edge(used,e),d=danger_edge(used,e),cen=center_dis(e);
            int cls,sub;
            if(g>0) cls=3,sub=g*100-cen;
            else if(d==0) cls=2,sub=-cen;
            else cls=1,sub=-d*100-cen;
            rank[cnt++]={cls,sub,e};
        }
        sort(rank,rank+cnt,[](const MoveRank &a,const MoveRank &b){
            if(a.cls!=b.cls) return a.cls>b.cls;
            if(a.sub!=b.sub) return a.sub>b.sub;
            return a.edge<b.edge;
        });
        OrderedMoveList res;
        res.n=cnt;
        for(int i=0;i<cnt;i++) res.edge[i]=rank[i].edge;
#if ENABLE_K2_EXACT_TT
        if(preferred>=0&&preferred<EDGE_CNT&&!((used>>preferred)&1ull)){
            int pos=-1;
            for(int i=0;i<res.n;i++) if(res.edge[i]==preferred){pos=i;break;}
            if(pos>0){
                for(int i=pos;i>0;i--) res.edge[i]=res.edge[i-1];
                res.edge[0]=preferred;
                tt_move_order++;
            }
        }
#else
        (void)preferred;
#endif
        return res;
    }

    void store_bound(ull key,int val,int alpha0,int beta0,int best_canon=-1){
        TTEntry *ptr=tt.get_or_insert(key);
        if(!ptr) return;
        TTEntry &en=*ptr;
        if(val<=alpha0){
            en.hi=(signed char)min<int>(en.hi,val);
#if ENABLE_K2_EXACT_TT
            // fail-low 的 local best 仍是合法的 move-order hint，只不把它当精确值。
            if(best_canon>=0) en.best=(signed char)best_canon;
#endif
        }else if(val>=beta0){
            if(val>=en.lo){
                en.lo=(signed char)val;
                if(best_canon>=0) en.best=(signed char)best_canon;
            }
        }else{
            en.lo=en.hi=(signed char)val;
            if(best_canon>=0) en.best=(signed char)best_canon;
        }
        if(en.lo>en.hi){
            en.lo=en.hi=(signed char)val;
            if(best_canon>=0) en.best=(signed char)best_canon;
        }
    }

    int tt_best_move(ull used,int *value_ptr=nullptr){
        CanonInfo ci=canonical_info(used);
        TTEntry *en=tt.find(ci.key);
        if(!en||en->lo!=en->hi||en->best<0) return -1;
        if(value_ptr) *value_ptr=en->lo;
        return invSymEdge[ci.sym][(unsigned char)en->best];
    }


    int dfs_impl(ull used,int rem,int alpha,int beta){
        nodes++;
        if(node_limit>0&&nodes>node_limit){
            node_budget_exhausted=true;
            return 0;
        }
        if(time_up()) return 0;
        if(used==FULL_MASK) return 0;

        alpha=max(alpha,-rem);
        beta=min(beta,rem+1);
        if(alpha>=beta) return alpha;

        CanonInfo ci=canonical_info(used);
        ull key=ci.key;
        int alpha0=alpha,beta0=beta;
        int tt_order_edge=-1;
        TTEntry *en=tt.find(key);
        if(en){
            tt_hit++;
            int lo=en->lo,hi=en->hi;
#if ENABLE_K2_EXACT_TT
            if(en->best>=0)
                tt_order_edge=invSymEdge[ci.sym][(unsigned char)en->best];
#endif
            if(lo==hi) return lo;
            if(lo>=beta){tt_cut++;return lo;}
            if(hi<=alpha){tt_cut++;return hi;}
            alpha=max(alpha,lo);
            beta=min(beta,hi);
            if(alpha>=beta){tt_cut++;return alpha;}
        }

        int forced_edge=forced_open_one_edge(used);
        if(forced_edge>=0){
            int g=gain_edge(used,forced_edge);
            int val=g+dfs_impl(used|(1ull<<forced_edge),rem-g,alpha-g,beta-g);
            if(stopped()) return 0;
            forced_short_hit++;
            store_bound(key,val,alpha0,beta0,symEdge[ci.sym][forced_edge]);
            return val;
        }

        ComponentList comps;
        bool has_short=false;
        if(extract_extended_loony(used,comps,&has_short)){
            int val=-extended_loony_value(comps);
            loony_hit++;
            if(has_short) short_loony_hit++;
            else long_loony_hit++;
            store_bound(key,val,-INF,INF);
            return val;
        }
        int open_type,open_len;
        ComponentList rest;
        bool open_has_short=false;
        if(extract_open_extended_loony(used,open_type,open_len,rest,&open_has_short)){
            int val=opened_extended_value(open_type,open_len,rest);
            loony_hit++;open_loony_hit++;
            if(open_has_short) open_short_hit++;
            store_bound(key,val,-INF,INF);
            return val;
        }

        OrderedMoveList mv=ordered_moves(used,tt_order_edge);
        int best=-INF,best_edge=-1;
        for(int e:mv){
            ull nxt=used|(1ull<<e);
            int g=gain_edge(used,e),val;
            if(g>0) val=g+dfs_impl(nxt,rem-g,alpha-g,beta-g);
            else val=-dfs_impl(nxt,rem,-beta,-alpha);
            if(stopped()) return 0;
            if(val>best){best=val;best_edge=e;}
            alpha=max(alpha,best);
            if(alpha>=beta) break;
        }
        int best_canon=best_edge<0?-1:symEdge[ci.sym][best_edge];
        store_bound(key,best,alpha0,beta0,best_canon);
        return best;
    }

    int dfs(ull used,int alpha,int beta){
        return dfs_impl(used,25-completed_boxes(used),alpha,beta);
    }

    int move_value(ull used,int e){
        int rem=25-completed_boxes(used);
        int g=gain_edge(used,e);
        ull nxt=used|(1ull<<e);
        if(g>0) return g+dfs_impl(nxt,rem-g,-INF,INF);
        return -dfs_impl(nxt,rem,-INF,INF);
    }

    bool exact_value(ull used,int &value)const{
        CanonInfo ci=canonical_info(used);
        const TTEntry *en=tt.find(ci.key);
        if(!en||en->lo!=en->hi) return false;
        value=en->lo;
        return true;
    }

    int elapsed_ms()const{
        return (int)chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-start).count();
    }
};


static shared_ptr<Solver> active_solver_cache;
static unsigned long long active_cache_hits=0;
void clear_active_cache(){active_solver_cache.reset();active_cache_hits=0;}
bool cached_value_mask(ull used,int &value){
    if(!active_solver_cache) return false;
    if(active_solver_cache->exact_value(used,value)){active_cache_hits++;return true;}
    return false;
}
bool cached_value_board(const Board &board,int &value){
    return cached_value_mask(board.exact_used,value);
}

struct SolveResult{
    bool solved=false;
    bool timeout=false;
    int edge=NIL;              // 返回 SAU legacy edge id
    int value=0;               // 当前行动方从剩余格子中获得的净优势
    unsigned long long nodes=0;
    int elapsed_ms=0;
};

void ensure_init(){
    static bool initialized=false;
    if(initialized) return;
    init_all();
    initialized=true;
}

void ensure_edge_maps(){
    ensure_init();
    if(edgeMapReady) return;
    for(int e=0;e<EDGE_CNT;e++){
        int x=::ex[e],y=::ey[e];
        int exact;
        if((y&1)==0){
            int r=y/2,c=(x-1)/2;
            exact=hid(r,c);
        }else{
            int c=x/2,r=(y-1)/2;
            exact=vid(c,r);
        }
        legacyToExact[e]=exact;
        exactToLegacy[exact]=e;
    }
    edgeMapReady=true;
}

int exact_to_legacy_edge(int e){
    ensure_edge_maps();
    return exactToLegacy[e];
}

ull board_to_exact_mask(const Board &board){return board.exact_used;}

// -------------------- 与 LateExact 共用的严格链环理论 oracle --------------------
// value 始终表示“当前行动方从尚未归属的盒子中，最终相对对手多拿多少格”。
// 它只在 extract_extended_loony / extract_open_extended_loony 完整识别成功时返回 exact。
// 因此 MCTS、根理论动作与完整 Alpha-Beta 使用完全相同的拓扑判定和价值公式。
enum TheoryStateKind{
    THEORY_STATE_NONE=0,
    THEORY_STATE_UNOPENED=1,
    THEORY_STATE_OPENED=2,
    THEORY_STATE_TERMINAL=3,
    THEORY_STATE_FORCED_ONE=4
};

struct TheoryResult{
    bool exact=false;
    bool action_proven=false;
    int kind=THEORY_STATE_NONE;
    int value=0;
    int edge=NIL; // SAU legacy edge id
};

bool theory_value_mask(ull used,int &value,int *kind_ptr=nullptr){
    ensure_init();
    if(used==FULL_MASK){
        value=0;
        if(kind_ptr) *kind_ptr=THEORY_STATE_TERMINAL;
        return true;
    }

    // 与完整求解器 dfs 的第一条严格化简保持一致：边界 opened 1-chain 的唯一得分边
    // 必须立即拿下。只有后继也能被理论完整证明时，当前状态才作为 exact 返回。
    int forced_edge=forced_open_one_edge(used);
    if(forced_edge>=0){
        int child_value=0;
        if(theory_value_mask(used|(1ull<<forced_edge),child_value,nullptr)){
            value=1+child_value;
            if(kind_ptr) *kind_ptr=THEORY_STATE_FORCED_ONE;
            return true;
        }
    }

    ComponentList comps;
    bool has_short=false;
    if(extract_extended_loony(used,comps,&has_short)){
        // unopened 状态当前行动方是 opener；extended_loony_value 是 controller 相对 opener 的优势。
        value=-extended_loony_value(comps);
        if(kind_ptr) *kind_ptr=THEORY_STATE_UNOPENED;
        return true;
    }

    int open_type=OPEN_NONE,open_len=0;
    ComponentList rest;
    bool open_has_short=false;
    if(extract_open_extended_loony(used,open_type,open_len,rest,&open_has_short)){
        // opened 状态当前行动方是 controller；公式直接给出其未来净优势。
        value=opened_extended_value(open_type,open_len,rest);
        if(kind_ptr) *kind_ptr=THEORY_STATE_OPENED;
        return value>-INF;
    }
    return false;
}

int theory_best_edge_mask(ull used,int exact_value){
    ull free_mask=FULL_MASK^used;
    vector<pair<pair<int,int>,int>> order;
    while(free_mask){
        int e=__builtin_ctzll(free_mask);
        free_mask&=free_mask-1;
        int g=gain_edge(used,e),d=danger_edge(used,e),cen=center_dis(e);
        // 只影响找到证明动作的速度与确定性，不参与价值判断。
        order.push_back({{-g,d*100+cen},e});
    }
    sort(order.begin(),order.end());

    // 快路径：绝大多数理论动作走一步后仍处于 oracle 可识别状态。
    for(auto item:order){
        int e=item.second;
        int g=gain_edge(used,e);
        ull nxt=used|(1ull<<e);
        int child_value=0;
        if(!theory_value_mask(nxt,child_value,nullptr)) continue;
        int move_value=(g>0)?(g+child_value):(-child_value);
        if(move_value==exact_value) return e;
    }

    // opened 1/2-chain 的中间过渡有时会同时出现两个 capture front，单步后暂时不满足
    // “仅一个 opened component”的拓扑模板。此时使用与 LateExact 根取着完全相同的
    // Alpha-Beta + 理论化简验证动作；根值仍来自严格公式，不接受任何近似结果。
    Solver verifier;
    verifier.tt_limit=262144;
    int verifier_ms=0;
    if(external_deadline_active){
        verifier_ms=external_remaining_ms();
        if(verifier_ms<=1) return -1;
    }
    verifier.begin(verifier_ms,4096); // 统一服从本手剩余墙钟；仍缩小初始 TT 预留。
    OrderedMoveList mv=verifier.ordered_moves(used);
    for(int e:mv){
        int val=verifier.move_value(used,e);
        if(verifier.stopped()||external_time_up()) return -1;
        if(val==exact_value) return e;
    }
    return -1;
}

TheoryResult solve_theory(const Board &board,bool need_action=true){
    TheoryResult res;
    ull used=board_to_exact_mask(board);
    if(!theory_value_mask(used,res.value,&res.kind)) return res;
    res.exact=true;

    if(!need_action||res.kind==THEORY_STATE_TERMINAL) return res;
    int exact_edge=theory_best_edge_mask(used,res.value);
    if(exact_edge<0) return res;

    int legacy_edge=exact_to_legacy_edge(exact_edge);
    if(legacy_edge==NIL||board.edge_used(legacy_edge)) return res;
    res.edge=legacy_edge;
    res.action_proven=true;
    return res;
}

SolveResult solve(const Board &board,double seconds){
    SolveResult res;
    if(seconds<=0.001) return res;
    ensure_init();

    ull used=board_to_exact_mask(board);
    active_solver_cache.reset();
    auto solver=make_shared<Solver>();
    solver->tt_limit=LATE_EXACT_TT_LIMIT;
    int ms=max(1,(int)floor(seconds*1000.0));
    solver->begin(ms);
    active_solver_cache=solver;
    active_cache_hits=0;

    int value=solver->dfs(used,-INF,INF);
    if(!solver->timeout){
        int exact_edge=-1,tt_value=0;
        int tt_edge=solver->tt_best_move(used,&tt_value);
        if(tt_edge>=0&&tt_value==value) exact_edge=tt_edge;
        else{
            OrderedMoveList mv=solver->ordered_moves(used);
            for(int e:mv){
                int val=solver->move_value(used,e);
                if(solver->timeout) break;
                if(val==value){exact_edge=e;break;}
            }
        }
        if(!solver->timeout&&exact_edge>=0){
            int legacy_edge=exact_to_legacy_edge(exact_edge);
            if(legacy_edge!=NIL&&!board.edge_used(legacy_edge)){
                res.solved=true;res.edge=legacy_edge;res.value=value;
            }
        }
    }
    res.timeout=solver->timeout;
    res.nodes=solver->nodes;
    res.elapsed_ms=solver->elapsed_ms();
    return res;
}

// -------------------- Rollout 一般无安全边节点预算 AB+ --------------------
// 只求当前行动方从剩余盒子中的精确净优势，不寻找主变化或根动作。
// 完整搜索结束才返回 solved；节点预算耗尽时 value 必须被调用方忽略。
struct NodeBudgetValueResult{
    bool solved=false;
    bool budget_exhausted=false;
    int value=0;
    unsigned long long nodes=0;
    unsigned long long tt_hit=0;
};

NodeBudgetValueResult solve_value_node_budget(
        const Board &board,unsigned long long node_budget,int tt_limit){
    NodeBudgetValueResult res;
#if !ENABLE_ROLLOUT_NO_SAFE_AB
    (void)board;(void)node_budget;(void)tt_limit;
    return res;
#else
    if(node_budget==0||board.is_end()) return res;
    ensure_init();

    const ull used=board_to_exact_mask(board);
    Solver solver;
    solver.tt_limit=max(1,tt_limit);
    const int reserve_hint=min<int>(solver.tt_limit,8192);
    solver.begin(0,reserve_hint,node_budget);

    const int value=solver.dfs(used,-INF,INF);
    res.nodes=solver.nodes;
    res.tt_hit=solver.tt_hit;
    res.budget_exhausted=solver.node_budget_exhausted;
    if(solver.stopped()) return res;

    res.solved=true;
    res.value=value;
    return res;
#endif
}

// -------------------- V7.1 任意两动作节点预算 AB+ --------------------
// 价值均从当前行动方视角定义。用于比较小 Minimax 最佳安全边与一条战略
// challenger；两个分支必须在同一节点预算内全部完成才返回 solved。
struct TwoMoveNodeBudgetResult{
    bool solved=false;
    bool budget_exhausted=false;
    int edge=NIL;              // SAU legacy edge id
    int first_value=0;         // 当前行动方剩余净优势
    int second_value=0;
    unsigned long long nodes=0;
};

TwoMoveNodeBudgetResult solve_two_moves_node_budget(
        const Board &board,int first_legacy,int second_legacy,
        unsigned long long node_budget,int tt_limit){
    TwoMoveNodeBudgetResult res;
#if !ENABLE_SAFE_MINIMAX_CHALLENGER
    (void)board;(void)first_legacy;(void)second_legacy;
    (void)node_budget;(void)tt_limit;
    return res;
#else
    if(node_budget==0||first_legacy==NIL||second_legacy==NIL||
       first_legacy==second_legacy||board.edge_used(first_legacy)||
       board.edge_used(second_legacy)) return res;

    ensure_edge_maps();
    const int first_exact=legacyToExact[first_legacy];
    const int second_exact=legacyToExact[second_legacy];
    if(first_exact<0||first_exact>=EDGE_CNT||
       second_exact<0||second_exact>=EDGE_CNT) return res;

    const ull used=board_to_exact_mask(board);
    if(((used>>first_exact)&1ull)||((used>>second_exact)&1ull)) return res;

    Solver solver;
    solver.tt_limit=max(1,tt_limit);
    const int reserve_hint=min<int>(solver.tt_limit,4096);
    solver.begin(0,reserve_hint,node_budget);

    // first 通常是小 Minimax 已选安全边。先求它；若 challenger 无法在剩余
    // 预算内完整求解，调用方仍保留 first，不会因搜索顺序引入策略变化。
    const int first_value=solver.move_value(used,first_exact);
    if(solver.stopped()){
        res.budget_exhausted=solver.node_budget_exhausted;
        res.nodes=solver.nodes;
        return res;
    }
    const int second_value=solver.move_value(used,second_exact);
    if(solver.stopped()){
        res.budget_exhausted=solver.node_budget_exhausted;
        res.nodes=solver.nodes;
        return res;
    }

    res.solved=true;
    res.first_value=first_value;
    res.second_value=second_value;
    res.nodes=solver.nodes;
    // 价值相同严格保留 first（安全边），避免无收益主动送格。
    res.edge=(second_value>first_value)?second_legacy:first_legacy;
    return res;
#endif
}

// -------------------- Rollout double-cross 专用小预算 AB+ --------------------
// 价值均从当前行动方视角定义，只比较当前状态下的两个已验证根动作：
// continue-take 与 handout。两分支必须在同一节点预算内全部完成才返回 solved。
struct DoubleCrossSolveResult{
    bool solved=false;
    bool budget_exhausted=false;
    int edge=NIL;              // SAU legacy edge id
    int take_value=0;          // 当前行动方剩余净优势
    int handout_value=0;
    unsigned long long nodes=0;
};

DoubleCrossSolveResult solve_double_cross_two_moves(
        const Board &board,int take_legacy,int handout_legacy,
        unsigned long long node_budget){
    DoubleCrossSolveResult res;
#if !ENABLE_ROLLOUT_DC_AB
    (void)board;(void)take_legacy;(void)handout_legacy;(void)node_budget;
    return res;
#else
    if(node_budget==0||take_legacy==NIL||handout_legacy==NIL||
       take_legacy==handout_legacy||board.edge_used(take_legacy)||
       board.edge_used(handout_legacy)) return res;

    ensure_edge_maps();
    const int take_exact=legacyToExact[take_legacy];
    const int handout_exact=legacyToExact[handout_legacy];
    if(take_exact<0||take_exact>=EDGE_CNT||handout_exact<0||handout_exact>=EDGE_CNT)
        return res;

    const ull used=board_to_exact_mask(board);
    if(((used>>take_exact)&1ull)||((used>>handout_exact)&1ull)) return res;

    Solver solver;
    solver.tt_limit=max(1,(int)ROLLOUT_DC_AB_TT_LIMIT);
    const int reserve_hint=min<int>(solver.tt_limit,4096);
    solver.begin(0,reserve_hint,node_budget);

    // 同一 Solver/TT 顺序求两个根分支；第二分支可复用第一分支的精确子状态。
    const int take_value=solver.move_value(used,take_exact);
    if(solver.stopped()){
        res.budget_exhausted=solver.node_budget_exhausted;
        res.nodes=solver.nodes;
        return res;
    }
    const int handout_value=solver.move_value(used,handout_exact);
    if(solver.stopped()){
        res.budget_exhausted=solver.node_budget_exhausted;
        res.nodes=solver.nodes;
        return res;
    }

    res.solved=true;
    res.take_value=take_value;
    res.handout_value=handout_value;
    res.nodes=solver.nodes;
    // 价值相同优先继续吃，避免在无收益时主动制造 handout。
    res.edge=(handout_value>take_value)?handout_legacy:take_legacy;
    return res;
#endif
}
}
// ==================== LateExact Alpha-Beta 精确求解器结束 ====================

inline double botzone_search_time_left(){
    if(!LateExact::external_deadline_active) return 1e9;
    return max(0.0,LateExact::external_remaining_ms()/1000.0);
}
inline bool local_deadline_up(const chrono::steady_clock::time_point *deadline,double reserve_seconds=0.0){
    auto now=chrono::steady_clock::now();
    if(deadline){
        auto reserve=chrono::microseconds((long long)(max(0.0,reserve_seconds)*1000000.0));
        if(now+reserve>=*deadline) return true;
    }
    if(LateExact::external_deadline_active&&
       LateExact::external_remaining_ms()<=(int)ceil(max(0.0,reserve_seconds)*1000.0)) return true;
    return false;
}

struct Chain{
    int len,typ,pcnt,wcnt;
    int pos[25],w[25];
    Chain(){len=typ=pcnt=wcnt=0;}
    Chain(int b,int cnt){
        len=1;typ=0;pcnt=wcnt=0;pos[pcnt++]=b;
        if(cnt>=2) typ=(cnt==3?1:0);
        else typ=cnt-2;
    }
    void add(int b,int cnt){pos[pcnt++]=b;len++;typ+=(cnt==3);}
    void add_w(int x){w[wcnt++]=x;}
    bool is_cycle(const Board &board)const{
        bool vis[25]={0};
        for(int i=0;i<pcnt;i++) vis[pos[i]]=1;
        for(int i=0;i<pcnt;i++){
            int b=pos[i];
            for(int k=0;k<4;k++){
                int e=boxEdge[b][k],nb=boxNbr[b][k];
                if(nb!=NIL&&!board.edge_used(e)&&!vis[nb]) return false;
            }
        }
        return true;
    }
    vector<int> unique_edge(const Board &board)const{
        if(typ==0){
            if(len==1){
                int e=board.get_free1_id(pos[0]);
                if(e!=NIL) return {e};
                return {};
            }else if(len==2){
                int i=rnd(0,1);
                Vec4 v=board.get_free_id(pos[i]);
                vector<int> res;
                for(int e:v) res.push_back(e);
                return res;
            }else{
                int i=rnd(0,len-1);
                int e=board.get_free1_id(pos[i]);
                if(e!=NIL) return {e};
                return {};
            }
        }else if(typ<0){
            vector<int> edges;
            int b=pos[0];
            for(int k=0;k<4;k++){
                int e=boxEdge[b][k],nb=boxNbr[b][k];
                if(!board.edge_used(e)&&(nb==NIL||board.count_box_id(nb)<2)) edges.push_back(e);
            }
            return edges;
        }else{
            for(int i=0;i<pcnt;i++){
                int b=pos[i];
                if(board.count_box_id(b)==2){
                    Vec4 v=board.get_free_id(b);
                    vector<int> res;
                    for(int e:v) res.push_back(e);
                    return res;
                }
            }
        }
        return {};
    }
};

struct GraphInfo{
    int c2=0,c4=0,long_chain=0,loop=0,loony_value=0;
};

struct Graph{
    vector<Chain> chains;
    const Board &board;
    Graph(const Board &b):board(b){
        chains.reserve(25);
        int col[25];memset(col,-1,sizeof col);
        int tot=0;
        for(int s=0;s<25;s++){
            if(board.box_owned(s)||col[s]!=-1) continue;
            col[s]=tot++;
            chains.emplace_back(s,board.count_box_id(s));
            if(board.count_box_id(s)>=2){
                int q[25],l=0,r=0;q[r++]=s;
                while(l<r){
                    int x=q[l++];
                    for(int k=0;k<4;k++){
                        int e=boxEdge[x][k],to=boxNbr[x][k];
                        if(to!=NIL&&!board.edge_used(e)&&col[to]==-1){
                            int cnt=board.count_box_id(to);
                            if(cnt>=2){
                                col[to]=col[x];
                                chains[col[x]].add(to,cnt);
                                q[r++]=to;
                            }else{
                                col[to]=tot++;
                                chains.emplace_back(to,cnt);
                                chains[col[x]].add_w(col[to]);
                                chains[col[to]].add_w(col[x]);
                            }
                        }
                    }
                }
            }
        }
    }
    int find_c(int length,int typ)const{
        int cnt=0;
        for(auto &c:chains) if(c.len==length&&c.typ==typ) cnt++;
        return cnt;
    }
    GraphInfo info()const{
        GraphInfo res;
        for(auto &c:chains){
            if(c.len==2&&c.typ==1) res.c2++;
            // 4-loop 必须是真正闭合的四环，不能只看 len==4 && typ==2。
            if(c.len==4&&c.typ==2&&c.is_cycle(board)) res.c4++;
            if(c.typ==1&&c.len>=3){res.long_chain++;res.loony_value+=c.len;}
            // 论文意义上的 loop 必须闭合、长度至少为 4，且在格点棋盘上长度为偶数。
            // 这里用于中后期启发式的 loony_value，宁可保守少计，也不要把复杂形状当作 loop。
            if(c.typ==2&&c.len>=4&&(c.len%2==0)&&c.is_cycle(board)){res.loop++;res.loony_value+=c.len;}
        }
        return res;
    }
    bool control_dc()const{
        if(find_c(2,1)>0) return true;
        for(auto &c:chains){
            if(c.len==4&&c.typ==2&&c.is_cycle(board)) return true;
        }
        return false;
    }
    int get_c13()const{
        for(auto &c:chains){
            if(c.len==1&&c.typ==1) return board.get_free1_id(c.pos[0]);
            else if(c.len<=3&&c.typ==2){
                for(int i=0;i<c.pcnt;i++) if(board.count_box_id(c.pos[i])==3) return board.get_free1_id(c.pos[i]);
            }
        }
        return NIL;
    }
    int get_c35()const{
        for(auto &c:chains){
            if(c.len>=3&&c.typ==1){
                for(int i=0;i<c.pcnt;i++) if(board.count_box_id(c.pos[i])==3) return board.get_free1_id(c.pos[i]);
            }else if(c.len>=5&&c.typ==2){
                for(int i=0;i<c.pcnt;i++) if(board.count_box_id(c.pos[i])==3) return board.get_free1_id(c.pos[i]);
            }
        }
        return NIL;
    }
    int get_any_take()const{
        for(auto &c:chains){
            if(c.typ>0){
                for(int i=0;i<c.pcnt;i++) if(board.count_box_id(c.pos[i])==3) return board.get_free1_id(c.pos[i]);
            }
        }
        return NIL;
    }
    int get_c2(bool dc=true)const{
        for(auto &c:chains){
            if(c.len==2&&c.typ==1){
                if(dc){
                    for(int i=0;i<c.pcnt;i++){
                        int b=c.pos[i];
                        if(board.count_box_id(b)==2){
                            Vec4 v=board.get_free_id(b);
                            for(int e:v) if(!board.good_edge_check(e)) return e;
                        }
                    }
                }else{
                    for(int i=0;i<c.pcnt;i++) if(board.count_box_id(c.pos[i])==3) return board.get_free1_id(c.pos[i]);
                }
            }
        }
        return NIL;
    }
    int get_c4(bool dc=true)const{
        for(auto &c:chains){
            if(c.len==4&&c.typ==2&&c.is_cycle(board)){
                if(dc){
                    int mid_x=0,mid_y=0,cnt=0;
                    for(int i=0;i<c.pcnt;i++){
                        int b=c.pos[i];
                        if(board.count_box_id(b)==2){mid_x+=bx[b];mid_y+=by[b];cnt++;}
                    }
                    // 正常 4-loop handout 应该有两个二边盒；平均这两个盒心才能得到 double-cross 边。
                    if(cnt!=2) return NIL;
                    mid_x/=cnt;mid_y/=cnt;
                    if(!inside(mid_x,mid_y)) return NIL;
                    int e=id[mid_x][mid_y];
                    if(e==NIL||board.edge_used(e)||board.good_edge_check(e)) return NIL;
                    return e;
                }else{
                    for(int i=0;i<c.pcnt;i++){
                        int b=c.pos[i];
                        if(board.count_box_id(b)==3){
                            int e=board.get_free1_id(b);
                            if(e!=NIL&&!board.edge_used(e)) return e;
                        }
                    }
                }
            }
        }
        return NIL;
    }
    vector<int> unique_edge()const{
        vector<int> res;
        bool vis[60]={0};
        for(auto &c:chains){
            for(int e:c.unique_edge(board)){
                if(e!=NIL&&!vis[e]){vis[e]=1;res.push_back(e);}
            }
        }
        return res;
    }
};

// 已有 Graph 的复用接口：调用方在同一棋盘状态下需要多个链结构查询时，
// 可以只构造一次 Graph。普通非 Rollout 调用仍可使用下方兼容包装函数。
int priority_edge(const Board &board,const Graph &g){
    int c13=g.get_c13();
    if(c13!=NIL) return c13;
    int c35=g.get_c35();
    if(c35!=NIL) return c35;
    GraphInfo inf=g.info();
    int c2=inf.c2,c4=inf.c4;
    if(c2>0&&c4>0) return g.get_c4(false);
    else if(c2>1) return g.get_c2(false);
    else if(c4>1) return g.get_c4(false);
    else if(max(board.score[0],board.score[1])+c2*2+c4*4>=13){
        int res=g.get_c2(false);
        if(res!=NIL) return res;
        res=g.get_c4(false);
        if(res!=NIL) return res;
    }
    // 扩展链/环规则：把长链和环的潜在价值也纳入“能否直接到13分”的判断。
    // 这里不改变handout细节，只在当前已经存在可吃边时，让确定性吃格优先于MCTS抽样。
    if(max(board.score[0],board.score[1])+inf.loony_value>=13){
        int res=g.get_any_take();
        if(res!=NIL) return res;
    }
    return NIL;
}

int priority_edge(const Board &board){
    Graph g(board);
    return priority_edge(board,g);
}

bool control_dc(const Board &b){return Graph(b).control_dc();}
vector<int> unique_edge(const Board &b,const Graph &g){
    (void)b;
    return g.unique_edge();
}
vector<int> unique_edge(const Board &b){
    Graph g(b);
    return unique_edge(b,g);
}
vector<int> dfs_edge(const Board &b){
    Graph g(b);
    vector<int> edges;
    bool vis[60]={0};
    for(auto &c:g.chains){
        if(c.len<=2&&c.typ==0){
            for(int e:c.unique_edge(b)) if(e!=NIL&&!vis[e]){vis[e]=1;edges.push_back(e);}
        }
    }
    if(edges.empty()){
        for(auto &c:g.chains){
            if(c.typ==0){
                for(int e:c.unique_edge(b)) if(e!=NIL&&!vis[e]){vis[e]=1;edges.push_back(e);}
            }
        }
    }
    return edges;
}

// ------------------ MCTS 中盘候选与战略让子 ------------------
// 设计原则：
// 1. 安全边仍是前中期主候选，但不再把所有非安全边一刀切掉；
// 2. 真正的 unopened 2-chain 中间边始终允许进入 MCTS，由搜索比较“送 2 格换控制权”和继续走安全边；
// 3. 额外允许少量“最多送 1 格”的战略候选，避免一味安全导致丢失长链奇偶/控制权；
// 4. 对安全边数量做上限，恢复最初版本利用组件代表边降低分支数的优点。

bool has_safe_edge(const Board &b){return (b.free_mask()&~b.bad_mask)!=0;}
int count_safe_edges(const Board &b){return __builtin_popcountll(b.free_mask()&~b.bad_mask);}
// 普通安全发展边：既不立即得分，也不会制造三边盒。
int count_quiet_safe_edges(const Board &b){
    return __builtin_popcountll(b.free_mask()&~b.good_mask&~b.bad_mask);
}


// ====================== V4.3 前中期剩余边图与长链计划 ======================
// 这里分析的是“尚未画出的边”构成的剩余图。主动构链/构环的含义是：
// 保留未来链/环上的边，逐步删除枝杈，使未占盒最终恰好剩两条边。
struct ShapeInfo{
    int live_boxes=0;
    int prepared_boxes=0;      // 当前恰有两条已画边（两条未画边）的盒子
    int prepared_components=0;
    int one_chain_cnt=0;
    int two_chain_cnt=0;
    int long_chain_cnt=0;
    int long_chain_boxes=0;
    int max_chain_len=0;
    int loop_cnt=0;
    int loop_boxes=0;
    int branch_nodes=0;        // 全剩余图内部未画边度数 >= 3 的盒子
    int distance_to_loony=0;   // 所有盒子距离“两条未画边”的总删除步数
    int residual_components=0;
    double expected_boundary_ports=0.0;
    double expected_path_count=0.0;
    double expected_long_count=0.0;
};

ShapeInfo analyze_shape(const Board &b){
    ShapeInfo s;
    bool live[25]={0},prepared[25]={0};
    int rem[25]={0},pdeg[25]={0};

    for(int u=0;u<25;u++){
        if(b.box_owned(u)) continue;
        live[u]=true;
        s.live_boxes++;
        rem[u]=4-b.count_box_id(u);
        s.distance_to_loony+=max(0,rem[u]-2);
        if(rem[u]==2){
            prepared[u]=true;
            s.prepared_boxes++;
        }

        int internal=0;
        for(int k=0;k<4;k++){
            int e=boxEdge[u][k],v=boxNbr[u][k];
            if(b.edge_used(e)) continue;
            if(v==NIL){
                // 最终该盒只保留两条边；2/rem 是边界端口被保留的轻量概率近似。
                if(rem[u]>0) s.expected_boundary_ports+=2.0/(double)rem[u];
            }else if(!b.box_owned(v)){
                internal++;
            }
        }
        if(internal>=3) s.branch_nodes++;
    }

    // 全剩余图连通分量数量：用于惩罚过早把一个大结构切碎。
    bool visAll[25]={0};
    for(int st=0;st<25;st++){
        if(!live[st]||visAll[st]) continue;
        s.residual_components++;
        int q[25],l=0,r=0;q[r++]=st;visAll[st]=true;
        while(l<r){
            int u=q[l++];
            for(int k=0;k<4;k++){
                int e=boxEdge[u][k],v=boxNbr[u][k];
                if(b.edge_used(e)||v==NIL||!live[v]||visAll[v]) continue;
                visAll[v]=true;q[r++]=v;
            }
        }
    }

    // 仅在已经成为二边盒的顶点上识别“正在成形”的路径/环。
    for(int u=0;u<25;u++) if(prepared[u]){
        for(int k=0;k<4;k++){
            int e=boxEdge[u][k],v=boxNbr[u][k];
            if(!b.edge_used(e)&&v!=NIL&&prepared[v]) pdeg[u]++;
        }
    }

    bool vis[25]={0};
    for(int st=0;st<25;st++){
        if(!prepared[st]||vis[st]) continue;
        s.prepared_components++;
        int q[25],l=0,r=0;q[r++]=st;vis[st]=true;
        vector<int> comp;
        int degsum=0;
        while(l<r){
            int u=q[l++];
            comp.push_back(u);
            degsum+=pdeg[u];
            for(int k=0;k<4;k++){
                int e=boxEdge[u][k],v=boxNbr[u][k];
                if(b.edge_used(e)||v==NIL||!prepared[v]||vis[v]) continue;
                vis[v]=true;q[r++]=v;
            }
        }

        int n=(int)comp.size(),edges=degsum/2;
        int d0=0,d1=0,d2=0,dh=0;
        for(int u:comp){
            if(pdeg[u]==0) d0++;
            else if(pdeg[u]==1) d1++;
            else if(pdeg[u]==2) d2++;
            else dh++;
        }

        if(n==1&&d0==1){
            s.one_chain_cnt++;
        }else if(n==2&&edges==1&&d1==2){
            s.two_chain_cnt++;
        }else if(n>=3&&edges==n-1&&d1==2&&d2==n-2&&dh==0){
            s.long_chain_cnt++;
            s.long_chain_boxes+=n;
            s.max_chain_len=max(s.max_chain_len,n);
        }else if(n>=4&&(n%2==0)&&edges==n&&d2==n){
            s.loop_cnt++;
            s.loop_boxes+=n;
        }
    }

    s.expected_path_count=s.expected_boundary_ports*0.5;
    s.expected_long_count=max(0.0,
        s.expected_path_count-(double)s.one_chain_cnt-(double)s.two_chain_cnt);
    return s;
}

double shape_phase_weight_from_quiet_count(int q){
    if(q>=22) return 0.15;
    if(q>=14) return 0.40;
    if(q>=7) return 0.75;
    return 1.00;
}

double shape_phase_weight(const Board &b){
    return shape_phase_weight_from_quiet_count(count_quiet_safe_edges(b));
}
// 长链奇偶负责前中期方向，但越接近安全阶段终点，越应让位于 A±v(G) 与对抗预测。
double parity_guidance_weight(const Board &b){
    int q=count_quiet_safe_edges(b);
    if(q>=18) return 1.00;
    if(q>=11) return 0.72;
    if(q>=7)  return 0.42;
    return 0.12;
}

double parity_alignment(double expected_long,int target_parity){
    double dt=1e9,do_=1e9;
    for(int k=0;k<=25;k++){
        double d=fabs(expected_long-k);
        if((k&1)==target_parity) dt=min(dt,d);
        else do_=min(do_,d);
    }
    return clamp(do_-dt,-1.0,1.0);
}

int default_long_chain_parity(int player){
    // 5x5 为奇数×奇数棋盘：传统 long-chain rule 以先手偏偶数、后手偏奇数作为弱先验。
    return (player==RED)?0:1;
}

struct FutureChainEstimate{
    int valid_samples=0;
    int min_long=100,max_long=-1,mode_long=-1;
    double expected_long=0.0;
    double p_even=0.5,p_odd=0.5;
    double expected_margin=0.0;
    double expected_margin_even=-1e100;
    double expected_margin_odd=-1e100;
    double expected_short_chains=0.0;
    double expected_loops=0.0;
    double uncertainty=1.0;
    double probability[26]{};
    bool reliable=false;
};

struct ChainPlanState{
    bool initialized=false;
    int target_parity=-1;
    int preferred_long=-1;
    double confidence=0.0;
    double expected_margin=0.0;
    int updates=0;
};

static ChainPlanState g_chain_plan[2];

struct NearEndgameForecast{
    bool active=false;
    bool complete=false;
    int quiet_count=0;
    int evaluated_edges=0;
    int best_edge=NIL;
    double edge_win[60];       // 双方对抗后，根玩家最终获胜概率
    double edge_margin[60];    // 双方对抗后，根玩家预计净胜格数
    bool edge_known[60];
    bool edge_exact[60];       // 该分支整个安全阶段均精确桥接到 A±v(G)
    NearEndgameForecast(){
        for(int e=0;e<60;e++){
            edge_win[e]=0.5;
            edge_margin[e]=0.0;
            edge_known[e]=false;
            edge_exact[e]=false;
        }
    }
};

void reset_chain_plans(){
    g_chain_plan[0]=ChainPlanState();
    g_chain_plan[1]=ChainPlanState();
}

// 下列函数依赖后文的严格 Allcock/BoxesZero 价值模块，在 extended_value() 后实现。
FutureChainEstimate estimate_future_chains(const Board &board,int player_to_move,
                                           int root_player,int samples,int target_parity,
                                           const chrono::steady_clock::time_point *deadline=nullptr);
FutureChainEstimate refresh_chain_plan(const Board &board,int player,int samples,
                                       const chrono::steady_clock::time_point *deadline=nullptr);
double root_chain_plan_move_score(const Board &board,int player,int e,
                                  const FutureChainEstimate &baseline,int samples,
                                  bool &exact_bridge,double &exact_margin,
                                  const chrono::steady_clock::time_point *deadline=nullptr);
bool exact_loony_bridge_after_move(const Board &board,int player,int e,
                                   int root_player,double &final_margin);
NearEndgameForecast build_near_endgame_forecast(const Board &board,int root_player);

// 纯局部构形评分，不调用重型采样，可在普通树节点和 rollout 中使用。
double local_shape_move_score(const Board &b,int player,int e){
    if(e==NIL||b.edge_used(e)||b.good_edge_check(e)||b.bad_edge_check(e)) return -1e9;
    ShapeInfo before=analyze_shape(b);
    Board nb=b;
    nb.do_action(player,e);
    ShapeInfo after=analyze_shape(nb);

    int target=(g_chain_plan[player].initialized?
                g_chain_plan[player].target_parity:default_long_chain_parity(player));
    double phase=shape_phase_weight(b);

    double score=0.0;
    score+=6.0*(after.long_chain_boxes-before.long_chain_boxes);
    score+=3.0*(after.max_chain_len-before.max_chain_len);
    score+=4.0*(after.loop_boxes-before.loop_boxes);
    score-=8.0*(after.one_chain_cnt-before.one_chain_cnt);
    score-=5.0*(after.two_chain_cnt-before.two_chain_cnt);
    score-=4.0*(after.branch_nodes-before.branch_nodes);
    score-=2.0*max(0,after.residual_components-before.residual_components);
    score+=1.2*(after.prepared_boxes-before.prepared_boxes);
    score+=1.5*(after.expected_long_count-before.expected_long_count);
    score+=2.5*parity_guidance_weight(b)*
           (parity_alignment(after.expected_long_count,target)-
            parity_alignment(before.expected_long_count,target));
    score+=0.35*(before.distance_to_loony-after.distance_to_loony);
    return phase*score;
}


// 高频路径使用的局部近似评分：只检查候选边相邻盒子。
// raw 版本不再自行扫描整盘统计阶段权重，便于 Rollout 在一次调用中复用 q。
double quick_shape_move_score_raw(const Board &b,int player,int e){
    (void)player;
    if(e==NIL||b.edge_used(e)||b.good_edge_check(e)||b.bad_edge_check(e)) return -1e9;
    double score=0.0;
    bool boundary=(edgeBoxCnt[e]==1);
    if(boundary) score-=0.35; // 画掉边界边会减少潜在开放链端口，给轻微惩罚而非硬禁止。

    for(int i=0;i<edgeBoxCnt[e];i++){
        int u=edgeBox[e][i];
        if(u==NIL||b.box_owned(u)) continue;
        int drawn=b.count_box_id(u);
        if(drawn==1){
            int internalAfter=0,preparedNbr=0,boundaryAfter=0;
            for(int k=0;k<4;k++){
                int ee=boxEdge[u][k],v=boxNbr[u][k];
                if(ee==e||b.edge_used(ee)) continue;
                if(v==NIL) boundaryAfter++;
                else if(!b.box_owned(v)){
                    internalAfter++;
                    if(b.count_box_id(v)==2) preparedNbr++;
                }
            }
            // 新二边盒若能接入已有二边盒或保留两个内部出口，更可能成为长链/环的一部分。
            score+=2.0*preparedNbr;
            if(internalAfter>=2) score+=2.2;
            else if(internalAfter==1) score+=1.2;
            else if(boundaryAfter>=1) score+=0.4;
            else score-=3.5;
        }else if(drawn==0){
            score+=0.15;
        }
    }

    // 内部边本身是剩余图中的潜在连接；在两个较成熟盒子之间过早删除它略作惩罚。
    if(edgeBoxCnt[e]==2){
        int a=edgeBox[e][0],c=edgeBox[e][1];
        if(a!=NIL&&c!=NIL&&!b.box_owned(a)&&!b.box_owned(c)){
            int da=b.count_box_id(a),dc=b.count_box_id(c);
            if(da>=1&&dc>=1) score-=0.8;
        }
    }
    return score;
}

// 保留原接口供普通树节点使用；策略值与 V6.1 完全一致。
double quick_shape_move_score(const Board &b,int player,int e){
    double raw=quick_shape_move_score_raw(b,player,e);
    if(raw<=-1e8) return raw;
    return shape_phase_weight(b)*raw;
}

int first_safe_edge_deterministic(const Board &b){
    vector<int> ue=unique_edge(b);
    for(int e:ue){
        if(e!=NIL&&!b.edge_used(e)&&!b.bad_edge_check(e)) return e;
    }
    for(int e=0;e<ecnt;e++){
        if(!b.edge_used(e)&&!b.bad_edge_check(e)) return e;
    }
    return NIL;
}

// 判断 e 是否为一个“严格、孤立的 unopened 2-chain”的中间边。
// 两个盒子当前都恰有两条未画边；它们通过 e 相连，另外一条未画边均不再连接其他未占盒子。
bool is_two_chain_middle_edge(const Board &b,int e){
    if(e==NIL||e<0||e>=ecnt||b.edge_used(e)||edgeBoxCnt[e]!=2) return false;
    int a=edgeBox[e][0],c=edgeBox[e][1];
    if(a==NIL||c==NIL||b.box_owned(a)||b.box_owned(c)) return false;
    if(b.count_box_id(a)!=2||b.count_box_id(c)!=2) return false;

    int box[2]={a,c};
    for(int z=0;z<2;z++){
        int u=box[z],other=box[z^1];
        int freeCnt=0,internalCnt=0;
        for(int k=0;k<4;k++){
            int ee=boxEdge[u][k],nb=boxNbr[u][k];
            if(b.edge_used(ee)) continue;
            freeCnt++;
            if(nb!=NIL&&!b.box_owned(nb)){
                if(ee==e&&nb==other) internalCnt++;
                else return false; // 仍与第三个未占盒子相连，不是独立 2-chain
            }
        }
        if(freeCnt!=2||internalCnt!=1) return false;
    }
    return true;
}

// 估计当前 player 走 e 后，对手沿“立即可吃边”最多能连续拿多少格。
// 只用作中盘战略候选筛选，不代替正式 MCTS/终局理论。
int estimated_forced_reply_gain(const Board &b,int player,int e,int stop_after=3){
    if(e==NIL||b.edge_used(e)) return 100;
    Board nb=b;
    int actor=nb.do_action(player,e);
    if(actor==player) return 0; // e 自己得分，不属于主动让子
    int before=nb.score[actor];
    for(int step=0;step<30;step++){
        int take=nb.best_good_edge();
        if(take==NIL) break;
        actor=nb.do_action(actor,take);
        if(nb.score[player^1]-before>=stop_after) break;
        // good edge 必定得分，正常情况下 actor 不会变化；保护异常状态。
        if(actor==player) break;
    }
    return nb.score[player^1]-before;
}

int safe_edge_risk_score(const Board &b,int e){
    // V4 原始局部安全性仍然保留，但不再单独决定顺序；V4.3 会叠加构链/构环增量。
    int risk=0,adj=0;
    for(int i=0;i<edgeBoxCnt[e];i++){
        int box=edgeBox[e][i];
        if(box==NIL||b.box_owned(box)) continue;
        int c=b.count_box_id(box);
        risk+=2*c+1;
        adj++;
    }
    return 100-10*risk+adj;
}

int strategic_edge_score(const Board &b,int player,int e,int max_forced_gain){
    // 严格 2-chain 仍是重要候选，但不再使用 100000 的绝对压制分；
    // 最终是否主动送 2 格仍由 MCTS、理论桥接和根安全门控共同决定。
    int two_bonus=is_two_chain_middle_edge(b,e)?1800:0;
    int gain=estimated_forced_reply_gain(b,player,e,max_forced_gain+1);
    if(gain>max_forced_gain) return -1000000;

    Board nb=b;
    nb.do_action(player,e);
    int score=1000+two_bonus-250*gain;
    // 不再只奖励“更快耗尽安全边”，而是加入走后的残局形状质量。
    score-=count_safe_edges(nb);
    ShapeInfo before=analyze_shape(b),after=analyze_shape(nb);
    score+=20*(after.long_chain_boxes-before.long_chain_boxes);
    score+=12*(after.loop_boxes-before.loop_boxes);
    score-=24*(after.one_chain_cnt-before.one_chain_cnt);
    score-=16*(after.two_chain_cnt-before.two_chain_cnt);
    for(int i=0;i<edgeBoxCnt[e];i++){
        int box=edgeBox[e][i];
        if(box!=NIL&&!b.box_owned(box)) score+=10*b.count_box_id(box);
    }
    return score;
}

struct OrderedCandidates{
    vector<int> edge;
    vector<double> rank_score; // 仅用于候选排序/调试，不参与 UCB
    vector<unsigned char> recommended; // 长链/构形理论推荐的安全候选
    vector<double> near_win;   // 最后安全阶段双人预测
    vector<double> near_margin;// 单位：格
    vector<unsigned char> near_known;
    vector<unsigned char> near_exact;
    int recommended_count=0;  // 候选表开头连续的理论推荐安全边数量
    int primary_count=0;
    int deferred_safe_end=0;
};

OrderedCandidates mcts_candidate_edges(const Board &b,int player,bool root_node){
    const int MAX_SAFE_CAND=root_node?ROOT_MAX_SAFE_CANDIDATES:TREE_MAX_SAFE_CANDIDATES;
    const int MAX_EXTRA_SAC=root_node?ROOT_MAX_STRATEGIC_CANDIDATES:TREE_MAX_STRATEGIC_CANDIDATES;
    const int MAX_FORCED_GAIN=root_node?2:1;

    vector<int> ue=unique_edge(b);
    bool inUE[60]={0};
    for(int e:ue) if(e!=NIL&&0<=e&&e<ecnt) inUE[e]=true;

    int safeCnt=count_safe_edges(b);
    vector<pair<int,int>> safeRank;
    vector<pair<int,int>> primarySacRank;
    vector<pair<int,int>> deferredDangerRank;
    vector<int> middle;
    double rawRankScore[60]={0};
    bool rawRecommended[60]={0};
    double rawNearWin[60];
    double rawNearMargin[60]={0};
    bool rawNearKnown[60]={0};
    bool rawNearExact[60]={0};
    for(int e=0;e<60;e++) rawNearWin[e]=0.5;

#if ENABLE_CHAIN_PLANNING || ENABLE_SAFE_PHASE_FORECAST
    const int rootQuiet=root_node?count_quiet_safe_edges(b):0;
#endif
    FutureChainEstimate baseline;
    chrono::steady_clock::time_point chainDeadline;
    bool chainDeadlineActive=false;
#if ENABLE_CHAIN_PLANNING
    if(root_node&&rootQuiet>0){
        double cap=(rootQuiet<=SAFE_PHASE_FORECAST_MAX_QUIET)?
                   (double)ROOT_CHAIN_PLAN_NEAR_MAX_SECONDS:(double)ROOT_CHAIN_PLAN_MAX_SECONDS;
        double budget=min(cap,max(0.0,botzone_search_time_left()-0.060));
        if(budget>0.001){
            chainDeadline=chrono::steady_clock::now()+
                chrono::microseconds((long long)(budget*1000000.0));
            chainDeadlineActive=true;
            int baseSamples=(rootQuiet<=SAFE_PHASE_FORECAST_MAX_QUIET)?
                            min((int)ROOT_CHAIN_PLAN_BASE_SAMPLES,24):(int)ROOT_CHAIN_PLAN_BASE_SAMPLES;
            baseline=refresh_chain_plan(b,player,baseSamples,&chainDeadline);
        }
    }
#endif

    NearEndgameForecast nearForecast;
#if ENABLE_SAFE_PHASE_FORECAST
    if(root_node&&rootQuiet>0&&rootQuiet<=SAFE_PHASE_FORECAST_MAX_QUIET&&
       b.best_good_edge()==NIL){
        nearForecast=build_near_endgame_forecast(b,player);
    }
#endif

    for(int e=0;e<ecnt;e++){
        if(b.edge_used(e)) continue;

        if(b.good_edge_check(e)){
            // 正常节点已压缩立即吃格；这里只作完整性保护。
            int score=100000+b.gain_edge(e)*1000+(inUE[e]?100:0);
            deferredDangerRank.push_back({-score,e});
            rawRankScore[e]=0.0;
            continue;
        }

        if(!b.bad_edge_check(e)){
            double local=0.0,plan=0.0,exactMargin=0.0;
            bool exactBridge=false;
#if ENABLE_CHAIN_PLANNING
            local=root_node?local_shape_move_score(b,player,e):quick_shape_move_score(b,player,e);
            if(root_node){
#if ENABLE_SAFE_PHASE_FORECAST
                if(nearForecast.active){
                    // 近残局使用双方对抗预测；仍单独检查一步即可精确进入 A±v(G) 的桥接。
                    exactBridge=exact_loony_bridge_after_move(b,player,e,player,exactMargin);
                }else
#endif
                if(baseline.valid_samples>0&&
                   (!chainDeadlineActive||!local_deadline_up(&chainDeadline,0.035))){
                    plan=root_chain_plan_move_score(
                        b,player,e,baseline,ROOT_CHAIN_PLAN_EDGE_SAMPLES,
                        exactBridge,exactMargin,chainDeadlineActive?&chainDeadline:nullptr
                    );
                }
            }
#endif
            int uniqueBonus=inUE[e]?(nearForecast.active?2500:10000):0;
            int score=safe_edge_risk_score(b,e)+uniqueBonus;
            score+=(int)llround(34.0*local+220.0*plan);

            // 最后一条安全边若能直接桥接到严格可计算的链环残局，
            // 胜局强力提前，败局则按最终格差降序，但仍交给 MCTS 复核。
            if(exactBridge){
                if(exactMargin>0.0) score+=40000+(int)llround(800.0*exactMargin);
                else score+=(int)llround(700.0*exactMargin);
                rawRankScore[e]=clamp(exactMargin/4.0,-1.0,1.0);
                rawNearKnown[e]=true;
                rawNearExact[e]=true;
                rawNearMargin[e]=exactMargin;
                rawNearWin[e]=(exactMargin>0.0)?1.0:0.0;
                rawRecommended[e]=true;
            }else{
                rawRankScore[e]=clamp(tanh((local+2.0*plan)/8.0),-1.0,1.0);
            }

#if ENABLE_SAFE_PHASE_FORECAST
            if(nearForecast.active&&nearForecast.edge_known[e]){
                rawNearKnown[e]=true;
                rawNearExact[e]=nearForecast.edge_exact[e];
                rawNearMargin[e]=nearForecast.edge_margin[e];
                rawNearWin[e]=nearForecast.edge_win[e];
                if(rawNearExact[e]&&rawNearWin[e]>0.5) rawRecommended[e]=true;

                // 预测值以“胜负优先、格差次之”参与候选顺序；不会永久删除任何动作。
                double forecastBonus=1800.0*(rawNearWin[e]-0.5)+
                                     1700.0*tanh(rawNearMargin[e]/4.0);
                if(rawNearExact[e]) forecastBonus*=1.35;
                score+=(int)llround(forecastBonus);

                double nearPrior=0.65*(2.0*rawNearWin[e]-1.0)+
                                 0.35*tanh(rawNearMargin[e]/4.0);
                rawRankScore[e]=clamp(0.45*rawRankScore[e]+0.55*nearPrior,-1.0,1.0);
            }
#endif
            safeRank.push_back({-score,e});
            continue;
        }

        if(is_two_chain_middle_edge(b,e)){
            middle.push_back(e);
            rawRankScore[e]=0.18;
            continue;
        }

        // 原 V4 的普通战略候选仍保留，但形状差的主动送格不会再仅因“安全边变少”而提前。
        if(inUE[e]){
            int usedCnt=__builtin_popcountll(b.used);
            if(root_node||usedCnt>=10||safeCnt<=20){
                int score=strategic_edge_score(b,player,e,MAX_FORCED_GAIN);
                if(score>-1000000){
                    primarySacRank.push_back({-score,e});
                    rawRankScore[e]=clamp((score-1000)/2500.0,-0.35,0.35);
                }
            }
        }

        int gain=estimated_forced_reply_gain(b,player,e,9);
        int score=(inUE[e]?20000:0)-650*min(gain,9);
        for(int i=0;i<edgeBoxCnt[e];i++){
            int box=edgeBox[e][i];
            if(box!=NIL&&!b.box_owned(box)) score+=20*b.count_box_id(box);
        }
        deferredDangerRank.push_back({-score,e});
        if(rawRankScore[e]==0.0) rawRankScore[e]=clamp(-0.08*gain,-0.6,0.0);
    }

    sort(safeRank.begin(),safeRank.end());
    sort(primarySacRank.begin(),primarySacRank.end());
    sort(deferredDangerRank.begin(),deferredDangerRank.end());
    sort(middle.begin(),middle.end());

    // 长链定理只做“提名”：将综合构形/计划评分最高的若干安全边标为推荐。
    // 一步精确桥接到有利 A±v(G) 的边即使超出名额也保持推荐标记。
    int recommendedLimit=root_node?THEORY_RECOMMENDED_ROOT_LIMIT:THEORY_RECOMMENDED_TREE_LIMIT;
    for(int i=0;i<min(recommendedLimit,(int)safeRank.size());i++)
        rawRecommended[safeRank[i].second]=true;

    OrderedCandidates ans;
    bool vis[60]={0};
    auto add=[&](int e){
        if(e!=NIL&&!b.edge_used(e)&&!vis[e]){
            vis[e]=true;
            ans.edge.push_back(e);
            ans.rank_score.push_back(clamp(rawRankScore[e],-1.0,1.0));
            ans.recommended.push_back(rawRecommended[e]?1:0);
            ans.near_win.push_back(rawNearWin[e]);
            ans.near_margin.push_back(rawNearMargin[e]);
            ans.near_known.push_back(rawNearKnown[e]?1:0);
            ans.near_exact.push_back(rawNearExact[e]?1:0);
        }
    };

    // 第一阶段：理论推荐安全边先入表，其余安全边随后通过同一候选池延伸。
    // 危险/牺牲边不再插入推荐安全边之间，避免人工战略分支抢占最早搜索位置。
    if(safeCnt>0){
        int take=min(MAX_SAFE_CAND,(int)safeRank.size());
        for(int i=0;i<take;i++) if(rawRecommended[safeRank[i].second]) add(safeRank[i].second);
        ans.recommended_count=(int)ans.edge.size();
        for(int i=0;i<take;i++) if(!rawRecommended[safeRank[i].second]) add(safeRank[i].second);
        for(int e:middle) add(e);
        int extra=min(MAX_EXTRA_SAC,(int)primarySacRank.size());
        for(int i=0;i<extra;i++) add(primarySacRank[i].second);
    }else{
        for(int e:ue) add(e);
        for(int e:middle) add(e);
        if(ans.edge.empty()){
            for(int e=0;e<ecnt;e++) if(!b.edge_used(e)) add(e);
        }
    }
    ans.primary_count=(int)ans.edge.size();

    // 第二阶段：补回被安全候选上限截掉的安全动作。
    for(auto &p:safeRank) add(p.second);
    ans.deferred_safe_end=(int)ans.edge.size();

    // 第三阶段：其余危险/牺牲动作延迟开放。
    for(int e:middle) add(e);
    for(auto &p:primarySacRank) add(p.second);
    for(auto &p:deferredDangerRank) add(p.second);

    // 完整性保护：V4.3 仍不永久删除任何合法边。
    for(int e=0;e<ecnt;e++) if(!b.edge_used(e)) add(e);
    return ans;
}


// -------------------- V6.4.2 根候选严格对称合并 --------------------
struct RootSymmetryMergeStats{
    bool active=false;
    int stabilizer_size=1;
    int original_count=0;
    int merged_count=0;
    int merged_actions=0;
};

inline bool root_symmetry_near_metadata_compatible(const OrderedCandidates &c,int i,int j){
    if(c.near_known[i]!=c.near_known[j]) return false;
    if(c.near_exact[i]!=c.near_exact[j]) return false;
    if(c.near_known[i]){
        if(fabs(c.near_win[i]-c.near_win[j])>1e-10) return false;
        if(fabs(c.near_margin[i]-c.near_margin[j])>1e-10) return false;
    }
    return true;
}

inline int root_symmetry_candidate_stage(const OrderedCandidates &c,int idx){
    if(idx<c.recommended_count) return 0;
    if(idx<c.primary_count) return 1;
    if(idx<c.deferred_safe_end) return 2;
    return 3;
}

bool root_symmetry_validate_merged_candidates(
    const Board &b,int player,
    const OrderedCandidates &original,const OrderedCandidates &merged,
    const unsigned char representative[60],
    const vector<int> &stabilizer
){
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
    (void)stabilizer;
#endif
    const int n=(int)merged.edge.size();
    if((int)merged.rank_score.size()!=n||(int)merged.recommended.size()!=n||
       (int)merged.near_win.size()!=n||(int)merged.near_margin.size()!=n||
       (int)merged.near_known.size()!=n||(int)merged.near_exact.size()!=n)
        return false;
    if(merged.recommended_count<0||merged.recommended_count>merged.primary_count||
       merged.primary_count>merged.deferred_safe_end||merged.deferred_safe_end>n)
        return false;
    for(int i=0;i<n;i++){
        if(i<merged.recommended_count){
            if(!merged.recommended[i]) return false;
        }else if(merged.recommended[i]){
            return false;
        }
    }
    bool is_rep[60]={0};
    int rep_stage[60];
    for(int e=0;e<60;e++) rep_stage[e]=4;
    for(int i=0;i<n;i++){
        int e=merged.edge[i];
        if(e<0||e>=ecnt||b.edge_used(e)||is_rep[e]) return false;
        is_rep[e]=true;
        rep_stage[e]=root_symmetry_candidate_stage(merged,i);
    }
    bool original_seen[60]={0};
    for(int i=0;i<(int)original.edge.size();i++){
        int e=original.edge[i];
        if(e<0||e>=ecnt||b.edge_used(e)||original_seen[e]) return false;
        original_seen[e]=true;
        int rep=(int)representative[e];
        if(rep<0||rep>=ecnt||!is_rep[rep]) return false;
        // 合并后的代表只能被提前到同级或更早开放，不能被推迟。
        if(rep_stage[rep]>root_symmetry_candidate_stage(original,i)) return false;
        if(rep!=e){
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
            if(!root_symmetry_successors_canonical_equivalent(b,player,e,rep)) return false;
#else
            if(!root_symmetry_actions_equivalent(b,player,e,rep,stabilizer)) return false;
#endif
        }
    }
    for(int e=0;e<ecnt;e++){
        if(!original_seen[e]&&representative[e]!=(unsigned char)e) return false;
    }
    return n<=(int)original.edge.size();
}

bool root_symmetry_merge_candidates(
    const Board &b,int player,OrderedCandidates &cand,
    unsigned char representative[60],unsigned char rave_representative[60],
    unsigned char class_size[60],RootSymmetryMergeStats &stats
){
    for(int e=0;e<60;e++){
        representative[e]=(unsigned char)e;
        rave_representative[e]=(unsigned char)e;
        class_size[e]=1;
    }
    stats=RootSymmetryMergeStats();
    stats.original_count=(int)cand.edge.size();
    stats.merged_count=stats.original_count;

#if !ENABLE_ROOT_SYMMETRY_MERGE
    (void)b;(void)player;
    return false;
#else
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
    if(__builtin_popcountll(b.used)>=ROOT_SCORE_CANONICAL_SYMMETRY_MAX_USED_EDGES) return false;
    // root Node::init 已经先确定性吃完立即得分序列；若仍有 gain，保守不做根剪枝。
    if(b.best_good_edge()!=NIL||cand.edge.size()<2) return false;
#else
    if(__builtin_popcountll(b.used)>=ROOT_SYMMETRY_MAX_USED_EDGES) return false;
    // V7.3.1 fallback：仅前4步零得分局面。
    if(b.score[0]!=0||b.score[1]!=0||b.own[0]!=0u||b.own[1]!=0u) return false;
    if(b.best_good_edge()!=NIL||cand.edge.size()<2) return false;
#endif

    vector<int> stabilizer=root_symmetry_stabilizer(b,player);
    stats.stabilizer_size=(int)stabilizer.size();
#if !ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
    if(stabilizer.size()<2) return false;
#endif

    OrderedCandidates original=cand;
    struct SymClass{
        vector<int> member_idx;
        int orbit_key=-1;
        RootSymFutureKey successor_key;
        bool has_successor_key=false;
        int first_idx=0;
        int stage=3;
        int representative_edge=NIL;
        double rank_score=-1.0;
        unsigned char recommended=0;
        double near_win=0.5,near_margin=0.0;
        unsigned char near_known=0,near_exact=0;
    };
    vector<SymClass> classes;
    classes.reserve(original.edge.size());

    for(int i=0;i<(int)original.edge.size();i++){
        int e=original.edge[i];
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
        bool mergeable=(e>=0&&e<ecnt&&!b.edge_used(e));
        RootSymFutureKey successor_key;
        if(mergeable) successor_key=root_symmetry_successor_canonical_key(b,player,e);
#else
        bool mergeable=root_symmetry_quiet_safe(b,e);
        int orbit=e;
        if(mergeable){
            for(int sym:stabilizer) orbit=min(orbit,g_root_sym_edge[sym][e]);
        }
#endif

        int ci=NIL;
        if(mergeable){
            for(int k=0;k<(int)classes.size();k++){
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
                if(!classes[k].has_successor_key||
                   !root_sym_future_key_equal(classes[k].successor_key,successor_key)) continue;
#else
                if(classes[k].orbit_key!=orbit) continue;
                int j=classes[k].member_idx.front();
                if(!root_symmetry_near_metadata_compatible(original,i,j)) continue;
                if(!root_symmetry_actions_equivalent(
                       b,player,e,classes[k].representative_edge,stabilizer)) continue;
#endif
                ci=k;break;
            }
        }
        if(ci==NIL){
            SymClass cl;
            cl.member_idx.push_back(i);
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
            cl.has_successor_key=mergeable;
            if(mergeable) cl.successor_key=successor_key;
            cl.orbit_key=60+i;
#else
            cl.orbit_key=mergeable?orbit:(60+i);
#endif
            cl.first_idx=i;
            cl.stage=root_symmetry_candidate_stage(original,i);
            cl.representative_edge=e;
            cl.rank_score=original.rank_score[i];
            cl.recommended=original.recommended[i];
            cl.near_win=original.near_win[i];
            cl.near_margin=original.near_margin[i];
            cl.near_known=original.near_known[i];
            cl.near_exact=original.near_exact[i];
            classes.push_back(std::move(cl));
        }else{
            SymClass &cl=classes[ci];
            cl.member_idx.push_back(i);
            cl.stage=min(cl.stage,root_symmetry_candidate_stage(original,i));
            cl.rank_score=max(cl.rank_score,original.rank_score[i]);
            cl.recommended=(unsigned char)(cl.recommended||original.recommended[i]);
        }
    }

    stable_sort(classes.begin(),classes.end(),[](const SymClass &lhs,const SymClass &rhs){
        if(lhs.stage!=rhs.stage) return lhs.stage<rhs.stage;
        return lhs.first_idx<rhs.first_idx;
    });

    OrderedCandidates merged;
    for(const SymClass &cl:classes){
        int rep=cl.representative_edge;
        merged.edge.push_back(rep);
        merged.rank_score.push_back(cl.rank_score);
        merged.recommended.push_back(cl.recommended);
        merged.near_win.push_back(cl.near_win);
        merged.near_margin.push_back(cl.near_margin);
        merged.near_known.push_back(cl.near_known);
        merged.near_exact.push_back(cl.near_exact);
        if(cl.stage==0) merged.recommended_count++;
        if(cl.stage<=1) merged.primary_count++;
        if(cl.stage<=2) merged.deferred_safe_end++;
        int sz=(int)cl.member_idx.size();
        class_size[rep]=(unsigned char)clamp(sz,1,60);
        for(int idx:cl.member_idx){
            int member=original.edge[idx];
            representative[member]=(unsigned char)rep;
#if ENABLE_ROOT_SCORE_CANONICAL_SYMMETRY_PRUNING
            // 只有 parent stabilizer 真正把 member 映到 rep 时才沿用旧 RAVE 对称聚合。
            // 额外 successor-canonical 去重只减少根分支，不把 AMAF 样本跨非父对称动作混合。
            if(root_symmetry_actions_equivalent_future(b,player,member,rep,stabilizer))
                rave_representative[member]=(unsigned char)rep;
#else
            rave_representative[member]=(unsigned char)rep;
#endif
        }
    }

#if ROOT_SYMMETRY_RUNTIME_VALIDATE
    if(!root_symmetry_validate_merged_candidates(
           b,player,original,merged,representative,stabilizer)){
        for(int e=0;e<60;e++){
            representative[e]=(unsigned char)e;
            rave_representative[e]=(unsigned char)e;
            class_size[e]=1;
        }
        cand=std::move(original);
        stats.merged_count=stats.original_count;
        return false;
    }
#endif

    if(merged.edge.size()>=original.edge.size()){
        for(int e=0;e<60;e++){
            representative[e]=(unsigned char)e;
            rave_representative[e]=(unsigned char)e;
            class_size[e]=1;
        }
        return false;
    }

    stats.active=true;
    stats.merged_count=(int)merged.edge.size();
    stats.merged_actions=stats.original_count-stats.merged_count;
    cand=std::move(merged);
    return true;
#endif
}

struct RootSymmetryPlan{
    bool active=false;
    unsigned char representative[60]{};
    unsigned char rave_representative[60]{};
    unsigned char class_size[60]{};
    int stabilizer_size=1;
    int original_count=0;
    int merged_count=0;

    void reset(){
        active=false;
        stabilizer_size=1;
        original_count=0;
        merged_count=0;
        for(int e=0;e<60;e++){
            representative[e]=(unsigned char)e;
            rave_representative[e]=(unsigned char)e;
            class_size[e]=1;
        }
    }
};

static RootSymmetryPlan g_root_symmetry_plan;


// ====================== V4.3 未来长链数预测与计划锁定 ======================

int sampled_quiet_safe_edge(const Board &b,int player){
    const int K=max(1,(int)ROLLOUT_SHAPE_TOPK);
    pair<double,int> top[8];
    int topn=0,any=NIL,cnt=0;
    unsigned long long mask=b.free_mask()&~b.good_mask&~b.bad_mask;
    while(mask){
        int e=__builtin_ctzll(mask);mask&=mask-1;
        double score=quick_shape_move_score(b,player,e)+rnd(0,1000)/1000.0*0.35;
        cnt++;if(rnd(1,cnt)==1) any=e;
        int pos=topn;
        if(topn<min(K,8)) topn++;
        else{
            pos=topn-1;
            if(score<top[pos].first-1e-12||(fabs(score-top[pos].first)<=1e-12&&e>top[pos].second)) continue;
        }
        while(pos>0&&(score>top[pos-1].first+1e-12||(fabs(score-top[pos-1].first)<=1e-12&&e<top[pos-1].second))){
            if(pos<topn) top[pos]=top[pos-1];
            pos--;
        }
        top[pos]={score,e};
    }
    if(cnt==0) return NIL;
    if(rnd(1,100)<=65&&topn>0) return top[rnd(0,topn-1)].second;
    return any;
}

FutureChainEstimate estimate_future_chains(const Board &board,int player_to_move,
                                           int root_player,int samples,int target_parity,
                                           const chrono::steady_clock::time_point *deadline){
    (void)target_parity;
    FutureChainEstimate ans;
    samples=max(samples,1);
    double sumLong=0.0,sumMargin=0.0,sumShort=0.0,sumLoops=0.0;
    double sumMarginParity[2]={0.0,0.0};
    int cntParity[2]={0,0};

    for(int sample=0;sample<samples;sample++){
        if(local_deadline_up(deadline,0.035)) break;
        Board b=board;
        int now=player_to_move;
        bool failed=false;

        for(int guard=0;guard<70;guard++){
            if(local_deadline_up(deadline,0.035)){failed=true;break;}
            int q=count_quiet_safe_edges(b);
            if(q==0) break;
            int e=sampled_quiet_safe_edge(b,now);
            if(e==NIL){failed=true;break;}
            now=b.do_action(now,e);
        }
        if(failed||count_quiet_safe_edges(b)>0) continue;
        // 安全补全理论上不会产生三边盒；保护异常/输入中已有打开组件的情况。
        if(b.best_good_edge()!=NIL) continue;

        // 组件统计和精确价值均直接复用 LateExact 的同一套拓扑，避免旧 ExtLoonyState
        // 与求解器识别边界不一致，导致“能精确求值但采样统计被丢弃”。
        LateExact::ull exact_used=LateExact::board_to_exact_mask(b);
        LateExact::ComponentList exact_comps;
        bool has_short=false;
        if(!LateExact::extract_extended_loony(exact_used,exact_comps,&has_short)) continue;
        int future_value=0,theory_kind=LateExact::THEORY_STATE_NONE;
        if(!LateExact::theory_value_mask(exact_used,future_value,&theory_kind)||
           theory_kind!=LateExact::THEORY_STATE_UNOPENED) continue;

        int k=0,short_cnt=0,loop_cnt=0;
        for(const auto &cp:exact_comps){
            if(cp.loop) loop_cnt++;
            else if(cp.len<=2) short_cnt++;
            else k++;
        }
        k=clamp(k,0,25);
        int diff=b.score[root_player]-b.score[root_player^1];
        // future_value 是 now（当前 opener）的未来净优势。
        double finalMargin=(now==root_player)?(diff+future_value):(diff-future_value);

        ans.valid_samples++;
        ans.probability[k]+=1.0;
        ans.min_long=min(ans.min_long,k);
        ans.max_long=max(ans.max_long,k);
        sumLong+=k;
        sumMargin+=finalMargin;
        sumShort+=short_cnt;
        sumLoops+=loop_cnt;
        sumMarginParity[k&1]+=finalMargin;
        cntParity[k&1]++;
    }

    if(ans.valid_samples<=0){
        ans.min_long=0;ans.max_long=0;
        return ans;
    }

    double inv=1.0/ans.valid_samples;
    int mode=0;
    double modeP=-1.0,entropy=0.0;
    for(int k=0;k<=25;k++){
        ans.probability[k]*=inv;
        double p=ans.probability[k];
        if(p>modeP+1e-15){modeP=p;mode=k;}
        if(p>0.0) entropy-=p*log(p);
    }
    ans.mode_long=mode;
    ans.expected_long=sumLong*inv;
    ans.p_even=0.0;
    for(int k=0;k<=25;k+=2) ans.p_even+=ans.probability[k];
    ans.p_odd=1.0-ans.p_even;
    ans.expected_margin=sumMargin*inv;
    ans.expected_short_chains=sumShort*inv;
    ans.expected_loops=sumLoops*inv;
    if(cntParity[0]>0) ans.expected_margin_even=sumMarginParity[0]/cntParity[0];
    if(cntParity[1]>0) ans.expected_margin_odd=sumMarginParity[1]/cntParity[1];
    ans.uncertainty=clamp(entropy/log(26.0),0.0,1.0);
    ans.reliable=(ans.valid_samples>=max(4,(int)ceil(samples*CHAIN_PLAN_MIN_VALID_RATIO)));
    return ans;
}

FutureChainEstimate refresh_chain_plan(const Board &board,int player,int samples,
                                       const chrono::steady_clock::time_point *deadline){
    ChainPlanState &plan=g_chain_plan[player];
    int baseParity=default_long_chain_parity(player);
    int probeParity=plan.initialized?plan.target_parity:baseParity;
    FutureChainEstimate est=estimate_future_chains(board,player,player,samples,probeParity,deadline);

    if(!plan.initialized){
        plan.initialized=true;
        plan.target_parity=baseParity;
        plan.preferred_long=-1;
        plan.confidence=0.5;
        plan.expected_margin=est.expected_margin;
    }

    if(est.reliable){
        int cur=plan.target_parity,opp=cur^1;
        double p[2]={est.p_even,est.p_odd};
        double m[2]={est.expected_margin_even,est.expected_margin_odd};

        // 首次建立方向时仍以传统长链法则为大方向；只有相反奇偶在概率和收益上都明显更好才覆盖。
        if(plan.updates==0&&cur==baseParity&&
           p[opp]>=0.62&&m[opp]>-1e90&&m[cur]>-1e90&&
           m[opp]>=m[cur]+CHAIN_PLAN_INITIAL_OVERRIDE_MARGIN){
            plan.target_parity=opp;
        }else if(plan.updates>0){
            cur=plan.target_parity;opp=cur^1;
            int q=count_quiet_safe_edges(board);
            // V4.3：接近残局时，不允许只因奇偶概率高就换向；必须有明确的最终格差收益。
            bool probSwitch=(q>SAFE_PHASE_FORECAST_MAX_QUIET&&
                             p[opp]>=CHAIN_PLAN_SWITCH_PROB);
            double needMargin=(q<=SAFE_PHASE_FORECAST_MAX_QUIET)?
                              CHAIN_PLAN_SWITCH_MARGIN+0.50:
                              CHAIN_PLAN_SWITCH_MARGIN;
            bool marginSwitch=(m[opp]>-1e90&&m[cur]>-1e90&&
                               m[opp]>=m[cur]+needMargin);
            if(probSwitch||marginSwitch) plan.target_parity=opp;
        }

        int target=plan.target_parity;
        int bestK=-1;double bestP=-1.0;
        for(int k=0;k<=25;k++) if((k&1)==target){
            if(est.probability[k]>bestP){bestP=est.probability[k];bestK=k;}
        }
        plan.preferred_long=bestK;
        plan.confidence=(target==0)?est.p_even:est.p_odd;
        double mt=(target==0)?est.expected_margin_even:est.expected_margin_odd;
        plan.expected_margin=(mt>-1e90)?mt:est.expected_margin;
    }
    plan.updates++;
    return est;
}

bool exact_loony_bridge_after_move(const Board &board,int player,int e,
                                   int root_player,double &final_margin){
    final_margin=0.0;
    if(e==NIL||board.edge_used(e)||board.good_edge_check(e)||board.bad_edge_check(e)) return false;
    Board nb=board;
    int next=nb.do_action(player,e);

    // 不再限定为“无 capture 的 unopened 状态”；若一步后进入 opened 1/2/long-chain/loop，
    // 同样由统一 oracle 精确评价。
    LateExact::TheoryResult tr=LateExact::solve_theory(nb,false);
    if(!tr.exact) return false;
    int diff=nb.score[root_player]-nb.score[root_player^1];
    final_margin=(next==root_player)?(diff+tr.value):(diff-tr.value);
    return true;
}

double root_chain_plan_move_score(const Board &board,int player,int e,
                                  const FutureChainEstimate &baseline,int samples,
                                  bool &exact_bridge,double &exact_margin,
                                  const chrono::steady_clock::time_point *deadline){
    exact_bridge=exact_loony_bridge_after_move(board,player,e,player,exact_margin);
    if(exact_bridge){
        // 精确桥接已经包含比分和 v(G)，压缩到温和的先验区间；候选排序另有额外奖励。
        return clamp(exact_margin/4.0,-2.0,2.0);
    }

    Board nb=board;
    int next=nb.do_action(player,e);
    int target=g_chain_plan[player].initialized?
               g_chain_plan[player].target_parity:default_long_chain_parity(player);
    FutureChainEstimate after=estimate_future_chains(nb,next,player,samples,target,deadline);
    if(after.valid_samples<=0) return 0.0;

    double pBefore=(target==0)?baseline.p_even:baseline.p_odd;
    double pAfter=(target==0)?after.p_even:after.p_odd;
    int q=count_quiet_safe_edges(board);
    double parityW=(q>=15)?1.80:((q>=8)?0.95:0.25);
    double marginW=(q>=15)?0.16:((q>=8)?0.38:0.78);
    double shortW=(q>=15)?0.30:((q>=8)?0.42:0.58);
    double score=0.0;
    score+=parityW*(pAfter-pBefore);
    score+=marginW*(after.expected_margin-baseline.expected_margin);
    score-=shortW*(after.expected_short_chains-baseline.expected_short_chains);
    score-=0.22*(after.uncertainty-baseline.uncertainty);

    int pref=g_chain_plan[player].preferred_long;
    if(pref>=0&&pref<=25){
        score+=0.30*(after.probability[pref]-baseline.probability[pref]);
    }
    // 采样有效率过低时只保留一半影响，避免偶发识别失败放大噪声。
    if(!after.reliable) score*=0.5;
    return clamp(score,-2.5,2.5);
}


// -------------------- V6 严格理论兼容接口 --------------------
// 这些接口只做语义分流，唯一权威来源仍是 LateExact::solve_theory。
// 不再保留旧版独立 Allcock/BoxesZero 状态与价值公式，避免双重实现漂移。
constexpr double THEORY_UNKNOWN=-1.0;

int allcock_opener_action(const Board &board,int player){
    (void)player;
    LateExact::TheoryResult tr=LateExact::solve_theory(board,true);
    if(!tr.exact||tr.kind!=LateExact::THEORY_STATE_UNOPENED||!tr.action_proven) return NIL;
    return tr.edge;
}

int extended_opener_action(const Board &board,int player){
    return allcock_opener_action(board,player);
}

int allcock_controller_action(const Board &board,int player){
    (void)player;
    LateExact::TheoryResult tr=LateExact::solve_theory(board,true);
    if(!tr.exact||tr.kind!=LateExact::THEORY_STATE_OPENED||!tr.action_proven) return NIL;
    return tr.edge;
}

int allcock_action(const Board &board,int player){
    (void)player;
    LateExact::TheoryResult tr=LateExact::solve_theory(board,true);
    if(!tr.exact||!tr.action_proven) return NIL;
    return tr.edge;
}

[[maybe_unused]] double allcock_terminal_eval(const Board &board,int curr_player){
    LateExact::TheoryResult tr=LateExact::solve_theory(board,false);
    if(!tr.exact) return THEORY_UNKNOWN;
    int score_margin=board.score[curr_player]-board.score[curr_player^1];
    int final_margin=score_margin+tr.value;
    return (final_margin>0)?0.0:1.0;
}

[[maybe_unused]] double theory_terminal_eval(Board board,int curr_player,bool allow_forced_walk=true){
    int winner=board.get_winner();
    if(winner!=NIL) return (winner==curr_player)?0.0:1.0;

    LateExact::TheoryResult direct=LateExact::solve_theory(board,false);
    if(direct.exact){
        int final_margin=board.score[curr_player]-board.score[curr_player^1]+direct.value;
        return (final_margin>0)?0.0:1.0;
    }
    if(!allow_forced_walk) return THEORY_UNKNOWN;

    int now=curr_player;
    for(int step=0;step<80;step++){
        int action=allcock_action(board,now);
        if(action==NIL) return THEORY_UNKNOWN;
        if(!board.good_edge_check(action)&&board.bad_edge_check(action)&&has_safe_edge(board))
            return THEORY_UNKNOWN;
        now=board.do_action(now,action);
        winner=board.get_winner();
        if(winner!=NIL) return (winner==curr_player)?0.0:1.0;

        LateExact::TheoryResult tr=LateExact::solve_theory(board,false);
        if(tr.exact){
            int now_margin=board.score[now]-board.score[now^1]+tr.value;
            int theory_winner=(now_margin>0)?now:(now^1);
            return (theory_winner==curr_player)?0.0:1.0;
        }
    }
    return THEORY_UNKNOWN;
}

// -------------------- 根理论低成本入口筛选 --------------------
// 该筛选只验证扩展链环终局的必要条件，不负责识别具体组件，也不计算 v(G)。
// 若返回 false，则局面必定仍含普通前中盘结构，可以安全跳过完整理论：
//   1. 尚未占有的盒子必须至少已有两条边；
//   2. 通过未画内部边连接其他未占盒子的度数不得超过 2；
//   3. 不得存在“既不立即得分、也不制造三边盒”的 quiet-safe edge。
// opener 的剩余边均为 bad edge；controller 状态还允许 good edge。
struct TheoryPrefilterInfo{
    bool possible=false;
    int live_boxes=0;
    int two_edge_boxes=0;
    int three_edge_boxes=0;
    int capture_edges=0;
    int opening_edges=0;
    int quiet_safe_edges=0;
};

TheoryPrefilterInfo analyze_theory_entry(const Board &board){
    TheoryPrefilterInfo a;
    if(board.get_winner()!=NIL||board.is_end()){
        a.possible=true;
        return a;
    }

#if !ENABLE_THEORY_PREFILTER
    a.possible=true;
    return a;
#else
    for(int b=0;b<25;b++){
        if(board.box_owned(b)) continue;
        a.live_boxes++;

        int drawn=board.count_box_id(b);
        if(drawn<2) return a;
        if(drawn==2) a.two_edge_boxes++;
        else if(drawn==3) a.three_edge_boxes++;

        int internal_free_degree=0;
        for(int k=0;k<4;k++){
            int e=boxEdge[b][k];
            int nb=boxNbr[b][k];
            if(board.edge_used(e)) continue;
            if(nb!=NIL&&!board.box_owned(nb)) internal_free_degree++;
        }
        if(internal_free_degree>2) return a;
    }

    if(a.live_boxes==0){
        a.possible=true;
        return a;
    }

    for(int e=0;e<ecnt;e++){
        if(board.edge_used(e)) continue;
        bool good=board.good_edge_check(e);
        bool bad=board.bad_edge_check(e);
        if(good) a.capture_edges++;
        if(bad) a.opening_edges++;
        if(!good&&!bad){
            a.quiet_safe_edges++;
            return a;
        }
    }

    a.possible=(a.capture_edges+a.opening_edges>0);
    return a;
#endif
}

bool theory_entry_prefilter(const Board &board){
    return analyze_theory_entry(board).possible;
}

int forced_theory_action(const Board &board,int player,bool include_priority=true){
#if ENABLE_ROOT_ONLY_THEORY
    if(theory_entry_prefilter(board)){
        int e=allcock_action(board,player);
        if(e!=NIL){
            if(!board.good_edge_check(e)&&board.bad_edge_check(e)&&has_safe_edge(board)) return NIL;
            return e;
        }
    }
#endif
    if(include_priority){
        int e=priority_edge(board);
        if(e!=NIL) return e;
    }
    return NIL;
}


struct DFSKey{
    unsigned long long used;
    unsigned int own0,own1;
    int player;
    bool operator==(const DFSKey &o)const{return used==o.used&&own0==o.own0&&own1==o.own1&&player==o.player;}
};
struct DFSHash{
    size_t operator()(const DFSKey &k)const{
        auto split=[](unsigned long long x){
            x+=0x9e3779b97f4a7c15ull;
            x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
            x=(x^(x>>27))*0x94d049bb133111ebull;
            return x^(x>>31);
        };
        unsigned long long h=split(k.used)^split(((unsigned long long)k.own0<<32)|k.own1)^split(k.player);
        return (size_t)h;
    }
};
unordered_map<DFSKey,unsigned char,DFSHash> dfs_memo;

bool dfs_solve(Board &board,int player,bool cat=false){
    DFSKey key{board.used,board.own[0],board.own[1],player};
    if(!cat){
        auto it=dfs_memo.find(key);
        if(it!=dfs_memo.end()) return it->second;
    }
    auto finish=[&](bool v){
        if(!cat) dfs_memo[key]=(unsigned char)v;
        return v;
    };
    vector<int> vec;
    while(true){
        int res=priority_edge(board);
        if(res==NIL) break;
        board.do_action(player,res);
        vec.push_back(res);
    }
    bool tag=false;
    bool can_sac=control_dc(board);
    if(can_sac){
        Graph g(board);
        int sac_edge=g.get_c2(true);
        if(sac_edge==NIL) sac_edge=g.get_c4(true);
        if(sac_edge!=NIL){
            board.do_action(player,sac_edge);
            if(!dfs_solve(board,player^1)){
                if(cat) board.predict_edge=sac_edge;
                tag=true;
            }
            board.undo_action(player,sac_edge);
        }
    }
    if(tag){
        for(int i=(int)vec.size()-1;i>=0;i--) board.undo_action(player,vec[i]);
        return finish(true);
    }
    while(true){
        int res=board.first_good_edge();
        if(res==NIL) break;
        if(cat&&board.predict_edge==NIL) board.predict_edge=res;
        board.do_action(player,res);
        vec.push_back(res);
    }
    if(board.get_winner()!=-1){
        int winner=board.get_winner();
        for(int i=(int)vec.size()-1;i>=0;i--) board.undo_action(player,vec[i]);
        return finish(winner==player);
    }
    vector<int> edges=dfs_edge(board);
    for(int e:edges){
        board.do_action(player,e);
        if(!dfs_solve(board,player^1)){
            tag=true;
            if(cat&&board.predict_edge==NIL) board.predict_edge=e;
        }
        board.undo_action(player,e);
        if(tag) break;
    }
    for(int i=(int)vec.size()-1;i>=0;i--) board.undo_action(player,vec[i]);
    return finish(tag);
}

int predict_winner(Board &board,int player){
    board.predict_edge=NIL;
    if(dfs_solve(board,player,true)) return player;
    return player^1;
}


const int EXACT_INF=1000000000;
const int EXACT_WIN=10000000;

struct ExactAnalysis{
    int rem=0,safe_cnt=0,quiet_safe_cnt=0,capture_cnt=0,root_cand=0;
    bool components_recognized=false;
    bool allcock_solvable=false;
    bool opened_component=false;
    bool near_loony=false;
    bool tactical_position=false;
    bool win_threshold_near=false;
};

bool exact_component_ok(const Board &board,const Graph &g){
    bool has=0;
    for(auto &c:g.chains){
        if(c.typ<0) return false;
        if(c.typ==0&&c.len>2) return false;

        if(c.len==2&&c.typ==1){
            has=1;
        }
        else if(c.len==4&&c.typ==2&&c.is_cycle(board)){
            // 4-loop 必须是真四环；否则 exact solver 触发过宽，容易浪费时间。
            has=1;
        }
        else if(c.typ==1&&c.len>=3){
            has=1;
        }
        else if(c.typ==2&&c.len>=4&&(c.len%2==0)&&c.is_cycle(board)){
            // 普通 loop 同样要求闭合且偶数长度。
            has=1;
        }
        else if(c.len==1&&c.typ<=1){
            has=1;
        }
        else{
            return false;
        }
    }
    return has;
}

ExactAnalysis exact_analyze(const Board &board){
    ExactAnalysis a;
    for(int e=0;e<ecnt;e++) if(!board.edge_used(e)){
        a.rem++;
        bool good=board.good_edge_check(e);
        bool bad=board.bad_edge_check(e);
        if(!bad) a.safe_cnt++;
        if(good) a.capture_cnt++;
        if(!good&&!bad) a.quiet_safe_cnt++;
    }

    Graph g(board);
    GraphInfo inf=g.info();

    // 权威理论识别统一来自 LateExact oracle，同时覆盖 unopened、opened 与边界 forced 1-chain。
    LateExact::TheoryResult theory;
    if(theory_entry_prefilter(board)) theory=LateExact::solve_theory(board,false);
    bool exact_theory=theory.exact;
    int exact_theory_size=exact_theory?(25-board.score[0]-board.score[1]):0;

    a.components_recognized=exact_component_ok(board,g)||exact_theory;

    vector<int> cand=unique_edge(board);
    a.root_cand=(int)cand.size();
    if(a.capture_cnt>0) a.root_cand=max(1,a.capture_cnt);

    // oracle 成功即为严格可解；旧 Graph 识别只保留为复杂残局的补充触发器。
    a.allcock_solvable =
        exact_theory ||
        (a.safe_cnt==0&&exact_component_ok(board,g)&&(inf.c2+inf.c4+inf.long_chain+inf.loop>0));

    a.opened_component=
        (exact_theory&&(theory.kind==LateExact::THEORY_STATE_OPENED||
                        theory.kind==LateExact::THEORY_STATE_FORCED_ONE)) ||
        (a.capture_cnt>0&&
         (g.get_c35()!=NIL||g.get_c13()!=NIL||inf.long_chain||inf.loop||inf.c2||inf.c4));

    a.near_loony=
        exact_theory ||
        (a.safe_cnt<=2&&exact_component_ok(board,g)&&(inf.c2+inf.c4+inf.long_chain+inf.loop>0));

    a.tactical_position=
        a.capture_cnt>0||
        a.safe_cnt==0||
        exact_theory||
        (inf.c2+inf.c4+inf.long_chain+inf.loop>0);

    int mx=max(board.score[0],board.score[1]);
    int loony_potential=max(inf.loony_value,exact_theory_size);
    a.win_threshold_near=(mx+loony_potential+a.capture_cnt>=13);

    return a;
}

bool should_exact_solver(const Board &board){
    ExactAnalysis a=exact_analyze(board);
    // 原 no-safe 精确入口保留。
    if(a.allcock_solvable) return true;
    if(a.safe_cnt==0&&a.components_recognized) return true;
    if(a.safe_cnt==0&&a.root_cand>0&&a.root_cand<=4&&a.tactical_position) return true;
    if(a.safe_cnt==0&&a.win_threshold_near&&a.tactical_position) return true;

    // V4.3：最后一两条普通安全边会决定谁成为 opener。结构已经接近二度图时，
    // 允许 ExactSolver 提前把安全步和后续 chain/loop 一起搜索；超时仍回退 MCTS。
    if(a.capture_cnt==0&&a.quiet_safe_cnt>0&&
       a.quiet_safe_cnt<=EXACT_NEAR_SAFE_LIMIT){
        ShapeInfo sh=analyze_shape(board);
        if((a.near_loony||a.components_recognized)||
           (sh.distance_to_loony<=6&&sh.branch_nodes<=2)) return true;
    }
    return false;
}

#if ENABLE_K2_EXACT_TT
struct ExactTTKey{
    unsigned long long used=0;
    unsigned short meta=0; // score0[0..4], score1[5..9], player[10]
    bool operator==(const ExactTTKey &o)const noexcept{
        return used==o.used&&meta==o.meta;
    }
};

struct ExactTTKeyHash{
    size_t operator()(const ExactTTKey &k)const noexcept{
        auto split=[](unsigned long long x){
            x+=0x9e3779b97f4a7c15ull;
            x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
            x=(x^(x>>27))*0x94d049bb133111ebull;
            return x^(x>>31);
        };
        return (size_t)(split(k.used)^split((unsigned long long)k.meta+0x243f6a8885a308d3ull));
    }
};

struct ExactTTEntry{
    int lo=-EXACT_INF;
    int hi= EXACT_INF;
    signed char best_canon=-1;
};

struct ExactCanonInfo{
    ExactTTKey key;
    unsigned char sym=0; // 当前朝向 -> canonical 朝向
};

struct ExactSolver{
    int root,best_edge,nodes;
    bool timeout;
    chrono::steady_clock::time_point deadline;
    unordered_map<ExactTTKey,ExactTTEntry,ExactTTKeyHash> memo;
    unsigned long long tt_hits=0,tt_cuts=0,tt_move_uses=0,d4_nonidentity=0;

    bool time_up(){
        if(national_cancelled()){timeout=true;return true;}
        if((nodes&1023)!=0) return false;
        if(chrono::steady_clock::now()>deadline){timeout=true;return true;}
        return false;
    }

    int eval(const Board &b)const{
        // 与 K1 原 ExactSolver 完全相同：胜负优先、分差次之。
        int diff=b.score[root]-b.score[root^1];
        if(b.is_end()) return (diff>0?EXACT_WIN:-EXACT_WIN)+diff;
        return diff;
    }

    static unsigned short pack_score_meta(const Board &b,int player){
        unsigned int s0=(unsigned int)clamp(b.score[0],0,25);
        unsigned int s1=(unsigned int)clamp(b.score[1],0,25);
        return (unsigned short)(s0|(s1<<5)|((unsigned int)(player&1)<<10));
    }

    ExactCanonInfo canonical_info(const Board &b,int player){
        ensure_root_symmetry_maps();
        ExactCanonInfo ci;
        ci.key.meta=pack_score_meta(b,player);
        if(!g_root_sym_maps_valid){
            ci.key.used=b.used;
            ci.sym=0;
            return ci;
        }

        const unsigned long long full=(1ull<<60)-1ull;
        int used_cnt=__builtin_popcountll(b.used);
        bool transform_used=(used_cnt<=30);
        unsigned long long source=transform_used?b.used:(full^b.used);
        unsigned long long best=ULLONG_MAX;
        int best_sym=0;
        for(int sym=0;sym<8;sym++){
            unsigned long long t=0;
            t|=g_root_sym_byte_mask[sym][0][(source>>0)&255ull];
            t|=g_root_sym_byte_mask[sym][1][(source>>8)&255ull];
            t|=g_root_sym_byte_mask[sym][2][(source>>16)&255ull];
            t|=g_root_sym_byte_mask[sym][3][(source>>24)&255ull];
            t|=g_root_sym_byte_mask[sym][4][(source>>32)&255ull];
            t|=g_root_sym_byte_mask[sym][5][(source>>40)&255ull];
            t|=g_root_sym_byte_mask[sym][6][(source>>48)&255ull];
            t|=g_root_sym_byte_mask[sym][7][(source>>56)&255ull];
            if(!transform_used) t=full^t;
            if(t<best){best=t;best_sym=sym;}
        }
        ci.key.used=best;
        ci.sym=(unsigned char)best_sym;
        if(best_sym!=0) d4_nonidentity++;
        return ci;
    }

    vector<int> ordered_moves(const Board &b,int tt_move=NIL)const{
        vector<pair<int,int>> v;
        v.reserve(60);
        for(int e=0;e<ecnt;e++) if(!b.edge_used(e)){
            int g=b.gain_edge(e),pri=0;
            if(g>0) pri=100000+g*1000;
            else if(!b.bad_edge_check(e)) pri=50000;
            else pri=1000;
            int adj2=0,adj3=0;
            for(int i=0;i<edgeBoxCnt[e];i++){
                int box=edgeBox[e][i];
                if(box!=NIL&&!b.box_owned(box)){
                    int c=b.count_box_id(box);
                    adj2+=(c==2);
                    adj3+=(c==3);
                }
            }
            pri-=adj2*100+adj3*10;
            v.push_back({-pri,e});
        }
        sort(v.begin(),v.end());
        vector<int> res;
        res.reserve(v.size());
        for(auto &p:v) res.push_back(p.second);

        // TT best move 只改变搜索顺序，不删除动作、不改变最终 minimax 值。
        if(tt_move!=NIL&&!b.edge_used(tt_move)){
            auto it=find(res.begin(),res.end(),tt_move);
            if(it!=res.end()&&it!=res.begin()) rotate(res.begin(),it,it+1);
        }
        return res;
    }

    int tt_move_from_entry(const ExactCanonInfo &ci,const ExactTTEntry &en,const Board &b){
        if(en.best_canon<0||en.best_canon>=60) return NIL;
        int e=g_root_sym_inv_edge[ci.sym][(unsigned char)en.best_canon];
        if(e<0||e>=ecnt||b.edge_used(e)) return NIL;
        tt_move_uses++;
        return e;
    }

    void store_bound(const ExactTTKey &key,int val,int alpha0,int beta0,int best_canon){
        auto it=memo.find(key);
        if(it==memo.end()){
            if(memo.size()>=(size_t)K2_EXACT_TT_LIMIT) return;
            it=memo.emplace(key,ExactTTEntry()).first;
        }
        ExactTTEntry &en=it->second;

        if(val<=alpha0){
            en.hi=min(en.hi,val); // fail-low => upper bound
        }else if(val>=beta0){
            en.lo=max(en.lo,val); // fail-high => lower bound
        }else{
            en.lo=en.hi=val;      // full-window exact value
        }
        if(best_canon>=0&&best_canon<60) en.best_canon=(signed char)best_canon;

        // 理论上严格搜索不会产生交叉边界；防御性地退化成本次值，禁止坏 TT 扩散。
        if(en.lo>en.hi){
            en.lo=en.hi=val;
            if(best_canon>=0&&best_canon<60) en.best_canon=(signed char)best_canon;
        }
    }

    int dfs(Board &b,int player,int alpha,int beta){
        nodes++;
        if(time_up()) return 0;
        if(b.is_end()) return eval(b);

        ExactCanonInfo ci=canonical_info(b,player);
        const int alpha0=alpha,beta0=beta;
        int tt_move=NIL;
        auto it=memo.find(ci.key);
        if(it!=memo.end()){
            tt_hits++;
            ExactTTEntry &en=it->second;
            tt_move=tt_move_from_entry(ci,en,b);
            if(en.lo==en.hi) return en.lo;
            if(en.lo>=beta){tt_cuts++;return en.lo;}
            if(en.hi<=alpha){tt_cuts++;return en.hi;}
            alpha=max(alpha,en.lo);
            beta=min(beta,en.hi);
            if(alpha>=beta){tt_cuts++;return alpha;}
        }

        vector<int> mv=ordered_moves(b,tt_move);
        if(mv.empty()) return eval(b);

        const bool maximize=(player==root);
        int best=maximize?-EXACT_INF:EXACT_INF;
        int local_best=NIL;
        for(int e:mv){
            int np=b.do_action(player,e);
            int val=dfs(b,np,alpha,beta);
            b.undo_action(player,e);
            if(timeout) return 0;

            if(local_best==NIL||(maximize?(val>best):(val<best))){
                best=val;
                local_best=e;
            }
            if(maximize){
                if(best>alpha) alpha=best;
            }else{
                if(best<beta) beta=best;
            }
            if(alpha>=beta) break;
        }

        if(local_best==NIL) return eval(b);
        int best_canon=g_root_sym_maps_valid?g_root_sym_edge[ci.sym][local_best]:local_best;
        store_bound(ci.key,best,alpha0,beta0,best_canon);
        return best;
    }

    bool solve(Board b,int player,double lim,int &ans){
        ans=NIL;
        if(lim<=0.01) return false;
        root=player;best_edge=NIL;nodes=0;timeout=false;
        tt_hits=tt_cuts=tt_move_uses=d4_nonidentity=0;
        int ms=max(1,(int)(lim*1000));
        deadline=chrono::steady_clock::now()+chrono::milliseconds(ms);
        memo.clear();
        memo.reserve(1<<20);

        // 根动作集合与 K1 完全相同；D4/TT 只作用于其后继搜索。
        vector<int> mv=ordered_moves(b);
        int best=-EXACT_INF,alpha=-EXACT_INF,beta=EXACT_INF;
        for(int e:mv){
            int np=b.do_action(player,e);
            int val=dfs(b,np,alpha,beta);
            b.undo_action(player,e);
            if(timeout){
#if ENABLE_K2_EXACT_DEBUG
                cerr<<"K2_EXACT solved=0 timeout=1 nodes="<<nodes
                    <<" tt="<<memo.size()<<" hits="<<tt_hits<<" cuts="<<tt_cuts
                    <<" ttmove="<<tt_move_uses<<" d4="<<d4_nonidentity<<'\n';
#endif
                return false;
            }
            if(val>best){best=val;best_edge=e;}
            if(best>alpha) alpha=best;
        }
        ans=best_edge;
#if ENABLE_K2_EXACT_DEBUG
        cerr<<"K2_EXACT solved="<<(ans!=NIL)<<" timeout=0 nodes="<<nodes
            <<" tt="<<memo.size()<<" hits="<<tt_hits<<" cuts="<<tt_cuts
            <<" ttmove="<<tt_move_uses<<" d4="<<d4_nonidentity
            <<" edge="<<ans<<" value="<<best<<'\n';
#endif
        return ans!=NIL;
    }
};
#else
struct ExactSolver{
    int root,best_edge,nodes;
    bool timeout;
    chrono::steady_clock::time_point deadline;
    unordered_map<DFSKey,int,DFSHash> memo;
    bool time_up(){
        if(national_cancelled()){timeout=true;return true;}
        if((nodes&1023)!=0) return false;
        if(chrono::steady_clock::now()>deadline){timeout=true;return true;}
        return false;
    }
    int eval(const Board &b)const{
        // 精确搜索一直走到 25 格全部归属，再以“胜负优先、分差次之”评价。
        int diff=b.score[root]-b.score[root^1];
        if(b.is_end()) return (diff>0?EXACT_WIN:-EXACT_WIN)+diff;
        return diff;
    }
    vector<int> ordered_moves(const Board &b)const{
        vector<pair<int,int>> v;
        v.reserve(60);
        for(int e=0;e<ecnt;e++) if(!b.edge_used(e)){
            int g=b.gain_edge(e),pri=0;
            if(g>0) pri=100000+g*1000;
            else if(!b.bad_edge_check(e)) pri=50000;
            else pri=1000;
            int adj2=0,adj3=0;
            for(int i=0;i<edgeBoxCnt[e];i++){
                int box=edgeBox[e][i];
                if(box!=NIL&&!b.box_owned(box)){
                    int c=b.count_box_id(box);
                    adj2+=(c==2);
                    adj3+=(c==3);
                }
            }
            pri-=adj2*100+adj3*10;
            v.push_back({-pri,e});
        }
        sort(v.begin(),v.end());
        vector<int> res;
        res.reserve(v.size());
        for(auto &p:v) res.push_back(p.second);
        return res;
    }
    int dfs(Board &b,int player,int alpha,int beta){
        nodes++;
        if(time_up()) return 0;
        if(b.is_end()) return eval(b);
        DFSKey key{b.used,b.own[0],b.own[1],player};
        auto it=memo.find(key);
        if(it!=memo.end()) return it->second;
        vector<int> mv=ordered_moves(b);
        if(mv.empty()) return eval(b);
        int best=(player==root?-EXACT_INF:EXACT_INF);
        bool cut=false;
        if(player==root){
            for(int e:mv){
                int np=b.do_action(player,e);
                int val=dfs(b,np,alpha,beta);
                b.undo_action(player,e);
                if(timeout) return 0;
                if(val>best) best=val;
                if(best>alpha) alpha=best;
                if(alpha>=beta){cut=true;break;}
            }
        }else{
            for(int e:mv){
                int np=b.do_action(player,e);
                int val=dfs(b,np,alpha,beta);
                b.undo_action(player,e);
                if(timeout) return 0;
                if(val<best) best=val;
                if(best<beta) beta=best;
                if(alpha>=beta){cut=true;break;}
            }
        }
        if(!cut) memo[key]=best;
        return best;
    }
    bool solve(Board b,int player,double lim,int &ans){
        ans=NIL;
        if(lim<=0.01) return false;
        root=player;best_edge=NIL;nodes=0;timeout=false;
        int ms=max(1,(int)(lim*1000));
        deadline=chrono::steady_clock::now()+chrono::milliseconds(ms);
        memo.clear();
        memo.reserve(1<<20);
        vector<int> mv=ordered_moves(b);
        int best=-EXACT_INF,alpha=-EXACT_INF,beta=EXACT_INF;
        for(int e:mv){
            int np=b.do_action(player,e);
            int val=dfs(b,np,alpha,beta);
            b.undo_action(player,e);
            if(timeout) return false;
            if(val>best){best=val;best_edge=e;}
            if(best>alpha) alpha=best;
        }
        ans=best_edge;
        return ans!=NIL;
    }
};
#endif

struct RAVEMove{
    unsigned char edge=0;
    unsigned char player=0;
};

struct RAVETrace{
    RAVEMove move[max(1,(int)ROOT_RAVE_TRACE_MOVES)];
    int count=0;
    bool open=true;
};

struct RootRAVEContext{
    bool active=false;
    int root=NIL;
    int root_player=RED;
    Board root_board;
    bool candidate[60]{};
    unsigned char representative[60]{};
    unsigned char class_size[60]{};
    bool symmetry_active=false;
    int symmetry_stabilizer_size=1;
    int symmetry_original_count=0;
    int symmetry_merged_count=0;
    int visits[60]{};
    double value_sum[60]{};
    unsigned long long traces=0;
    unsigned long long updates=0;
    unsigned long long beta_calls=0;
    double beta_sum=0.0;

    void reset(){
        active=false;
        root=NIL;
        root_player=RED;
        root_board=Board();
        memset(candidate,0,sizeof(candidate));
        for(int e=0;e<60;e++){
            representative[e]=(unsigned char)e;
            class_size[e]=1;
        }
        symmetry_active=false;
        symmetry_stabilizer_size=1;
        symmetry_original_count=0;
        symmetry_merged_count=0;
        memset(visits,0,sizeof(visits));
        memset(value_sum,0,sizeof(value_sum));
        traces=updates=beta_calls=0;
        beta_sum=0.0;
    }
};

static RootRAVEContext g_root_rave;

inline bool rave_quiet_safe_at_state(const Board &b,int e){
    return e>=0&&e<ecnt&&!b.edge_used(e)&&
           !b.good_edge_check(e)&&!b.bad_edge_check(e);
}

inline void rave_trace_stop(RAVETrace *trace){
#if ENABLE_ROOT_RAVE
    if(trace) trace->open=false;
#else
    (void)trace;
#endif
}

// 只保留“在实际执行时仍为 quiet-safe”的前缀动作。点格棋得分后不换手，
// 因此 player 必须由真实 do_action 前的行动方传入，绝不能按轨迹奇偶推断。
inline void rave_trace_record(RAVETrace *trace,const Board &b,int player,int e){
#if ENABLE_ROOT_RAVE
    if(trace==nullptr||!g_root_rave.active||!trace->open) return;
    if(!rave_quiet_safe_at_state(b,e)){
        trace->open=false;
        return;
    }
    if(trace->count>=ROOT_RAVE_TRACE_MOVES){
        trace->open=false;
        return;
    }
    trace->move[trace->count++]={
        (unsigned char)e,
        (unsigned char)player
    };
    if(trace->count>=ROOT_RAVE_TRACE_MOVES) trace->open=false;
#else
    (void)trace;(void)b;(void)player;(void)e;
#endif
}

struct SimulationResult{
    double win=0.5;     // 根玩家最终获胜为 1，否则为 0
    double margin=0.0;  // 根玩家最终净胜格差 / 25，范围 [-1,1]
};

inline SimulationResult deadline_quick_eval(const Board &b,int root_player){
    int diff=b.score[root_player]-b.score[root_player^1];
    SimulationResult r;
    // deadline 只截断最后一个样本：胜率保持中性，格差保留已确定比分。
    r.win=0.5;
    r.margin=clamp(diff/25.0,-1.0,1.0);
    return r;
}

// 尾部 Minimax 的非精确叶节点需要调用“禁用再次进入本模块”的普通 Rollout。
// 默认参数在此处统一声明，后续定义不再重复。
SimulationResult rollout(const Board &board,int curr_player,int root_player,
                         RAVETrace *trace=nullptr,bool allow_safe_minimax=true);


bool exact_cache_rollout_result(const Board &b,int player_to_move,int root_player,
                                SimulationResult &out){
    int v=0;
    if(!LateExact::cached_value_board(b,v)) return false;
    int diff=b.score[root_player]-b.score[root_player^1];
    int finalMargin=(player_to_move==root_player)?(diff+v):(diff-v);
    out.win=(finalMargin>0)?1.0:0.0;
    out.margin=clamp(finalMargin/25.0,-1.0,1.0);
    return true;
}

bool exact_loony_rollout_result(const Board &b,int player_to_move,int root_player,
                                SimulationResult &out){
    if(b.is_end()){
        int diff=b.score[root_player]-b.score[root_player^1];
        out.win=(diff>0)?1.0:0.0;
        out.margin=clamp(diff/25.0,-1.0,1.0);
        return true;
    }
    if(exact_cache_rollout_result(b,player_to_move,root_player,out)) return true;
    // 廉价必要条件先过滤绝大多数前中盘状态；随后由 LateExact 的统一 oracle
    // 同时识别 unopened 与 opened 的 1/2/long-chain/loop 终局。
    if(!theory_entry_prefilter(b)) return false;
    LateExact::TheoryResult tr=LateExact::solve_theory(b,false);
    if(!tr.exact) return false;

    int diff=b.score[root_player]-b.score[root_player^1];
    int finalMargin=(player_to_move==root_player)?(diff+tr.value):(diff-tr.value);
    out.win=(finalMargin>0)?1.0:0.0;
    out.margin=clamp(finalMargin/25.0,-1.0,1.0);
    return true;
}

struct RolloutRankedEdge{
    double score;
    int edge;
};

bool rollout_rank_better(const RolloutRankedEdge &a,const RolloutRankedEdge &b){
    if(fabs(a.score-b.score)>1e-12) return a.score>b.score;
    return a.edge<b.edge;
}

int rollout_shape_safe_edge(const Board &b,int player){
    // 先用定长数组收集 quiet-safe 候选，并一次性得到阶段数量 q。
    // 之后所有候选共用同一个 phase，避免每条候选重复扫描 60 条边。
    int candidate[60];
    int q=0;
    for(int e=0;e<ecnt;e++){
        if(b.edge_used(e)||b.good_edge_check(e)||b.bad_edge_check(e)) continue;
        candidate[q++]=e;
    }
    if(q==0) return NIL;

    const double phase=shape_phase_weight_from_quiet_count(q);
    const int topLimit=min(q,max(1,(int)ROLLOUT_SHAPE_TOPK));

    RolloutRankedEdge top[60];
    int topCount=0;

    // 蓄水池抽样：遍历结束后 randomEdge 在全部 q 条候选中严格均匀。
    int randomEdge=NIL;
    int seen=0;

    for(int i=0;i<q;i++){
        int e=candidate[i];
        seen++;
        if(rnd(1,seen)==1) randomEdge=e;

        double score=phase*quick_shape_move_score_raw(b,player,e);
        // 第一阶段保持 V6.1 的扰动幅度，避免将性能优化与策略变化混合。
        score+=rnd(0,1000)/1000.0*0.25;
        RolloutRankedEdge cur{score,e};

        if(topCount<topLimit){
            int pos=topCount++;
            while(pos>0&&rollout_rank_better(cur,top[pos-1])){
                top[pos]=top[pos-1];
                pos--;
            }
            top[pos]=cur;
        }else if(rollout_rank_better(cur,top[topLimit-1])){
            int pos=topLimit-1;
            while(pos>0&&rollout_rank_better(cur,top[pos-1])){
                top[pos]=top[pos-1];
                pos--;
            }
            top[pos]=cur;
        }
    }

    int useTop=ROLLOUT_SHAPE_PICK_PERCENT;
    if(q>=22) useTop=max(35,useTop-30);
    else if(q>=14) useTop=max(50,useTop-15);
    else if(q<=6) useTop=min(90,useTop+10);

    if(rnd(1,100)<=useTop) return top[rnd(0,topCount-1)].edge;
    return randomEdge;
}

// -------------------- Rollout 尾部小预算安全阶段 Minimax --------------------
struct RolloutSafeMiniValue{
    double win=0.5;      // 根玩家获胜概率
    double margin=0.0;   // 根玩家最终格差，单位：格
    bool exact=false;
    bool valid=false;
};

inline double rollout_safe_minimax_utility(const RolloutSafeMiniValue &v){
    return ROLLOUT_SAFE_MINIMAX_WIN_WEIGHT*(v.win-0.5)+
           ROLLOUT_SAFE_MINIMAX_MARGIN_WEIGHT*v.margin;
}

// V7.2 Alpha-Beta 使用根玩家视角的词典序分值：先比较综合 utility，
// utility 完全相同时再比较 margin。该顺序与 V7.1 Minimax 的内部平局规则一致。
struct RolloutSafeMiniScore{
    double utility=0.0;
    double margin=0.0;
};

inline RolloutSafeMiniScore rollout_safe_minimax_score(const RolloutSafeMiniValue &v){
    return {rollout_safe_minimax_utility(v),v.margin};
}

inline int rollout_safe_minimax_score_cmp(const RolloutSafeMiniScore &a,
                                           const RolloutSafeMiniScore &b){
    if(a.utility>b.utility+1e-12) return 1;
    if(a.utility<b.utility-1e-12) return -1;
    if(a.margin>b.margin+1e-12) return 1;
    if(a.margin<b.margin-1e-12) return -1;
    return 0;
}

inline RolloutSafeMiniScore rollout_safe_minimax_neg_inf(){
    return {-1e100,-1e100};
}
inline RolloutSafeMiniScore rollout_safe_minimax_pos_inf(){
    return {1e100,1e100};
}

struct RolloutSafeMiniSolver{
    enum TTBound:unsigned char{
        TT_EXACT=0,
        TT_LOWER=1,
        TT_UPPER=2
    };
    struct TTEntry{
        RolloutSafeMiniValue value;
        unsigned char bound=TT_EXACT;
    };

    int root_player;
    int nodes=0;
    bool aborted=false;
    unsigned long long ab_cutoffs=0;
    unsigned long long tt_hits=0;

#if ENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA
    unordered_map<DFSKey,TTEntry,DFSHash> memo;
#else
    unordered_map<DFSKey,RolloutSafeMiniValue,DFSHash> memo;
#endif

    explicit RolloutSafeMiniSolver(int root):root_player(root){
        memo.reserve(64);
    }

    RolloutSafeMiniValue leaf_value(const Board &b,int player_to_move){
        RolloutSafeMiniValue out;
        if(b.is_end()){
            int diff=b.score[root_player]-b.score[root_player^1];
            out.win=(diff>0)?1.0:0.0;
            out.margin=diff;
            out.exact=true;
            out.valid=true;
            return out;
        }

        SimulationResult exact;
        if(exact_loony_rollout_result(b,player_to_move,root_player,exact)){
            out.win=exact.win;
            out.margin=25.0*exact.margin;
            out.exact=true;
            out.valid=true;
            return out;
        }

        // 复杂叶节点只做极少量尾部 Rollout；使用局面确定性随机种子并恢复主 RNG，
        // 保证不同 Alpha-Beta / Minimax 分支的评估顺序不会改变外层 MCTS 随机序列。
        const int samples=max(1,(int)ROLLOUT_SAFE_MINIMAX_LEAF_SAMPLES);
        mt19937 saved_rng=rng;
        unsigned long long seed64=b.used^
            ((unsigned long long)b.own[0]<<7)^
            ((unsigned long long)b.own[1]<<33)^
            ((unsigned long long)(unsigned)player_to_move*0x9e3779b97f4a7c15ull)^
            ((unsigned long long)(unsigned)root_player*0xbf58476d1ce4e5b9ull);
        rng.seed((unsigned)(seed64^(seed64>>32)));

        double sw=0.0,sm=0.0;
        for(int i=0;i<samples;i++){
            // false：禁止尾部 Rollout 再次进入本搜索，彻底消除递归重入。
            SimulationResult r=rollout(b,player_to_move,root_player,nullptr,false);
            sw+=r.win;
            sm+=25.0*r.margin;
        }
        rng=saved_rng;

        out.win=sw/samples;
        out.margin=sm/samples;
        out.exact=false;
        out.valid=true;
        return out;
    }

#if ENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA
    // 结果等价的 Alpha-Beta：所有分值统一为根玩家视角；根玩家节点取最大，
    // 对手节点取最小。TT 使用 EXACT/LOWER/UPPER，绝不把 cutoff 值当精确值。
    RolloutSafeMiniValue dfs(const Board &b,int player_to_move,
                             RolloutSafeMiniScore alpha,
                             RolloutSafeMiniScore beta){
        if(aborted) return {};
        DFSKey key{b.used,b.own[0],b.own[1],player_to_move};
        const RolloutSafeMiniScore alpha0=alpha,beta0=beta;

        auto it=memo.find(key);
        if(it!=memo.end()){
            tt_hits++;
            const TTEntry &en=it->second;
            if(en.bound==TT_EXACT) return en.value;
            RolloutSafeMiniScore s=rollout_safe_minimax_score(en.value);
            if(en.bound==TT_LOWER&&rollout_safe_minimax_score_cmp(s,alpha)>0)
                alpha=s;
            else if(en.bound==TT_UPPER&&rollout_safe_minimax_score_cmp(s,beta)<0)
                beta=s;
            if(rollout_safe_minimax_score_cmp(alpha,beta)>=0){
                RolloutSafeMiniValue out=en.value;
                out.exact=false;
                out.valid=true;
                return out;
            }
        }

        if(++nodes>ROLLOUT_SAFE_MINIMAX_NODE_BUDGET){
            aborted=true;
            return {};
        }

        pair<double,int> moves[60];
        int move_count=0;
        for(int e=0;e<ecnt;e++){
            if(b.edge_used(e)||b.good_edge_check(e)||b.bad_edge_check(e)) continue;
            // 评分仅用于搜索顺序和稳定平局，不进入 Alpha-Beta 最终效用。
            moves[move_count++]={quick_shape_move_score_raw(b,player_to_move,e),e};
        }
        if(move_count==0){
            RolloutSafeMiniValue v=leaf_value(b,player_to_move);
            memo[key]=TTEntry{v,TT_EXACT};
            return v;
        }

        sort(moves,moves+move_count,[](const auto &a,const auto &rhs){
            if(fabs(a.first-rhs.first)>1e-12) return a.first>rhs.first;
            return a.second<rhs.second;
        });

        const bool maximize=(player_to_move==root_player);
        RolloutSafeMiniValue best;
        RolloutSafeMiniScore best_score=
            maximize?rollout_safe_minimax_neg_inf():rollout_safe_minimax_pos_inf();
        bool have=false,all_exact=true,cut=false;

        for(int i=0;i<move_count;i++){
            int e=moves[i].second;
            Board nb=b;
            int next=nb.do_action(player_to_move,e);
            RolloutSafeMiniValue child=dfs(nb,next,alpha,beta);
            if(aborted||!child.valid) return {};

            all_exact=all_exact&&child.exact;
            RolloutSafeMiniScore child_score=rollout_safe_minimax_score(child);
            int cmp=rollout_safe_minimax_score_cmp(child_score,best_score);
            bool take=!have||(maximize?(cmp>0):(cmp<0));
            // 完全相同分值时保留排序更靠前的动作，与 V7.1 行为一致。
            if(take){
                best=child;
                best_score=child_score;
                have=true;
            }

            if(maximize){
                if(rollout_safe_minimax_score_cmp(best_score,alpha)>0) alpha=best_score;
            }else{
                if(rollout_safe_minimax_score_cmp(best_score,beta)<0) beta=best_score;
            }
            if(rollout_safe_minimax_score_cmp(alpha,beta)>=0){
                cut=true;
                ab_cutoffs++;
                break;
            }
        }

        if(!have) return {};

        unsigned char bound=TT_EXACT;
        if(rollout_safe_minimax_score_cmp(best_score,alpha0)<=0) bound=TT_UPPER;
        else if(rollout_safe_minimax_score_cmp(best_score,beta0)>=0) bound=TT_LOWER;

        // exact 仍表示“本节点所有实际需要的叶评价均精确且本节点值为精确值”。
        // cutoff / bound 节点不冒充完整精确叶评价。
        best.exact=(bound==TT_EXACT)&&!cut&&all_exact;
        best.valid=true;
        memo[key]=TTEntry{best,bound};
        return best;
    }
#else
    // V7.1 原普通记忆化 Minimax，保留作单变量 A/B 基准。
    RolloutSafeMiniValue dfs(const Board &b,int player_to_move){
        if(aborted) return {};
        DFSKey key{b.used,b.own[0],b.own[1],player_to_move};
        auto it=memo.find(key);
        if(it!=memo.end()) return it->second;

        if(++nodes>ROLLOUT_SAFE_MINIMAX_NODE_BUDGET){
            aborted=true;
            return {};
        }

        pair<double,int> moves[60];
        int move_count=0;
        for(int e=0;e<ecnt;e++){
            if(b.edge_used(e)||b.good_edge_check(e)||b.bad_edge_check(e)) continue;
            moves[move_count++]={quick_shape_move_score_raw(b,player_to_move,e),e};
        }
        if(move_count==0){
            RolloutSafeMiniValue v=leaf_value(b,player_to_move);
            memo.emplace(key,v);
            return v;
        }

        sort(moves,moves+move_count,[](const auto &a,const auto &rhs){
            if(fabs(a.first-rhs.first)>1e-12) return a.first>rhs.first;
            return a.second<rhs.second;
        });

        const bool maximize=(player_to_move==root_player);
        RolloutSafeMiniValue best;
        double best_utility=maximize?-1e100:1e100;
        bool have=false,all_exact=true;

        for(int i=0;i<move_count;i++){
            int e=moves[i].second;
            Board nb=b;
            int next=nb.do_action(player_to_move,e);
            RolloutSafeMiniValue child=dfs(nb,next);
            if(aborted||!child.valid) return {};

            all_exact=all_exact&&child.exact;
            double u=rollout_safe_minimax_utility(child);
            bool take=!have||(maximize?(u>best_utility+1e-12):(u<best_utility-1e-12));
            if(!take&&have&&fabs(u-best_utility)<=1e-12){
                if(fabs(child.margin-best.margin)>1e-12)
                    take=maximize?(child.margin>best.margin):(child.margin<best.margin);
            }
            if(take){
                best=child;
                best_utility=u;
                have=true;
            }
        }

        if(!have) return {};
        best.exact=best.exact&&all_exact;
        best.valid=true;
        memo.emplace(key,best);
        return best;
    }
#endif

    int best_edge(const Board &b,int player_to_move){
        pair<double,int> moves[60];
        int move_count=0;
        for(int e=0;e<ecnt;e++){
            if(b.edge_used(e)||b.good_edge_check(e)||b.bad_edge_check(e)) continue;
            moves[move_count++]={quick_shape_move_score_raw(b,player_to_move,e),e};
        }
        if(move_count<=0||move_count>ROLLOUT_SAFE_MINIMAX_MAX_QUIET) return NIL;

        sort(moves,moves+move_count,[](const auto &a,const auto &rhs){
            if(fabs(a.first-rhs.first)>1e-12) return a.first>rhs.first;
            return a.second<rhs.second;
        });

        const bool maximize=(player_to_move==root_player);
        int answer=NIL;
        double answer_utility=maximize?-1e100:1e100;
        double answer_margin=maximize?-1e100:1e100;
        double answer_order=-1e100;

        // 根层也维护单向 Alpha/Beta 界。候选已按最终稳定平局顺序排列，
        // 因而后续动作若只能达到当前最佳同值，不可能在 order_score / edge 上反超；
        // 可安全使用 fail-low / fail-high 证明其不会改变根动作。
#if ENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA
        RolloutSafeMiniScore root_alpha=rollout_safe_minimax_neg_inf();
        RolloutSafeMiniScore root_beta=rollout_safe_minimax_pos_inf();
#endif
        for(int i=0;i<move_count;i++){
            double order_score=moves[i].first;
            int e=moves[i].second;
            Board nb=b;
            int next=nb.do_action(player_to_move,e);
#if ENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA
            RolloutSafeMiniValue child=dfs(nb,next,root_alpha,root_beta);
#else
            RolloutSafeMiniValue child=dfs(nb,next);
#endif
            if(aborted||!child.valid) return NIL;

            double u=rollout_safe_minimax_utility(child);
            bool take=(answer==NIL)||
                (maximize?(u>answer_utility+1e-12):(u<answer_utility-1e-12));
            if(!take&&fabs(u-answer_utility)<=1e-12){
                if(fabs(child.margin-answer_margin)>1e-12)
                    take=maximize?(child.margin>answer_margin):(child.margin<answer_margin);
                else if(fabs(order_score-answer_order)>1e-12)
                    take=order_score>answer_order;
                else
                    take=e<answer;
            }
            if(take){
                answer=e;
                answer_utility=u;
                answer_margin=child.margin;
                answer_order=order_score;
            }
#if ENABLE_ROLLOUT_SAFE_MINIMAX_ALPHA_BETA
            if(answer!=NIL){
                RolloutSafeMiniScore root_best{answer_utility,answer_margin};
                if(maximize) root_alpha=root_best;
                else root_beta=root_best;
            }
#endif
        }

        if(answer==NIL||b.edge_used(answer)||b.good_edge_check(answer)||b.bad_edge_check(answer))
            return NIL;
        return answer;
    }
};

int rollout_safe_minimax_edge(const Board &b,int player_to_move,int root_player){
#if !ENABLE_ROLLOUT_SAFE_MINIMAX
    (void)b;(void)player_to_move;(void)root_player;
    return NIL;
#else
    if(b.is_end()||b.best_good_edge()!=NIL) return NIL;
    int q=count_quiet_safe_edges(b);
    if(q<=0||q>ROLLOUT_SAFE_MINIMAX_MAX_QUIET) return NIL;

    RolloutSafeMiniSolver solver(root_player);
    int e=solver.best_edge(b,player_to_move);
    if(solver.aborted) return NIL;
    return e;
#endif
}

// -------------------- V7.1 小 Minimax 战略牺牲挑战者 --------------------
struct RolloutStrategicChallenger{
    bool valid=false;
    int edge=NIL;
    bool theory_child_exact=false;
    int theory_move_value=-LateExact::INF; // 当前行动方视角；仅 theory_child_exact 时有效
    bool strict_two_chain=false;
    bool unique_recommended=false;
    int forced_reply_gain=100;
    double shape_score=-1e100;
};

static bool rollout_challenger_better(const RolloutStrategicChallenger &a,
                                      const RolloutStrategicChallenger &b){
    if(!a.valid) return false;
    if(!b.valid) return true;
    if(a.theory_child_exact!=b.theory_child_exact)
        return a.theory_child_exact>b.theory_child_exact;
    if(a.theory_child_exact&&a.theory_move_value!=b.theory_move_value)
        return a.theory_move_value>b.theory_move_value;
    if(a.strict_two_chain!=b.strict_two_chain)
        return a.strict_two_chain>b.strict_two_chain;
    if(a.unique_recommended!=b.unique_recommended)
        return a.unique_recommended>b.unique_recommended;
    if(a.forced_reply_gain!=b.forced_reply_gain)
        return a.forced_reply_gain<b.forced_reply_gain;
    if(fabs(a.shape_score-b.shape_score)>1e-12)
        return a.shape_score>b.shape_score;
    return a.edge<b.edge;
}

// 第一阶段只提名一条“高可信危险边”：
// 1) 一步后可由统一 Allcock Oracle 精确评价；或
// 2) 严格孤立 2-chain 中间边；或
// 3) Graph::unique_edge 推荐边且预计送格不超过阈值。
// 普通危险边不会进入候选，避免把小 Minimax 扩展成全动作搜索。
RolloutStrategicChallenger rollout_best_strategic_challenger(
        const Board &b,int player_to_move,int safe_edge){
    RolloutStrategicChallenger best;
#if !ENABLE_SAFE_MINIMAX_CHALLENGER
    (void)b;(void)player_to_move;(void)safe_edge;
    return best;
#else
    if(b.is_end()||safe_edge==NIL||b.edge_used(safe_edge)||
       b.good_edge_check(safe_edge)||b.bad_edge_check(safe_edge)) return best;
    if(b.best_good_edge()!=NIL) return best;

    const int quiet_count=count_quiet_safe_edges(b);
    if(quiet_count<=0||quiet_count>SAFE_MINIMAX_CHALLENGER_MAX_QUIET) return best;

    Graph g(b);
    bool in_unique[60]={0};
    for(int e:unique_edge(b,g)){
        if(e>=0&&e<ecnt) in_unique[e]=true;
    }

    for(int e=0;e<ecnt;e++){
        if(e==safe_edge||b.edge_used(e)||b.good_edge_check(e)||
           !b.bad_edge_check(e)) continue; // challenger 必须是真正危险、非得分动作。

        const bool strict_two=is_two_chain_middle_edge(b,e);
        const bool unique_rec=in_unique[e];

        Board child=b;
        const int next=child.do_action(player_to_move,e);
        if(next==player_to_move) continue; // 防御：本阶段不处理任何立即得分动作。

        LateExact::TheoryResult tr=LateExact::solve_theory(child,false);
        const bool theory_exact=tr.exact;
        if(!theory_exact&&!strict_two&&!unique_rec) continue;

        const int forced_gain=estimated_forced_reply_gain(b,player_to_move,e,25);
        if(!theory_exact&&forced_gain>SAFE_MINIMAX_CHALLENGER_MAX_FORCED_GAIN)
            continue;

        RolloutStrategicChallenger cur;
        cur.valid=true;
        cur.edge=e;
        cur.theory_child_exact=theory_exact;
        // 当前动作不计分并换手，所以当前行动方的 move value = -child value。
        cur.theory_move_value=theory_exact?-tr.value:-LateExact::INF;
        cur.strict_two_chain=strict_two;
        cur.unique_recommended=unique_rec;
        cur.forced_reply_gain=forced_gain;
        cur.shape_score=quick_shape_move_score_raw(b,player_to_move,e);

        if(rollout_challenger_better(cur,best)) best=cur;
    }
    return best;
#endif
}

// 小 Minimax 已完整给出 safe_edge 后，才尝试一次两动作精确比较。
// AB+ 完整结束才允许改选 challenger；否则严格返回 safe_edge。
int rollout_safe_minimax_challenger_edge(
        const Board &b,int player_to_move,int safe_edge){
#if !ENABLE_SAFE_MINIMAX_CHALLENGER
    (void)b;(void)player_to_move;
    return safe_edge;
#else
    RolloutStrategicChallenger challenger=
        rollout_best_strategic_challenger(b,player_to_move,safe_edge);
    if(!challenger.valid||challenger.edge==NIL) return safe_edge;

    LateExact::TwoMoveNodeBudgetResult ab=LateExact::solve_two_moves_node_budget(
        b,safe_edge,challenger.edge,
        (unsigned long long)SAFE_MINIMAX_CHALLENGER_AB_NODE_BUDGET,
        (int)SAFE_MINIMAX_CHALLENGER_AB_TT_LIMIT);
    if(!ab.solved||ab.edge==NIL) return safe_edge;
    return ab.edge;
#endif
}

struct RolloutDoubleCrossInfo{
    int edge=NIL;
    int handout_boxes=0;
};

RolloutDoubleCrossInfo rollout_double_cross_info(const Board &b,const Graph &g){
    int e=g.get_c2(true);
    if(e!=NIL&&!b.edge_used(e)&&!b.good_edge_check(e)) return {e,2};
    e=g.get_c4(true);
    if(e!=NIL&&!b.edge_used(e)&&!b.good_edge_check(e)) return {e,4};
    return {};
}

RolloutDoubleCrossInfo rollout_double_cross_info(const Board &b){
    Graph g(b);
    return rollout_double_cross_info(b,g);
}

// -------------------- V6.4.8 Rollout 一般无安全边 AB+ 门控与求值 --------------------
struct RolloutNoSafeABGate{
    bool eligible=false;
    int remaining_boxes=0;
    int free_edges=0;
    int capture_edges=0;
    unsigned long long node_budget=0;
};

RolloutNoSafeABGate rollout_no_safe_ab_gate(const Board &b){
    RolloutNoSafeABGate gate;
#if !ENABLE_ROLLOUT_NO_SAFE_AB
    (void)b;
    return gate;
#else
    if(b.is_end()) return gate;

    // 单次扫描同时完成三件事：发现任意 quiet-safe 时立即退出；统计未画边；
    // 统计立即得分入口。这样前中盘通常在遇到第一条安全边后很快返回，避免
    // 为第二阶段额外执行完整的 60 边计数扫描。
    for(int e=0;e<ecnt;e++){
        if(b.edge_used(e)) continue;
        gate.free_edges++;
        if(b.good_edge_check(e)){
            gate.capture_edges++;
        }else if(!b.bad_edge_check(e)){
            return gate; // 存在普通 quiet-safe，第二阶段严格禁用。
        }
    }

    gate.remaining_boxes=25-b.score[0]-b.score[1];
    if(gate.remaining_boxes<=0||gate.free_edges<=0) return gate;

    // 两项同时限制：剩余盒子少但未画边仍很多，或边少但组件规模仍大，
    // 都可能造成高频预算耗尽；第二阶段先采用保守交集门控。
    if(gate.remaining_boxes>ROLLOUT_NO_SAFE_AB_MAX_REMAINING_BOXES||
       gate.free_edges>ROLLOUT_NO_SAFE_AB_MAX_FREE_EDGES) return gate;

#if ROLLOUT_NO_SAFE_AB_SKIP_DOUBLE_CROSS
    // 严格 double-cross 继续走更便宜的“Allcock -> 两根动作 DCAB1”。
    if(gate.capture_edges>0){
        Graph g(b);
        if(rollout_double_cross_info(b,g).edge!=NIL) return gate;
    }
#endif

#if ROLLOUT_NO_SAFE_AB_SKIP_SINGLE_CAPTURE
    // 唯一立即得分入口且不是 handout 分叉时，先由现有强制吃格宏推进；
    // 它会每落一格重新调用 Oracle，避免在明显强制前缀上浪费完整 AB 预算。
    if(gate.capture_edges==1) return gate;
#endif

    gate.node_budget=(unsigned long long)ROLLOUT_NO_SAFE_AB_NODE_BUDGET;
    if(gate.remaining_boxes<=ROLLOUT_NO_SAFE_AB_DEEP_REMAINING_BOXES||
       gate.free_edges<=ROLLOUT_NO_SAFE_AB_DEEP_FREE_EDGES){
        gate.node_budget=(unsigned long long)ROLLOUT_NO_SAFE_AB_DEEP_NODE_BUDGET;
    }
    gate.eligible=(gate.node_budget>0);
    return gate;
#endif
}

bool rollout_no_safe_ab_result(const Board &b,int player_to_move,int root_player,
                               SimulationResult &out){
#if !ENABLE_ROLLOUT_NO_SAFE_AB
    (void)b;(void)player_to_move;(void)root_player;(void)out;
    return false;
#else
    const RolloutNoSafeABGate gate=rollout_no_safe_ab_gate(b);
    if(!gate.eligible) return false;

    LateExact::NodeBudgetValueResult ab=LateExact::solve_value_node_budget(
        b,gate.node_budget,(int)ROLLOUT_NO_SAFE_AB_TT_LIMIT);
    if(!ab.solved) return false;

    const int diff=b.score[root_player]-b.score[root_player^1];
    const int final_margin=(player_to_move==root_player)
        ?(diff+ab.value):(diff-ab.value);
    out.win=(final_margin>0)?1.0:0.0;
    out.margin=clamp(final_margin/25.0,-1.0,1.0);
    return true;
#endif
}

struct RolloutForcedPrefixResult{
    int captures=0;
    bool changed=false;
    bool stopped_at_handout=false;
};

enum RolloutFreeCaptureKind{
    ROLLOUT_FREE_NONE=0,
    ROLLOUT_FREE_CHAIN=1,
    ROLLOUT_FREE_LOOP=2
};

struct RolloutFreeCaptureCandidate{
    int edge=NIL;
    int component_index=NIL;
    int component_len=0;
    int reserve_boxes=0;
    uint32_t parent_mask=0U;
    RolloutFreeCaptureKind kind=ROLLOUT_FREE_NONE;
};

// V6.4.6：证明阶段生成的子 Board 与子 Graph 链表直接交给压缩循环提交，
// 避免“验证时模拟一次、提交时再执行一次”，也避免下一轮重复构造同一子 Graph。
struct RolloutVerifiedFreeCapture{
    int edge=NIL;
    int gain=0;
    int component_len=0;
    int reserve_boxes=0;
    int next_player=0;
    RolloutFreeCaptureKind kind=ROLLOUT_FREE_NONE;
    Board after;
    vector<Chain> after_chains;
    bool proven=false;
};

static uint32_t rollout_chain_box_mask(const Chain &c){
    uint32_t mask=0U;
    for(int i=0;i<c.pcnt;i++) mask|=(uint32_t(1)<<(unsigned)c.pos[i]);
    return mask;
}

// Board 已经维护双方盒子归属位图，不再逐格扫描 25 个盒子。
static inline uint32_t rollout_owned_box_mask(const Board &b) noexcept{
    return b.own[0]|b.own[1];
}

// 对一个按边号排序后的轻量候选执行完整的“父组件 + 真实落子 + 子组件”证明。
// 成功时把已经验证过的子 Board 和子 Graph::chains 一并返回，供外层直接提交与复用。
static bool rollout_verify_free_capture(
        const Board &before,
        const RolloutFreeCaptureCandidate &candidate,int player,
        RolloutVerifiedFreeCapture &out){
    Board after=before;
    const int score_before=before.score[player];
    const uint32_t owned_before=rollout_owned_box_mask(before);
    const int next_player=after.do_action(player,candidate.edge);

    // 免费前缀必须只吃 1 格并保持行动权。
    if(next_player!=player||after.score[player]-score_before!=1) return false;
    const uint32_t owned_after=rollout_owned_box_mask(after);
    const uint32_t captured=owned_after&~owned_before;
    if(__builtin_popcount(captured)!=1) return false;
    if((captured&candidate.parent_mask)!=captured) return false;

    const uint32_t remaining=candidate.parent_mask&~captured;
    if(__builtin_popcount(remaining)!=candidate.component_len-1) return false;

    // 执行动作后，原组件必须完整收缩成同一种简单组件，不能分裂、并入或影响别处。
    Graph child_graph(after);
    int matches=0;
    for(const Chain &child:child_graph.chains){
        if(child.len!=candidate.component_len-1) continue;
        if(rollout_chain_box_mask(child)!=remaining) continue;
        if(candidate.kind==ROLLOUT_FREE_CHAIN){
            if(child.typ!=1) continue;
        }else if(candidate.kind==ROLLOUT_FREE_LOOP){
            if(child.typ!=2||!child.is_cycle(after)) continue;
        }else{
            continue;
        }
        matches++;
        if(matches>1) return false;
    }
    if(matches!=1) return false;

    out.edge=candidate.edge;
    out.gain=1;
    out.component_len=candidate.component_len;
    out.reserve_boxes=candidate.reserve_boxes;
    out.next_player=next_player;
    out.kind=candidate.kind;
    out.after=after;
    out.after_chains=std::move(child_graph.chains);
    out.proven=true;
    return true;
}

// 使用调用方已构造的父 Graph 搜索下一条已证明免费捕获。
// 先只收集轻量候选并按边号排序，再从小到大做昂贵的子 Graph 验证；
// 第一个证明成功的候选就是旧实现“验证全部后取最小边号”的同一结果。
[[maybe_unused]] static RolloutVerifiedFreeCapture rollout_find_proven_free_capture_fast(
        const Board &b,const Graph &g,int player){
    RolloutVerifiedFreeCapture none;

    RolloutFreeCaptureCandidate candidates[50];
    int candidate_count=0;

    for(int component_index=0;
        component_index<(int)g.chains.size();
        component_index++){
        const Chain &c=g.chains[component_index];
        RolloutFreeCaptureKind kind=ROLLOUT_FREE_NONE;
        int reserve=0;
        int expected_fronts=0;

        if(c.typ==1&&c.len>2){
            kind=ROLLOUT_FREE_CHAIN;
            reserve=2;
            expected_fronts=1;
        }else if(c.typ==2&&c.len>4&&(c.len%2==0)&&c.is_cycle(b)){
            kind=ROLLOUT_FREE_LOOP;
            reserve=4;
            expected_fronts=2;
        }else{
            continue;
        }

        const uint32_t parent_mask=rollout_chain_box_mask(c);
        int front_count=0;
        int fronts[4]={NIL,NIL,NIL,NIL};
        for(int i=0;i<c.pcnt;i++){
            const int box=c.pos[i];
            if(b.count_box_id(box)!=3) continue;
            const int e=b.get_free1_id(box);
            if(e==NIL||b.edge_used(e)||b.gain_edge(e)!=1) continue;
            bool duplicate=false;
            for(int j=0;j<front_count;j++) if(fronts[j]==e) duplicate=true;
            if(!duplicate&&front_count<4) fronts[front_count++]=e;
        }
        if(front_count!=expected_fronts) continue;
        if(c.len-1<reserve) continue;

        for(int i=0;i<front_count;i++){
            const int e=fronts[i];
#if ROLLOUT_FORCED_PREFIX_SINGLE_BOX_ONLY
            if(b.gain_edge(e)!=1) continue;
#else
            if(b.gain_edge(e)<=0) continue;
#endif
            if(candidate_count>=50) break; // 5x5 上理论不会触及，仅作防御。
            candidates[candidate_count++]={
                e,component_index,c.len,reserve,parent_mask,kind
            };
        }
    }

    sort(candidates,candidates+candidate_count,
         [](const RolloutFreeCaptureCandidate &a,
            const RolloutFreeCaptureCandidate &rhs){
             if(a.edge!=rhs.edge) return a.edge<rhs.edge;
             return a.component_index<rhs.component_index;
         });

    for(int i=0;i<candidate_count;i++){
        const RolloutFreeCaptureCandidate &candidate=candidates[i];
        if(candidate.component_index<0||
           candidate.component_index>=(int)g.chains.size()) continue;
        RolloutVerifiedFreeCapture verified;
        if(rollout_verify_free_capture(
                b,candidate,player,verified)){
            return verified;
        }
    }
    return none;
}

// FC1-OPT（V6.4.6）：证明条件和最终动作与 FC1 完全一致，只复用中间结果：
// V6.4.7 另消除连续吃格内部与外层对同一最终状态的重复 Oracle 调用。
// 1) 首次构造父 Graph；2) 子验证成功后直接提交已验证 Board；
// 3) 把子 Graph 的 chains 作为下一轮父 Graph 链表；4) 最终 handout 检查复用同一 Graph。
RolloutForcedPrefixResult rollout_compress_forced_capture_prefix(
        Board &b,int &player,RAVETrace *trace=nullptr){
    RolloutForcedPrefixResult result;
#if !ENABLE_ROLLOUT_FORCED_PREFIX
    (void)b;(void)player;(void)trace;
    return result;
#else
    if(b.is_end()||b.best_good_edge()==NIL) return result;
#if ROLLOUT_FORCED_PREFIX_REQUIRE_NO_QUIET
    if(count_quiet_safe_edges(b)>0) return result;
#endif

    // Graph 内部引用同一个外层 Board 对象 b；b 被赋值为已验证子状态后，引用仍有效。
    Graph current_graph(b);

    for(int guard=0;
        guard<ROLLOUT_FORCED_PREFIX_MAX_CAPTURES&&!b.is_end();
        guard++){
        if(LateExact::external_time_up()) break;
        if(b.best_good_edge()==NIL) break;
#if ROLLOUT_FORCED_PREFIX_REQUIRE_NO_QUIET
        if(count_quiet_safe_edges(b)>0) break;
#endif

        RolloutVerifiedFreeCapture verified=
            rollout_find_proven_free_capture_fast(b,current_graph,player);
        if(!verified.proven||verified.edge==NIL) break;

        // 不再重复 do_action；提交前只做常数时间一致性检查。
        const unsigned long long expected_used=b.used|(1ull<<verified.edge);
        if(verified.next_player!=player||verified.gain!=1||
           verified.after.used!=expected_used||
           verified.after.score[player]-b.score[player]!=verified.gain||
           verified.after.score[player^1]!=b.score[player^1]||
           verified.after.own[player^1]!=b.own[player^1]){
            break;
        }

        // 得分动作会关闭 RAVE 的 quiet-safe AMAF 前缀。
        rave_trace_record(trace,b,player,verified.edge);

        b=verified.after;
        player=verified.next_player;
        current_graph.chains=std::move(verified.after_chains);

        result.captures+=verified.gain;
        result.changed=true;
    }

    if(result.changed){
        RolloutDoubleCrossInfo dc=rollout_double_cross_info(b,current_graph);
        result.stopped_at_handout=(dc.edge!=NIL);
    }
    return result;
#endif
}

int rollout_choose_capture_or_handout(const Board &b,int player,int take,
                                      const RolloutDoubleCrossInfo &dc,
                                      bool quiet_safe_exhausted=false){
    if(take==NIL||dc.edge==NIL) return take;

    // 直接到 13 分时不为控制权放弃胜局。
    if(b.score[player]+b.gain_edge(take)>=13) return take;
    // 不主动把对手直接送到 13 分。
    if(b.score[player^1]+dc.handout_boxes>=13) return take;

    int remaining_boxes=25-b.score[0]-b.score[1];
    if(remaining_boxes<=dc.handout_boxes) return take;

    // 尚有普通安全发展边时，留 2/4 格未必能迫使对手打开下一组件，继续吃更稳。
    // V5.3 Rollout 调用方已计算过该条件，避免再次扫描全部边；兼容调用仍可传 false。
    if(!quiet_safe_exhausted&&count_quiet_safe_edges(b)>0) return take;

    // 第一层：严格可识别的 controller 状态直接执行 Allcock，零随机决定留手/吃完。
    LateExact::TheoryResult tr=LateExact::solve_theory(b,true);
    if(tr.exact&&tr.kind==LateExact::THEORY_STATE_OPENED&&tr.action_proven) return tr.edge;

    // 第二层（DCAB1）：Allcock 无法证明时，只比较 take 与 handout 两个根动作。
    // 必须在合计节点预算内完整求解两个分支才采用；任何预算中止都不使用半成品值。
#if ENABLE_ROLLOUT_DC_AB
    LateExact::DoubleCrossSolveResult ab=LateExact::solve_double_cross_two_moves(
        b,take,dc.edge,(unsigned long long)ROLLOUT_DC_AB_NODE_BUDGET);
    if(ab.solved&&ab.edge!=NIL) return ab.edge;
#endif

    // 第三层：专用 AB+仍无法完整证明时，完整恢复原概率 handout 兜底。
    return (rnd(1,100)<=ROLLOUT_DC_SAC_PERCENT)?dc.edge:take;
}

// 连续吃格结束原因与已完成的 Oracle 检查一起返回。
// exact_found=true 时 exact 已按 root_player 视角转换，可直接结束整个 Rollout。
// final_state_oracle_checked=true 表示返回时的 b/player 状态刚刚完成过一次 Oracle
// 检查且结果为“不精确”；外层若 FC1 未改变该状态，可跳过同状态的重复检查。
struct RolloutForcedCaptureResult{
    bool moved=false;
    bool exact_found=false;
    bool final_state_oracle_checked=false;
    SimulationResult exact;
};

// 记录一次“Oracle 已检查但未命中”的完整状态。只在单次 Rollout 内使用，
// 不跨模拟共享，因此不存在陈旧缓存或不同 root_player 之间的污染。
struct RolloutOracleCheckedState{
    bool valid=false;
    unsigned long long used=0;
    unsigned int own0=0,own1=0;
    int score0=0,score1=0;
    int player=0;

    void set(const Board &b,int p){
        valid=true;
        used=b.used;
        own0=b.own[0];own1=b.own[1];
        score0=b.score[0];score1=b.score[1];
        player=p;
    }

    bool matches(const Board &b,int p)const{
        return valid&&used==b.used&&own0==b.own[0]&&own1==b.own[1]&&
               score0==b.score[0]&&score1==b.score[1]&&player==p;
    }

    void clear(){valid=false;}
};

// 连续执行真正强制的立即吃格；遇到可靠 double-cross 分叉时不再无脑吃完。
RolloutForcedCaptureResult rollout_forced_capture_extension(
        Board &b,int &player,int root_player,RAVETrace *trace=nullptr){
    RolloutForcedCaptureResult result;
    for(int guard=0;guard<30&&!b.is_end();guard++){
        if(LateExact::external_time_up()) break;
#if ENABLE_ROLLOUT_GRAPH_REUSE
        // priority_edge 只可能返回立即得分边。先做廉价必要条件扫描；若没有得分边，
        // 普通安全阶段完全不构造 Graph，同时主 Rollout 也可确认 priority_edge 必为 NIL。
        int fallback_take=b.best_good_edge();
        if(fallback_take==NIL) break;

        // 本棋盘状态只构造一次 Graph，随后同时服务于优先吃格与 double-cross 查询。
        Graph g(b);
        int take=priority_edge(b,g);
        if(take==NIL) take=fallback_take;

        bool quiet_safe_exhausted=(count_quiet_safe_edges(b)==0);
        RolloutDoubleCrossInfo dc;
        if(quiet_safe_exhausted) dc=rollout_double_cross_info(b,g);

        int action=(dc.edge==NIL)
            ?take
            :rollout_choose_capture_or_handout(b,player,take,dc,quiet_safe_exhausted);
#else
        // V5.1 原路径，保留作编译期开关 A/B 对照。
        int take=priority_edge(b);
        if(take==NIL) take=b.best_good_edge();
        if(take==NIL) break;

        RolloutDoubleCrossInfo dc;
        if(count_quiet_safe_edges(b)==0) dc=rollout_double_cross_info(b);

        int action=(dc.edge==NIL)?take:rollout_choose_capture_or_handout(b,player,take,dc);
#endif
        int old_player=player;
        // 立即吃格或 handout 都不是 quiet-safe；该调用会关闭 RAVE 前缀。
        rave_trace_record(trace,b,player,action);
        player=b.do_action(player,action);
        result.moved=true;

        // V6.4.7：直接调用统一转换接口。命中时携带根玩家视角的精确结果
        // 返回，不再先 break、下一轮又对同一状态调用一次 solve_theory(false)。
        SimulationResult exact;
        result.final_state_oracle_checked=true;
        if(exact_loony_rollout_result(b,player,root_player,exact)){
            result.exact_found=true;
            result.exact=exact;
            return result;
        }

        // handout 通常不计分并交换行动方；到此结束本方强制吃格宏。
        if(action==dc.edge&&dc.edge!=NIL) break;
        // good edge 正常应保持行动方；保护异常局面。
        if(player!=old_player) break;
    }
    return result;
}

SimulationResult rollout(const Board &board,int curr_player,int root_player,
                         RAVETrace *trace,bool allow_safe_minimax){
    Board b=board;
    int now=curr_player;
    RolloutOracleCheckedState oracle_checked_state;
    for(int step=0;!b.is_end()&&step<120;step++){
        if(LateExact::external_time_up()) return deadline_quick_eval(b,root_player);
        // V6.4.4-FC1：所有局面都检查“已证明免费捕获”。即使仍有 quiet-safe
        // 或同时存在多个独立 opened component，也只压缩 simple chain 超过最后 2 格、
        // strict loop 超过最后 4 格的部分；每吃一格都重新证明。
        RolloutForcedPrefixResult prefix=
            rollout_compress_forced_capture_prefix(b,now,trace);

        // 压缩后在真正的控制权决策点调用统一理论 Oracle。若连续吃格模块
        // 上一轮已经在完全相同的最终状态检查过且未命中，本轮 FC1 又没有改变状态，
        // 则跳过这次重复失败检查；任何状态变化都会自动使缓存失配并重新调用 Oracle。
        const bool oracle_already_checked=oracle_checked_state.matches(b,now);
        oracle_checked_state.clear();
        if(!oracle_already_checked){
            SimulationResult exact;
            if(exact_loony_rollout_result(b,now,root_player,exact)){
                // 理论只返回精确价值而没有完整主变化，不能凭空为后续边记 AMAF。
                rave_trace_stop(trace);
                return exact;
            }
        }

        // V6.4.8 第二阶段：统一 Allcock Oracle 未命中后，在普通安全边已经耗尽、
        // 复杂度门控通过且并非专用 DCAB1 分叉时，尝试节点预算完整 AB+。
        // 命中只携带精确价值，不伪造后续主变化；失败则原样进入 V6.4.7 流程。
        SimulationResult no_safe_exact;
        if(rollout_no_safe_ab_result(b,now,root_player,no_safe_exact)){
            rave_trace_stop(trace);
            return no_safe_exact;
        }

        // prefix 可能把复杂状态推进到仍无法由理论识别的战略分叉；此时继续使用
        // 原有 forced-capture / double-cross Rollout 逻辑，不使用任何近似压缩结果。
        (void)prefix;
        RolloutForcedCaptureResult forced=
            rollout_forced_capture_extension(b,now,root_player,trace);
        if(forced.exact_found){
            rave_trace_stop(trace);
            return forced.exact;
        }
        if(forced.moved){
            if(forced.final_state_oracle_checked) oracle_checked_state.set(b,now);
            continue;
        }

#if ENABLE_ROLLOUT_GRAPH_REUSE
        // forced_capture_extension 返回 false 说明同一未变化局面没有任何立即得分边，
        // 因此这里不再重复构造 Graph 调用 priority_edge。
        int action=NIL;
#else
        int action=priority_edge(b);
#endif
        // quiet-safe 很少时先做双方最优安全顺序搜索；任何不完整或异常结果
        // 都返回 NIL，并无条件回退到 V6.4.2 原有局部评分路径。
        if(action==NIL&&allow_safe_minimax){
            int safe_action=rollout_safe_minimax_edge(b,now,root_player);
            if(safe_action!=NIL){
                // V7.1 阶段1：仅在小 Minimax 已完整得到最佳安全边后，提名一条
                // 高可信战略牺牲边并做两动作 AB+；未完整求解时保持 safe_action。
                action=rollout_safe_minimax_challenger_edge(b,now,safe_action);
            }
        }
#if ENABLE_CHAIN_PLANNING
        if(action==NIL) action=rollout_shape_safe_edge(b,now);
#else
        if(action==NIL) action=b.not_bad_edge();
#endif
        if(action==NIL){
            vector<int> mid;
            for(int e=0;e<ecnt;e++) if(is_two_chain_middle_edge(b,e)) mid.push_back(e);
            if(!mid.empty()) action=mid[rnd(0,(int)mid.size()-1)];
        }
        if(action==NIL){
            vector<int> ue=unique_edge(b);
            if(!ue.empty()) action=ue[rnd(0,(int)ue.size()-1)];
        }
        if(action==NIL) action=b.random_edge();
        if(action==NIL) break;
        rave_trace_record(trace,b,now,action);
        now=b.do_action(now,action);
    }

    int diff=b.score[root_player]-b.score[root_player^1];
    SimulationResult r;
    r.win=(diff>0)?1.0:0.0;
    r.margin=clamp(diff/25.0,-1.0,1.0);
    return r;
}

// ====================== V4.3 最后安全阶段双人预测 ======================
// 只搜索 quiet-safe 边。双方都按“胜负优先、格差次之”行动；当安全边耗尽时，
// 优先用严格 A±v(G) 精确评价，复杂状态才用少量理论增强 rollout。
struct SafeForecastValue{
    double win=0.5;
    double margin=0.0; // 单位：格
    bool exact=false;
    bool valid=false;
};

inline double safe_forecast_utility(const SafeForecastValue &v){
    // 1.0 的胜率差约等价于 12 个效用单位；格差只作同类胜率下的第二目标。
    return 12.0*(v.win-0.5)+0.20*v.margin;
}

struct SafePhaseForecaster{
    int root_player;
    int nodes=0;
    bool budget_exhausted=false;
    chrono::steady_clock::time_point deadline;
    unordered_map<DFSKey,SafeForecastValue,DFSHash> memo;

    explicit SafePhaseForecaster(int root,double seconds):root_player(root){
        deadline=chrono::steady_clock::now()+
            chrono::microseconds((long long)(max(0.0,seconds)*1000000.0));
        memo.reserve(512);
    }
    bool time_up()const{
        return chrono::steady_clock::now()>=deadline||
               botzone_search_time_left()<=(double)SAFE_PHASE_RESERVE_SECONDS;
    }

    SafeForecastValue leaf_value(const Board &b,int player_to_move){
        SafeForecastValue out;
        if(b.is_end()){
            int diff=b.score[root_player]-b.score[root_player^1];
            out.win=(diff>0)?1.0:0.0;
            out.margin=diff;
            out.exact=true;
            out.valid=true;
            return out;
        }

        SimulationResult exact;
        if(exact_loony_rollout_result(b,player_to_move,root_player,exact)){
            out.win=exact.win;
            out.margin=25.0*exact.margin;
            out.exact=true;
            out.valid=true;
            return out;
        }

        double sw=0.0,sm=0.0;
        int cnt=max(1,(int)SAFE_PHASE_LEAF_ROLLOUTS);
        // 近残局预测必须可复现，且不能消耗主 MCTS 的随机数序列。
        mt19937 saved_rng=rng;
        unsigned long long seed64=b.used^
            ((unsigned long long)b.own[0]<<7)^
            ((unsigned long long)b.own[1]<<33)^
            (unsigned long long)(player_to_move*0x9e3779b9u)^
            (unsigned long long)(root_player*0x85ebca6bu);
        rng.seed((unsigned)(seed64^(seed64>>32)));
        int done=0;
        for(int i=0;i<cnt;i++){
            if(time_up()) break;
            // 根安全阶段预测自身已经在做 Minimax，叶子尾部禁止再次进入 Rollout 小 Minimax。
            SimulationResult r=rollout(b,player_to_move,root_player,nullptr,false);
            sw+=r.win;sm+=25.0*r.margin;done++;
        }
        rng=saved_rng;
        if(done==0) return out;
        out.win=sw/done;
        out.margin=sm/done;
        out.exact=false;
        out.valid=true;
        return out;
    }

    SafeForecastValue dfs(const Board &b,int player_to_move){
        if(time_up()){budget_exhausted=true;return {};}
        DFSKey key{b.used,b.own[0],b.own[1],player_to_move};
        auto it=memo.find(key);
        if(it!=memo.end()) return it->second;

        if(++nodes>SAFE_PHASE_NODE_BUDGET){
            budget_exhausted=true;
            SafeForecastValue v=leaf_value(b,player_to_move);
            memo.emplace(key,v);
            return v;
        }

        vector<pair<double,int>> moves;
        for(int e=0;e<ecnt;e++){
            if(b.edge_used(e)||b.good_edge_check(e)||b.bad_edge_check(e)) continue;
            // 仅用于 move ordering；真正选择由 minimax 的最终效用决定。
            double ord=local_shape_move_score(b,player_to_move,e);
            moves.push_back({ord,e});
        }
        if(moves.empty()){
            SafeForecastValue v=leaf_value(b,player_to_move);
            memo.emplace(key,v);
            return v;
        }

        sort(moves.begin(),moves.end(),[](const auto &a,const auto &rhs){
            if(fabs(a.first-rhs.first)>1e-12) return a.first>rhs.first;
            return a.second<rhs.second;
        });

        bool maximize=(player_to_move==root_player);
        SafeForecastValue best;
        double bestU=maximize?-1e100:1e100;
        bool have=false,allExact=true;

        for(auto [ord,e]:moves){
            (void)ord;
            Board nb=b;
            int next=nb.do_action(player_to_move,e);
            SafeForecastValue child=dfs(nb,next);
            if(!child.valid) continue;
            allExact=allExact&&child.exact;
            double u=safe_forecast_utility(child);
            bool take=!have||(maximize?(u>bestU+1e-12):(u<bestU-1e-12));
            if(!take&&have&&fabs(u-bestU)<=1e-12){
                // 稳定平局：根方偏大格差，对手偏小格差。
                take=maximize?(child.margin>best.margin):(child.margin<best.margin);
            }
            if(take){best=child;bestU=u;have=true;}
        }

        if(!have) best=leaf_value(b,player_to_move);
        best.exact=best.exact&&allExact&&!budget_exhausted;
        memo.emplace(key,best);
        return best;
    }
};

NearEndgameForecast build_near_endgame_forecast(const Board &board,int root_player){
    NearEndgameForecast ans;
#if !ENABLE_SAFE_PHASE_FORECAST
    (void)board;(void)root_player;
    return ans;
#else
    int q=count_quiet_safe_edges(board);
    if(q<=0||q>SAFE_PHASE_FORECAST_MAX_QUIET||board.best_good_edge()!=NIL) return ans;

    double localBudget=min((double)SAFE_PHASE_MAX_SECONDS,
                           max(0.0,botzone_search_time_left()-(double)SAFE_PHASE_RESERVE_SECONDS));
    if(localBudget<=0.001) return ans;
    ans.active=true;
    ans.quiet_count=q;
    SafePhaseForecaster solver(root_player,localBudget);
    double bestU=-1e100;

    vector<pair<double,int>> rootMoves;
    for(int e=0;e<ecnt;e++){
        if(board.edge_used(e)||board.good_edge_check(e)||board.bad_edge_check(e)) continue;
        rootMoves.push_back({local_shape_move_score(board,root_player,e),e});
    }
    sort(rootMoves.begin(),rootMoves.end(),[](const auto &a,const auto &rhs){
        if(fabs(a.first-rhs.first)>1e-12) return a.first>rhs.first;
        return a.second<rhs.second;
    });

    for(auto [ord,e]:rootMoves){
        (void)ord;
        Board nb=board;
        int next=nb.do_action(root_player,e);
        SafeForecastValue v=solver.dfs(nb,next);
        if(!v.valid) continue;
        ans.edge_known[e]=true;
        ans.edge_exact[e]=v.exact;
        ans.edge_win[e]=clamp(v.win,0.0,1.0);
        ans.edge_margin[e]=clamp(v.margin,-25.0,25.0);
        ans.evaluated_edges++;
        double u=safe_forecast_utility(v);
        if(ans.best_edge==NIL||u>bestU+1e-12||
           (fabs(u-bestU)<=1e-12&&e<ans.best_edge)){
            bestU=u;
            ans.best_edge=e;
        }
    }
    ans.complete=!solver.budget_exhausted&&
                 ans.evaluated_edges==(int)rootMoves.size();
    return ans;
#endif
}

// ====================== V5.3.2 保守 MCTS-DAG、父动作独立统计与开地址索引 ======================
// 设计边界：
// 1. 一次根搜索内，相同“未来等价状态”只保留一个 Node。V7.2-K1 默认键为
//    (used, score0, score1, player)；关闭 ENABLE_MCTS_SCORE_CANONICAL_KEY 后恢复
//    V7.2 的 (used, own0, own1, player)。
// 2. Node 的 visits/value_sum/margin_sum 是该状态从所有转置路径汇总得到的状态统计；
// 3. 每个父节点的每条动作使用独立 EdgeStats，UCB 探索项严格使用 EdgeStats::visits；
// 4. 状态统计只作为确定后继状态的有限价值先验，根终选仍只看根动作 EdgeStats 的真实样本；
// 5. 点格棋每步都会增加 used，不可能在一次搜索中形成状态环，因此共享结构是有向无环图；
// 6. 转置表达到容量上限时，新状态退化为普通独立节点，不中断整次 MCTS。
struct PackedMCTSKey{
    unsigned long long used;
    unsigned long long meta;
};

static inline PackedMCTSKey pack_mcts_state_key(const Board &b,int player) noexcept{
#if ENABLE_MCTS_SCORE_CANONICAL_KEY
    // 对固定 used，已经完成的盒子集合完全确定；历史完成盒子的空间归属不会影响未来规则。
    // 保留双方分数与行动方即可区分未来价值。两个分数各只需 5 bit，player 放第 10 位。
    unsigned long long meta=(unsigned long long)(b.score[0]&31)
        |((unsigned long long)(b.score[1]&31)<<5)
        |((unsigned long long)(player&1)<<10);
#else
    // V7.2 原键：own[0] 与 own[1] 各 25 位；player 放在第 50 位。
    unsigned long long meta=(unsigned long long)b.own[0]
        |((unsigned long long)b.own[1]<<25)
        |((unsigned long long)(player&1)<<50);
#endif
    return {b.used,meta};
}


static inline unsigned long long mcts_splitmix64(unsigned long long x) noexcept{
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}

static inline unsigned long long mcts_rotl64(unsigned long long x,unsigned int r) noexcept{
    return (x<<r)|(x>>(64-r));
}

static inline unsigned long long hash_mcts_key(const PackedMCTSKey &k) noexcept{
    unsigned long long h1=mcts_splitmix64(k.used);
    unsigned long long h2=mcts_splitmix64(k.meta+0x243f6a8885a308d3ULL);
    return mcts_splitmix64(h1^mcts_rotl64(h2,27));
}

struct MCTSDAGHashSlot{
    unsigned long long used=0;
    unsigned long long meta=0;
    int node=NIL;
    unsigned int epoch=0;
};

struct MCTSDAGLookup{
    bool found=false;
    bool insertable=false;
    int node=NIL;
    size_t slot=0;
    unsigned int probes=0;
};

struct MCTSDAGIndex{
    static constexpr size_t CAPACITY=(size_t)MCTS_DAG_HASH_CAPACITY;
    static_assert(CAPACITY>=2,"MCTS_DAG_HASH_CAPACITY must be at least 2");
    static_assert((CAPACITY&(CAPACITY-1))==0,
                  "MCTS_DAG_HASH_CAPACITY must be a power of two");

    vector<MCTSDAGHashSlot> table;
    unsigned int current_epoch=0;
    size_t entry_count=0;
    unsigned long long hits=0,misses=0,capacity_skips=0;
    // K1 新增：命中时历史 own 空间分布不同、但 used/score/player 相同的等价合并次数。
    unsigned long long score_equiv_hits=0;
    unsigned long long lookup_calls=0,total_probes=0,full_scans=0;
    unsigned int max_probe=0;

    size_t entry_limit()const noexcept{
        size_t configured=(size_t)max(0,min((int)MCTS_DAG_MAX_ENTRIES,MAXNODE));
        // 至少保留一个空槽，使失败查询必然终止于空槽。
        return min(configured,CAPACITY-1);
    }

    void ensure_storage(){
#if ENABLE_MCTS_DAG
        if(table.empty()) table.resize(CAPACITY);
#endif
    }

    void reset(){
        hits=misses=capacity_skips=0;
        score_equiv_hits=0;
        lookup_calls=total_probes=full_scans=0;
        max_probe=0;
        entry_count=0;
#if ENABLE_MCTS_DAG
        ensure_storage();
        ++current_epoch;
        if(current_epoch==0){
            // 约 2^32 次根搜索后才会触发；完整清零后从 epoch=1 继续。
            for(auto &slot:table) slot.epoch=0;
            current_epoch=1;
        }
#endif
    }

    MCTSDAGLookup lookup(const PackedMCTSKey &key){
        MCTSDAGLookup res;
#if ENABLE_MCTS_DAG
        lookup_calls++;
        const size_t mask=CAPACITY-1;
        size_t pos=(size_t)hash_mcts_key(key)&mask;
        for(size_t step=0;step<CAPACITY;step++){
            MCTSDAGHashSlot &slot=table[pos];
            unsigned int probes=(unsigned int)(step+1);
            if(slot.epoch!=current_epoch){
                res.insertable=true;
                res.slot=pos;
                res.probes=probes;
                total_probes+=probes;
                max_probe=max(max_probe,probes);
                return res;
            }
            if(slot.used==key.used&&slot.meta==key.meta){
                res.found=true;
                res.node=slot.node;
                res.slot=pos;
                res.probes=probes;
                total_probes+=probes;
                max_probe=max(max_probe,probes);
                return res;
            }
            pos=(pos+1)&mask;
        }
        full_scans++;
        total_probes+=CAPACITY;
        max_probe=max(max_probe,(unsigned int)CAPACITY);
#else
        (void)key;
#endif
        return res;
    }

    bool can_register()const noexcept{
#if ENABLE_MCTS_DAG
        return entry_count<entry_limit();
#else
        return false;
#endif
    }

    bool insert_at(const MCTSDAGLookup &where,const PackedMCTSKey &key,int node){
#if ENABLE_MCTS_DAG
        if(!where.insertable||where.found||!can_register()) return false;
        MCTSDAGHashSlot &slot=table[where.slot];
        // lookup 返回的槽必须在当前 epoch 下为空。
        if(slot.epoch==current_epoch) return false;
        slot.used=key.used;
        slot.meta=key.meta;
        slot.node=node;
        slot.epoch=current_epoch;
        entry_count++;
        return true;
#else
        (void)where;(void)key;(void)node;
        return false;
#endif
    }

    size_t size()const noexcept{return entry_count;}
    double average_probes()const noexcept{
        return lookup_calls?((double)total_probes/(double)lookup_calls):0.0;
    }
};

MCTSDAGIndex mcts_dag_index;

struct EdgeStats{
    int child=NIL;
    int visits=0;
    double value_sum=0.0;
    double margin_sum=0.0;
};

struct Node{
    int player;
    Board board;
    // Node::init 会把连续立即得分动作压缩进 board，因此另存“进入该 Node 前”的严格 DAG key。
    // Tree Reuse 用它确认真实当前局面，不能用压缩后的 board.used 代替。
    PackedMCTSKey state_key{0ULL,0ULL};

    // 共享状态统计：同一状态从所有父路径到达的模拟都会累计到这里。
    int visits;
    // 真正从该状态选择/采样过的父动作总次数；用于 UCB 父计数与渐进拓宽。
    int action_visits;
    double value_sum;
    double margin_sum;

    bool can_sac;
    bool root_node=false;
    vector<int> edge;
    vector<EdgeStats> link; // 与 edge 一一对应；父动作统计绝不与其他父节点共享。
    int recommended_count,primary_count,deferred_safe_end;
    int sac_edge,greedy_edge,winner;
    EdgeStats sac_link;
    void init(int player_,const Board &b,bool skip_initial_forced=false);
};
vector<Node> pool;

// V5.4.2a stable：near-endgame 元数据只服务当前根终选，不再让每个普通 Node 常驻 4 个 vector。
struct RootEdgeMeta{
    vector<double> near_win,near_margin;
    vector<unsigned char> near_known,near_exact;
    void clear(){
        near_win.clear();near_margin.clear();near_known.clear();near_exact.clear();
    }
};
static RootEdgeMeta g_root_edge_meta;

void root_rave_begin(int root){
    g_root_rave.reset();
#if ENABLE_ROOT_RAVE
    if(root==NIL||root<0||root>=(int)pool.size()) return;
    const Node &nd=pool[root];
    if(__builtin_popcountll(nd.board.used)>=ROOT_RAVE_MAX_USED_EDGES) return;

    g_root_rave.active=true;
    g_root_rave.root=root;
    g_root_rave.root_player=nd.player;
    g_root_rave.root_board=nd.board;
    g_root_rave.symmetry_active=g_root_symmetry_plan.active;
    g_root_rave.symmetry_stabilizer_size=g_root_symmetry_plan.stabilizer_size;
    g_root_rave.symmetry_original_count=g_root_symmetry_plan.original_count;
    g_root_rave.symmetry_merged_count=g_root_symmetry_plan.merged_count;
    for(int e=0;e<60;e++){
        g_root_rave.representative[e]=g_root_symmetry_plan.rave_representative[e];
        g_root_rave.class_size[e]=g_root_symmetry_plan.class_size[e];
    }
    for(int e:nd.edge){
        if(rave_quiet_safe_at_state(nd.board,e)) g_root_rave.candidate[e]=true;
    }
#endif
}

void root_rave_update(const RAVETrace &trace,const SimulationResult &result){
#if ENABLE_ROOT_RAVE
    if(!g_root_rave.active) return;
    g_root_rave.traces++;
    bool seen[60]={0};
    for(int i=0;i<trace.count;i++){
        int e=(int)trace.move[i].edge;
        int p=(int)trace.move[i].player;
        if(p!=g_root_rave.root_player||e<0||e>=ecnt) continue;
        int rep=(int)g_root_rave.representative[e];
        if(rep<0||rep>=ecnt||!g_root_rave.candidate[rep]||seen[rep]) continue;
        seen[rep]=true;
        g_root_rave.visits[rep]++;
        g_root_rave.value_sum[rep]+=result.win;
        g_root_rave.updates++;
    }
#else
    (void)trace;(void)result;
#endif
}

inline double root_rave_mix_q(int parent,int edge,const EdgeStats &es,double q_mc){
#if ENABLE_ROOT_RAVE
    if(!g_root_rave.active||parent!=g_root_rave.root||edge<0||edge>=ecnt) return q_mc;
    int nr=g_root_rave.visits[edge];
    if(nr<=0||!g_root_rave.candidate[edge]) return q_mc;

    double q_rave=g_root_rave.value_sum[edge]/(double)nr;
    q_rave=clamp(q_rave,0.0,1.0);
    double beta=sqrt((double)ROOT_RAVE_K/
                     (3.0*(double)max(es.visits,0)+(double)ROOT_RAVE_K));
    beta=min((double)ROOT_RAVE_BETA_MAX,beta);
    beta*=((double)nr/((double)nr+(double)ROOT_RAVE_SAMPLE_DAMPING));
    beta=clamp(beta,0.0,(double)ROOT_RAVE_BETA_MAX);
    g_root_rave.beta_calls++;
    g_root_rave.beta_sum+=beta;
    return clamp((1.0-beta)*q_mc+beta*q_rave,0.0,1.0);
#else
    (void)parent;(void)edge;(void)es;
    return q_mc;
#endif
}

int new_node(int player,const Board &b,bool skip_initial_forced=false,bool *created=nullptr){
    if(created) *created=false;
    PackedMCTSKey key=pack_mcts_state_key(b,player);
#if ENABLE_MCTS_DAG
    MCTSDAGLookup where=mcts_dag_index.lookup(key);
    if(where.found){
        mcts_dag_index.hits++;
#if ENABLE_MCTS_SCORE_CANONICAL_KEY
        // 防御性验证：新键只允许合并同 used / 同分 / 同行动方，且已完成盒子集合必须一致。
        const Node &old_node=pool[where.node];
        const unsigned int old_owned=old_node.board.own[0]|old_node.board.own[1];
        const unsigned int new_owned=b.own[0]|b.own[1];
        if(old_node.board.used!=b.used||old_node.player!=player||
           old_node.board.score[0]!=b.score[0]||old_node.board.score[1]!=b.score[1]||
           old_owned!=new_owned){
            // 合法状态理论上不可达；比赛版也不冒险共享，退化为普通独立节点。
            where.found=false;
        }else{
            if(old_node.board.own[0]!=b.own[0]||old_node.board.own[1]!=b.own[1])
                mcts_dag_index.score_equiv_hits++;
            return where.node;
        }
#else
        return where.node;
#endif
    }
#endif

    if((int)pool.size()>=MAXNODE) return NIL;
    int u=(int)pool.size();
    pool.emplace_back();
    pool[u].init(player,b,skip_initial_forced);
    pool[u].state_key=key;

#if ENABLE_MCTS_DAG
    if(mcts_dag_index.can_register()&&where.insertable){
        if(mcts_dag_index.insert_at(where,key,u)) mcts_dag_index.misses++;
        else mcts_dag_index.capacity_skips++;
    }else{
        // 达到登记上限或极端情况下找不到空槽时，仍保留普通独立 Node。
        mcts_dag_index.capacity_skips++;
    }
#endif

    if(created) *created=true;
    return u;
}

void Node::init(int player_,const Board &b,bool skip_initial_forced){
    player=player_;
    board=b;
    visits=0;
    action_visits=0;
    value_sum=0.0;
    margin_sum=0.0;
    can_sac=false;
    root_node=skip_initial_forced;
    if(root_node) g_root_edge_meta.clear();
    recommended_count=0;
    primary_count=0;
    deferred_safe_end=0;
    sac_edge=NIL;
    greedy_edge=NIL;
    winner=-1;
    sac_link=EdgeStats();
    edge.clear();
    link.clear();

    // priority_edge 在随机可达局面中只返回立即得分边，继续作为确定性吃格延伸。
    if(!skip_initial_forced){
        int forced=priority_edge(board);
        if(forced!=NIL){
            edge.push_back(forced);
            recommended_count=1;
            primary_count=1;
            deferred_safe_end=1;
            link.assign(1,EdgeStats());
            return;
        }
    }

    bool final_like_before_greedy=!has_safe_edge(board);
    can_sac=final_like_before_greedy&&control_dc(board);
    // 仅初始化期间需要“压缩立即得分前”的局面来构造 double-cross 后继。
    Board sac_board=board;

    // 立即吃格序列属于同一玩家的强制连续行动，在状态节点内部压缩。
    while(true){
        int res=board.good_edge();
        if(res==NIL) break;
        if(greedy_edge==NIL) greedy_edge=res;
        board.do_action(player,res);
    }

    winner=board.is_end()?board.get_winner():NIL;

    if(winner==-1){
        OrderedCandidates cand=mcts_candidate_edges(board,player,root_node);
#if ENABLE_ROOT_SYMMETRY_MERGE
        if(root_node){
            g_root_symmetry_plan.reset();
            if(greedy_edge==NIL){
                RootSymmetryMergeStats symStats;
                g_root_symmetry_plan.active=root_symmetry_merge_candidates(
                    board,player,cand,g_root_symmetry_plan.representative,
                    g_root_symmetry_plan.rave_representative,
                    g_root_symmetry_plan.class_size,symStats);
                g_root_symmetry_plan.stabilizer_size=symStats.stabilizer_size;
                g_root_symmetry_plan.original_count=symStats.original_count;
                g_root_symmetry_plan.merged_count=symStats.merged_count;
            }
        }
#endif
        recommended_count=cand.recommended_count;
        primary_count=cand.primary_count;
        deferred_safe_end=cand.deferred_safe_end;
#if ENABLE_CANDIDATE_SHUFFLE
        auto shuffle_range=[&](int l,int r){
            vector<int> ord;
            for(int i=l;i<r;i++) ord.push_back(i);
            shuffle(ord.begin(),ord.end(),rng);
            vector<int> ne;vector<double> nr,nw,nm;
            vector<unsigned char> nrec,nk,nx;
            ne.reserve(r-l);nr.reserve(r-l);nw.reserve(r-l);nm.reserve(r-l);
            nrec.reserve(r-l);nk.reserve(r-l);nx.reserve(r-l);
            for(int idx:ord){
                ne.push_back(cand.edge[idx]);nr.push_back(cand.rank_score[idx]);
                nrec.push_back(cand.recommended[idx]);
                nw.push_back(cand.near_win[idx]);nm.push_back(cand.near_margin[idx]);
                nk.push_back(cand.near_known[idx]);nx.push_back(cand.near_exact[idx]);
            }
            for(int i=l;i<r;i++){
                cand.edge[i]=ne[i-l];cand.rank_score[i]=nr[i-l];
                cand.recommended[i]=nrec[i-l];
                cand.near_win[i]=nw[i-l];cand.near_margin[i]=nm[i-l];
                cand.near_known[i]=nk[i-l];cand.near_exact[i]=nx[i-l];
            }
        };
        shuffle_range(0,recommended_count);
        shuffle_range(recommended_count,primary_count);
        shuffle_range(primary_count,deferred_safe_end);
        shuffle_range(deferred_safe_end,(int)cand.edge.size());
#endif

        // double-cross 仍是当前状态的一条独立父动作，拥有自己的 EdgeStats。
        if(can_sac){
            Graph g(sac_board);
            sac_edge=g.get_c2(true);
            if(sac_edge==NIL) sac_edge=g.get_c4(true);
            if(sac_edge!=NIL){
                auto it=find(cand.edge.begin(),cand.edge.end(),sac_edge);
                if(it!=cand.edge.end()){
                    int idx=(int)(it-cand.edge.begin());
                    cand.edge.erase(it);
                    cand.rank_score.erase(cand.rank_score.begin()+idx);
                    cand.recommended.erase(cand.recommended.begin()+idx);
                    cand.near_win.erase(cand.near_win.begin()+idx);
                    cand.near_margin.erase(cand.near_margin.begin()+idx);
                    cand.near_known.erase(cand.near_known.begin()+idx);
                    cand.near_exact.erase(cand.near_exact.begin()+idx);
                    if(idx<recommended_count) recommended_count--;
                    if(idx<primary_count) primary_count--;
                    if(idx<deferred_safe_end) deferred_safe_end--;
                }
                int sac_next=sac_board.do_action(player,sac_edge);
                int child=new_node(sac_next,sac_board,false);
                if(child!=NIL) sac_link.child=child;
                else can_sac=false;
            }else{
                can_sac=false;
            }
        }
        edge=std::move(cand.edge);
        if(root_node){
            g_root_edge_meta.near_win=std::move(cand.near_win);
            g_root_edge_meta.near_margin=std::move(cand.near_margin);
            g_root_edge_meta.near_known=std::move(cand.near_known);
            g_root_edge_meta.near_exact=std::move(cand.near_exact);
        }
        link.assign(edge.size(),EdgeStats());
    }
}



inline double edge_mean_root(const EdgeStats &es){
    if(es.visits<=0) return 0.5;
    return es.value_sum/(double)es.visits;
}

inline double edge_mean_margin_root(const EdgeStats &es){
    if(es.visits<=0) return 0.0;
    return es.margin_sum/(double)es.visits;
}

// UCB 的本父动作利用项：本地 EdgeStats 为主体，并有限吸收相同后继状态
// 从其他父路径获得的样本。探索项仍只使用 es.visits。
inline double edge_mean_root_with_state_prior(const EdgeStats &es){
    if(es.visits<=0) return 0.5;
    double local_q=es.value_sum/(double)es.visits;
#if !ENABLE_MCTS_DAG
    return local_q;
#else
    double prior_weight=(double)MCTS_DAG_STATE_PRIOR_WEIGHT;
    if(prior_weight<=1e-12) return local_q;
    int child=es.child;
    if(child<0||child>=(int)pool.size()) return local_q;
    const Node &ch=pool[child];
    int external_n=ch.visits-es.visits;
    double external_sum=ch.value_sum-es.value_sum;
    if(external_n<MCTS_DAG_MIN_EXTERNAL_VISITS) return local_q;

    double external_q=external_sum/(double)external_n;
    external_q=max(0.0,min(1.0,external_q));
    int capped_n=min(external_n,(int)MCTS_DAG_STATE_PRIOR_VISIT_CAP);
    double pseudo_n=max(0.0,prior_weight*(double)capped_n);
    if(pseudo_n<=1e-12) return local_q;

    double mixed=(es.value_sum+pseudo_n*external_q)/((double)es.visits+pseudo_n);
    return max(0.0,min(1.0,mixed));
#endif
}


// -----------------------------------------------------------------------------
// V7.3.1 中期跨己方回合 Tree/DAG Reuse
// -----------------------------------------------------------------------------
struct MidgameTreeReuseContext{
    bool ready=false;
    int owner_player=NIL;
    int last_root_used=-1;
    unsigned long long attempts=0;
    unsigned long long hits=0;
    unsigned long long misses=0;
    unsigned long long rejected_too_small=0;
    unsigned long long rejected_mismatch=0;
    int last_old_nodes=0;
    int last_retained_nodes=0;
    int last_retained_dag=0;
    int last_carried_action_visits=0;

    void reset_context(){
        ready=false;
        owner_player=NIL;
        last_root_used=-1;
        attempts=hits=misses=rejected_too_small=rejected_mismatch=0;
        last_old_nodes=last_retained_nodes=last_retained_dag=0;
        last_carried_action_visits=0;
    }
};
static MidgameTreeReuseContext g_midgame_tree_reuse;

static inline bool tree_reuse_phase_eligible(int used_edges){
#if ENABLE_MIDGAME_TREE_REUSE && ENABLE_MCTS_DAG
    return used_edges>=TREE_REUSE_MIN_USED_EDGES&&used_edges<=TREE_REUSE_MAX_USED_EDGES;
#else
    (void)used_edges;
    return false;
#endif
}

static inline bool packed_mcts_key_equal(const PackedMCTSKey &a,const PackedMCTSKey &b){
    return a.used==b.used&&a.meta==b.meta;
}

// 新局、前期 RAVE 或显式失效时只清复用资格；真正需要 MCTS 时再按 K2 路径清 pool/DAG。
static inline void tree_reuse_invalidate_context(){
#if ENABLE_MIDGAME_TREE_REUSE
    g_midgame_tree_reuse.ready=false;
    g_midgame_tree_reuse.owner_player=NIL;
    g_midgame_tree_reuse.last_root_used=-1;
#endif
}

static void tree_reuse_hard_reset_all(){
#if ENABLE_MIDGAME_TREE_REUSE
    g_midgame_tree_reuse.reset_context();
#endif
    mcts_dag_index.reset();
    pool.clear();
    g_root_symmetry_plan.reset();
    g_root_rave.reset();
}

// K2 原始冷启动，单独封装保证 A/B 关闭复用时搜索路径不变。
static int build_cold_mcts_root(int player,const Board &board){
    mcts_dag_index.reset();
    pool.clear();
    pool.reserve(min(MAXNODE,32768));
    g_root_symmetry_plan.reset();
    return new_node(player,board,true);
}

struct SavedDAGEntryForReuse{
    PackedMCTSKey key;
    int old_node=NIL;
};

// 把旧 DAG 中与“当前真实状态”相符的节点作为 anchor，但不直接把它当根：
// root-only 候选/forecast 必须按当前 Board 重新生成。只嫁接 literal edge 的本父动作统计。
static int try_promote_reused_midgame_root(int player,const Board &board){
#if !(ENABLE_MIDGAME_TREE_REUSE && ENABLE_MCTS_DAG)
    (void)player;(void)board;
    return NIL;
#else
    const int used_edges=__builtin_popcountll(board.used);
    if(!tree_reuse_phase_eligible(used_edges)||!g_midgame_tree_reuse.ready) return NIL;
    if(g_midgame_tree_reuse.owner_player!=player) return NIL;
    // 只允许真正跨己方决策向前复用；同局面重算/error 不复用，避免改变现有拒绝处理语义。
    if(used_edges<=g_midgame_tree_reuse.last_root_used) return NIL;

    g_midgame_tree_reuse.attempts++;
    PackedMCTSKey key=pack_mcts_state_key(board,player);
    MCTSDAGLookup where=mcts_dag_index.lookup(key);
    if(!where.found||where.node<0||where.node>=(int)pool.size()){
        g_midgame_tree_reuse.misses++;
        return NIL;
    }
    const int anchor_id=where.node;
    const Node &anchor=pool[anchor_id];
    if(anchor.player!=player||!packed_mcts_key_equal(anchor.state_key,key)){
        g_midgame_tree_reuse.rejected_mismatch++;
        return NIL;
    }

    // KataGo promotion 的本引擎适配：新建 root shell，确保 root candidate/near metadata 用当前规则重算。
    Node fresh_root;
    fresh_root.init(player,board,true);
    fresh_root.state_key=key;

    // Node::init 会确定性压缩连续立即得分边。历史 own 的空间归属可因 K1 canonical key 不同，
    // 因而这里只检查未来规则真正依赖的 used / scores / 已完成盒集合。
    const unsigned int anchor_owned=anchor.board.own[0]|anchor.board.own[1];
    const unsigned int fresh_owned=fresh_root.board.own[0]|fresh_root.board.own[1];
    if(anchor.board.used!=fresh_root.board.used||anchor.player!=fresh_root.player||
       anchor.board.score[0]!=fresh_root.board.score[0]||
       anchor.board.score[1]!=fresh_root.board.score[1]||anchor_owned!=fresh_owned){
        g_midgame_tree_reuse.rejected_mismatch++;
        return NIL;
    }

    int carried_visits=0;
    // 仅 literal edge 对齐，绝不把旧 tree-node 的候选索引直接解释成新 root 索引。
    for(int i=0;i<(int)fresh_root.edge.size();i++){
        int e=fresh_root.edge[i];
        for(int j=0;j<(int)anchor.edge.size();j++){
            if(anchor.edge[j]!=e) continue;
            const EdgeStats &old_es=anchor.link[j];
            if(old_es.child!=NIL&&old_es.child>=0&&old_es.child<(int)pool.size()&&old_es.visits>0){
                fresh_root.link[i]=old_es;
                carried_visits+=old_es.visits;
            }
            break;
        }
    }
    if(fresh_root.can_sac&&anchor.can_sac&&fresh_root.sac_edge==anchor.sac_edge&&
       anchor.sac_link.child!=NIL&&anchor.sac_link.child>=0&&anchor.sac_link.child<(int)pool.size()&&
       anchor.sac_link.visits>0){
        fresh_root.sac_link=anchor.sac_link;
        carried_visits+=anchor.sac_link.visits;
    }

    if(carried_visits<TREE_REUSE_MIN_CARRIED_ACTION_VISITS){
        g_midgame_tree_reuse.rejected_too_small++;
        return NIL;
    }

    const int old_n=(int)pool.size();
    vector<unsigned char> keep((size_t)old_n,0);
    vector<int> stack;
    stack.reserve(min(old_n,65536));
    auto seed_child=[&](int ch){
        if(ch>=0&&ch<old_n&&ch!=anchor_id&&!keep[(size_t)ch]){
            keep[(size_t)ch]=1;
            stack.push_back(ch);
        }
    };
    for(const EdgeStats &es:fresh_root.link) seed_child(es.child);
    if(fresh_root.can_sac) seed_child(fresh_root.sac_link.child);

    // 只 sweep 保留从嫁接根动作真正可达的后继 DAG；严格 used 单调保证无环，但 visited 仍防转置重复。
    for(size_t pos=0;pos<stack.size();pos++){
        int u=stack[pos];
        const Node &nd=pool[u];
        for(const EdgeStats &es:nd.link) seed_child(es.child);
        if(nd.can_sac) seed_child(nd.sac_link.child);
    }
    const int keep_count=(int)stack.size();
    if(keep_count<=0){
        g_midgame_tree_reuse.rejected_too_small++;
        return NIL;
    }

    vector<int> old_to_new((size_t)old_n,NIL);
    for(int i=0;i<keep_count;i++) old_to_new[(size_t)stack[(size_t)i]]=i+1; // 0 留给 fresh root

    // 在 reset epoch 前保存所有仍可达节点的原始 DAG key。Node.board 可能已做 greedy 压缩，不能反推 key。
    vector<SavedDAGEntryForReuse> saved_entries;
    saved_entries.reserve(min((size_t)keep_count,mcts_dag_index.size()));
    for(const MCTSDAGHashSlot &slot:mcts_dag_index.table){
        if(slot.epoch!=mcts_dag_index.current_epoch) continue;
        int old_id=slot.node;
        if(old_id<0||old_id>=old_n||old_id==anchor_id) continue;
        if(old_to_new[(size_t)old_id]==NIL) continue;
        saved_entries.push_back({PackedMCTSKey{slot.used,slot.meta},old_id});
    }

    vector<Node> old_pool;
    old_pool.swap(pool);

    // 先只按保留规模申请，避免 old MAXNODE capacity 与新 MAXNODE capacity 同时常驻造成瞬时内存翻倍。
    size_t compact_cap=min((size_t)MAXNODE,
                           max((size_t)keep_count+1,(size_t)min(MAXNODE,keep_count+4096)));
    pool.reserve(compact_cap);
    pool.push_back(std::move(fresh_root));
    for(int old_id:stack) pool.push_back(std::move(old_pool[(size_t)old_id]));

    auto remap_child=[&](int old_id)->int{
        if(old_id<0||old_id>=old_n) return NIL;
        return old_to_new[(size_t)old_id];
    };
    for(Node &nd:pool){
        for(EdgeStats &es:nd.link) es.child=remap_child(es.child);
        if(nd.can_sac) nd.sac_link.child=remap_child(nd.sac_link.child);
    }

    // 新根状态级计数只由成功嫁接的“本父动作真实样本”重建；不携带 anchor 的直接 rollout state visits。
    Node &root=pool[0];
    root.visits=0;
    root.action_visits=0;
    root.value_sum=0.0;
    root.margin_sum=0.0;
    for(const EdgeStats &es:root.link){
        if(es.child==NIL||es.visits<=0) continue;
        root.visits+=es.visits;
        root.action_visits+=es.visits;
        root.value_sum+=es.value_sum;
        root.margin_sum+=es.margin_sum;
    }
    if(root.can_sac&&root.sac_link.child!=NIL&&root.sac_link.visits>0){
        root.visits+=root.sac_link.visits;
        root.action_visits+=root.sac_link.visits;
        root.value_sum+=root.sac_link.value_sum;
        root.margin_sum+=root.sac_link.margin_sum;
    }
    const int rebuilt_root_action_visits=root.action_visits;

    // 旧 pool 先释放，再恢复 K2 的 MAXNODE reserve，避免 promotion 峰值内存翻倍。
    // reserve 可能移动 pool，之后禁止继续使用上面的 root 引用。
    vector<Node>().swap(old_pool);
    pool.reserve(min(MAXNODE,32768));

    // 新根仿照 KataGo 保持为 root-only shell，不登记到 DAG；仅重建其下可达状态表。
    mcts_dag_index.reset();
    int retained_dag=0;
    for(const SavedDAGEntryForReuse &se:saved_entries){
        int new_id=old_to_new[(size_t)se.old_node];
        if(new_id==NIL) continue;
        MCTSDAGLookup dst=mcts_dag_index.lookup(se.key);
        if(dst.found) continue;
        if(dst.insertable&&mcts_dag_index.can_register()&&mcts_dag_index.insert_at(dst,se.key,new_id))
            retained_dag++;
    }
    // rebuild 的内部 lookup 不计入本回合搜索诊断，只保留 entry_count/table 本身。
    mcts_dag_index.hits=0;
    mcts_dag_index.misses=0;
    mcts_dag_index.capacity_skips=0;
    mcts_dag_index.score_equiv_hits=0;
    mcts_dag_index.lookup_calls=0;
    mcts_dag_index.total_probes=0;
    mcts_dag_index.full_scans=0;
    mcts_dag_index.max_probe=0;

    g_midgame_tree_reuse.hits++;
    g_midgame_tree_reuse.last_old_nodes=old_n;
    g_midgame_tree_reuse.last_retained_nodes=keep_count;
    g_midgame_tree_reuse.last_retained_dag=retained_dag;
    g_midgame_tree_reuse.last_carried_action_visits=rebuilt_root_action_visits;

#if SAU_DEBUG_STDERR
    cerr<<"TREE_REUSE hit=1 used="<<used_edges
        <<" old_nodes="<<old_n
        <<" retained_nodes="<<keep_count
        <<" retained_dag="<<retained_dag
        <<" carried_root_action_visits="<<rebuilt_root_action_visits
        <<" root_edges="<<pool[0].edge.size()<<'\n';
#endif
    return 0;
#endif
}

static int prepare_mcts_root_with_optional_reuse(int player,const Board &board){
    const int used_edges=__builtin_popcountll(board.used);
#if ENABLE_MIDGAME_TREE_REUSE && ENABLE_MCTS_DAG
    if(tree_reuse_phase_eligible(used_edges)){
        int root=try_promote_reused_midgame_root(player,board);
        if(root!=NIL) return root;
    }
#endif
    return build_cold_mcts_root(player,board);
}

static inline void tree_reuse_note_completed_mcts(int player,const Board &board){
#if ENABLE_MIDGAME_TREE_REUSE && ENABLE_MCTS_DAG
    int used_edges=__builtin_popcountll(board.used);
    if(tree_reuse_phase_eligible(used_edges)){
        g_midgame_tree_reuse.ready=true;
        g_midgame_tree_reuse.owner_player=player;
        g_midgame_tree_reuse.last_root_used=used_edges;
    }else{
        tree_reuse_invalidate_context();
    }
#else
    (void)player;(void)board;
#endif
}

inline void node_backprop_one(int u,const SimulationResult &r){
    Node &nd=pool[u];
    nd.visits++;
    nd.value_sum+=r.win;
    nd.margin_sum+=r.margin;
}

inline void edge_backprop_one(int parent,EdgeStats &es,const SimulationResult &r){
    es.visits++;
    es.value_sum+=r.win;
    es.margin_sum+=r.margin;
    if(parent!=NIL) pool[parent].action_visits++;
}

SimulationResult node_simulation_result(int u,int root_player,RAVETrace *trace=nullptr){
    const Node &nd=pool[u];
    if(LateExact::external_time_up()) return deadline_quick_eval(nd.board,root_player);
    // Node::init 可能在节点内部压缩了连续得分动作。该主变化未逐边暴露，
    // 因此只能保留此前 quiet-safe 前缀，禁止把压缩动作之后的边反馈给根 RAVE。
    if(nd.greedy_edge!=NIL) rave_trace_stop(trace);
    if(nd.winner!=-1){
        int diff=nd.board.score[root_player]-nd.board.score[root_player^1];
        return {(diff>0)?1.0:0.0,max(-1.0,min(1.0,diff/25.0))};
    }
    return rollout(nd.board,nd.player,root_player,trace);
}

// 所有 Q 都是根玩家胜率。父状态的行动方决定最大化 Q 还是 1-Q；
// 确定后继状态的共享价值只进入 exploitation，探索强度严格属于当前父动作。
double edge_ucb_from_parent(int parent,int edge,const EdgeStats &es,int root_player,
                            double k=MCTS_UCB_K){
    if(es.visits==0) return numeric_limits<double>::infinity();
    double q=edge_mean_root_with_state_prior(es);
    // 仅根节点且真实总落边数 < 4 时融合保守 RAVE；子树和根终选不使用。
    q=root_rave_mix_q(parent,edge,es,q);
    double exploit=(pool[parent].player==root_player)?q:(1.0-q);
    double explore=k*sqrt(log(1.0+(double)max(pool[parent].action_visits,1)) /
                          (double)es.visits);
    return exploit+explore;
}

// 在当前允许开放的候选前缀中，展开第一条尚未展开的父动作。
// 返回动作下标；即使状态表已满，只要节点池尚有容量仍会退化创建普通节点。
int node_expand_next(int u,int open_limit){
    int total=min(open_limit,(int)pool[u].edge.size());
    for(int i=0;i<total;i++){
        if(pool[u].link[i].child!=NIL) continue;
        Board nb=pool[u].board;
        int player=pool[u].player;
        int e=pool[u].edge[i];
        int np=nb.do_action(player,e);
        int child=new_node(np,nb,false);
        if(child==NIL) continue;
        pool[u].link[i].child=child;
        return i;
    }
    return NIL;
}

int node_expanded_count(int u,int limit=-1){
    if(limit<0||limit>(int)pool[u].link.size()) limit=(int)pool[u].link.size();
    int cnt=0;
    for(int i=0;i<limit;i++) cnt+=(pool[u].link[i].child!=NIL);
    return cnt;
}

// 根据真正的出边动作样本数分阶段开放动作。直接从状态开始的 Rollout 只更新
// 状态估值，不会推动候选扩宽；不同转置路径真正选择该状态动作时才共同推进。
int node_open_candidate_limit(int u){
    const Node &nd=pool[u];
    int total=(int)nd.edge.size();
    if(total<=0) return 0;

#if ENABLE_PROGRESSIVE_WIDENING
    double pw_c=PW_C, pw_alpha=PW_ALPHA;
    if(nd.primary_count>=WIDE_PW_PRIMARY_THRESHOLD){
        pw_c=WIDE_PW_C;
        pw_alpha=WIDE_PW_ALPHA;
    }
    int base=max(2,(int)floor(pw_c*pow((double)max(nd.action_visits,1),pw_alpha)));
#else
    int base=total;
#endif

    int primary=min(nd.primary_count,total);
    if(primary<=0) primary=min(total,base);
    int limit=min(primary,base);

    int safeEnd=min(nd.deferred_safe_end,total);
    int safeTrigger=DEFERRED_SAFE_OPEN_VISITS,dangerTrigger=DEFERRED_DANGER_OPEN_VISITS;
#if ENABLE_ADAPTIVE_DEFERRED_WIDENING
    if(nd.root_node){
        safeTrigger=max((int)ROOT_DEFERRED_SAFE_MIN_VISITS,3*max(primary,1));
        dangerTrigger=max((int)ROOT_DEFERRED_DANGER_MIN_VISITS,8*max(safeEnd,1));
    }else{
        safeTrigger=max((int)TREE_DEFERRED_SAFE_MIN_VISITS,2*max(primary,1));
        dangerTrigger=max((int)TREE_DEFERRED_DANGER_MIN_VISITS,5*max(safeEnd,1));
    }
#endif
    if(nd.action_visits>=safeTrigger&&safeEnd>primary){
        double x=(double)(nd.action_visits-safeTrigger+1);
        int extra=max(1,(int)floor(DEFERRED_PW_C*pow(x,DEFERRED_PW_ALPHA)));
        limit=max(limit,min(safeEnd,primary+extra));
    }

    if(nd.action_visits>=dangerTrigger&&total>safeEnd){
        double x=(double)(nd.action_visits-dangerTrigger+1);
        int extra=max(1,(int)floor(0.75*DEFERRED_PW_C*pow(x,DEFERRED_PW_ALPHA)));
        limit=max(limit,min(total,safeEnd+extra));
    }
    return min(total,limit);
}

// 一次保守 DAG-MCTS 迭代：状态估值共享，父动作统计与扩宽进度保持语义分离。
SimulationResult node_uct(int u,int root_player,int &total,RAVETrace *trace=nullptr){
    if(LateExact::external_time_up()) return deadline_quick_eval(pool[u].board,root_player);
    SimulationResult cached_exact;
    if(exact_cache_rollout_result(pool[u].board,pool[u].player,root_player,cached_exact)){
        rave_trace_stop(trace);
        node_backprop_one(u,cached_exact);total++;return cached_exact;
    }
    // 已存在节点也可能在 Node::init 中压缩过得分序列；进入其后续树动作前必须截断 AMAF。
    if(pool[u].greedy_edge!=NIL) rave_trace_stop(trace);
    if(pool[u].winner!=-1){
        SimulationResult r=node_simulation_result(u,root_player,trace);
        node_backprop_one(u,r);
        total++;
        return r;
    }

    int open_limit=node_open_candidate_limit(u);
    SimulationResult result;
    bool got_sample=false;

    int expanded_idx=node_expand_next(u,open_limit);
    if(expanded_idx!=NIL){
        int child=pool[u].link[expanded_idx].child;
        rave_trace_record(trace,pool[u].board,pool[u].player,pool[u].edge[expanded_idx]);
        result=node_simulation_result(child,root_player,trace);
        node_backprop_one(child,result);
        edge_backprop_one(u,pool[u].link[expanded_idx],result);
        total++;
        got_sample=true;
    }

    if(!got_sample){
        int best_idx=NIL;
        bool best_sac=false;
        double best_score=-1e100;

        for(int i=0;i<(int)pool[u].link.size();i++){
            const EdgeStats &es=pool[u].link[i];
            if(es.child==NIL) continue;
            double score=edge_ucb_from_parent(u,pool[u].edge[i],es,root_player);
            if(score>best_score){
                best_score=score;
                best_idx=i;
                best_sac=false;
            }
        }
        if(pool[u].can_sac&&pool[u].sac_link.child!=NIL){
            double score=edge_ucb_from_parent(u,pool[u].sac_edge,pool[u].sac_link,root_player);
            if(score>best_score){
                best_score=score;
                best_idx=NIL;
                best_sac=true;
            }
        }

        if(best_sac){
            rave_trace_stop(trace);
            result=node_uct(pool[u].sac_link.child,root_player,total,trace);
            edge_backprop_one(u,pool[u].sac_link,result);
            got_sample=true;
        }else if(best_idx!=NIL){
            rave_trace_record(trace,pool[u].board,pool[u].player,pool[u].edge[best_idx]);
            result=node_uct(pool[u].link[best_idx].child,root_player,total,trace);
            edge_backprop_one(u,pool[u].link[best_idx],result);
            got_sample=true;
        }
    }

    // 节点池满且当前状态没有可用已展开动作时，冻结结构并从本状态继续模拟。
    if(!got_sample){
        result=node_simulation_result(u,root_player,trace);
        total++;
    }

    node_backprop_one(u,result);
    return result;
}

// 根预热也严格更新“根动作边 + 后继状态 + 根状态”各一次。
void root_sample_edge_once(int root,int idx,int root_player,int &total){
    if(root==NIL||idx<0||idx>=(int)pool[root].link.size()) return;
    EdgeStats &es=pool[root].link[idx];
    if(es.child==NIL) return;
    RAVETrace trace;
    RAVETrace *trace_ptr=(g_root_rave.active&&root==g_root_rave.root)?&trace:nullptr;
    rave_trace_record(trace_ptr,pool[root].board,pool[root].player,pool[root].edge[idx]);
    SimulationResult r=node_simulation_result(es.child,root_player,trace_ptr);
    if(trace_ptr) root_rave_update(trace,r);
    node_backprop_one(es.child,r);
    edge_backprop_one(root,es,r);
    node_backprop_one(root,r);
    total++;
}

void root_sample_sac_once(int root,int root_player,int &total){
    if(root==NIL||!pool[root].can_sac||pool[root].sac_link.child==NIL) return;
    EdgeStats &es=pool[root].sac_link;
    RAVETrace trace;
    RAVETrace *trace_ptr=(g_root_rave.active&&root==g_root_rave.root)?&trace:nullptr;
    rave_trace_stop(trace_ptr);
    SimulationResult r=node_simulation_result(es.child,root_player,trace_ptr);
    if(trace_ptr) root_rave_update(trace,r);
    node_backprop_one(es.child,r);
    edge_backprop_one(root,es,r);
    node_backprop_one(root,r);
    total++;
}

struct SearchResult{
    int edge=NIL;
    int best_safe_edge=NIL;
    double win_prob=0.0;
    double best_safe_win_prob=0.0;
    double mean_margin=0.0;
    double best_safe_mean_margin=0.0;
    double best_safe_near_win=0.5;
    double best_safe_near_margin=0.0;
    int visits=0;
    int best_safe_visits=0;
    bool best_safe_near_known=false;
    bool best_safe_near_exact=false;
    bool best_safe_theory_proven=false;
    bool theory_proven=false;
    bool strategic=false;
};

SearchResult node_search(int root,double lim){
    SearchResult ans;
    if(root==NIL) return ans;
    if(pool[root].winner!=-1){
        if(pool[root].greedy_edge!=NIL) ans.edge=pool[root].greedy_edge;
        return ans;
    }

    const int root_player=pool[root].player;
    root_rave_begin(root);
    int total=0;
    auto st=chrono::steady_clock::now();

    int rootQuiet=count_quiet_safe_edges(pool[root].board);
    bool nearSafePhase=(rootQuiet>0&&rootQuiet<=SAFE_PHASE_FORECAST_MAX_QUIET);
    double warmup_limit=min((double)(nearSafePhase?6.0:ROOT_WARMUP_MAX_SECONDS),
                            max(0.05,lim*(nearSafePhase?0.16:ROOT_WARMUP_FRACTION)));
    auto elapsed=[&](){
        return chrono::duration<double>(chrono::steady_clock::now()-st).count();
    };
    int warmup_target=min(pool[root].primary_count,(int)pool[root].edge.size());
    int recommended_target=min(pool[root].recommended_count,warmup_target);

    // A1. 先展开所有推荐候选，每条根动作至少一个本地真实样本。
    while(node_expanded_count(root,recommended_target)<recommended_target&&
          elapsed()<warmup_limit*0.28){
        int idx=node_expand_next(root,recommended_target);
        if(idx==NIL) break;
        root_sample_edge_once(root,idx,root_player,total);
    }

    // A2. 推荐根动作先达到 EARLY 样本数。判断可靠性始终看根 EdgeStats，而非共享 child.visits。
    int earlyTarget=max(1,(int)RECOMMENDED_ROOT_EARLY_SAMPLES);
    for(int i=0;i<recommended_target;i++){
        if(pool[root].link[i].child==NIL) continue;
        while(pool[root].link[i].visits<earlyTarget&&elapsed()<warmup_limit*0.42)
            root_sample_edge_once(root,i,root_player,total);
        if(elapsed()>=warmup_limit*0.42) break;
    }

    // B. 继续展开普通主候选，每条根动作至少 NORMAL 个本地样本。
    while(node_expanded_count(root,warmup_target)<warmup_target&&
          elapsed()<warmup_limit*0.78){
        int idx=node_expand_next(root,warmup_target);
        if(idx==NIL) break;
        int target=max(1,(int)NORMAL_ROOT_WARMUP_SAMPLES);
        while(pool[root].link[idx].visits<target&&elapsed()<warmup_limit*0.78)
            root_sample_edge_once(root,idx,root_player,total);
    }

    // C. 推荐候选补足更多本父动作样本，随后统一交给 DAG-UCB。
    int recommendedVisits=max(earlyTarget,(int)RECOMMENDED_ROOT_WARMUP_SAMPLES);
    for(int i=0;i<recommended_target;i++){
        if(pool[root].link[i].child==NIL) continue;
        while(pool[root].link[i].visits<recommendedVisits&&elapsed()<warmup_limit)
            root_sample_edge_once(root,i,root_player,total);
        if(elapsed()>=warmup_limit) break;
    }

#if ENABLE_SAFE_PHASE_FORECAST
    if(nearSafePhase){
        int targetVisits=max(1,(int)SAFE_PHASE_ROOT_WARMUP_SAMPLES);
        for(int i=0;i<(int)pool[root].link.size();i++){
            if(pool[root].link[i].child==NIL) continue;
            while(pool[root].link[i].visits<targetVisits&&elapsed()<warmup_limit)
                root_sample_edge_once(root,i,root_player,total);
            if(elapsed()>=warmup_limit) break;
        }
    }
#endif

    if(pool[root].can_sac&&pool[root].sac_link.child!=NIL&&
       pool[root].sac_link.visits==0&&elapsed()<warmup_limit){
        root_sample_sac_once(root,root_player,total);
    }

#if ENABLE_STOP_EARLY
    int stable_checks=0;
    int last_robust_child=NIL;
#endif
    for(int i=1;i<=UPP;i++){
        // V5.4.2a stable：每次 UCT 迭代检查统一 deadline，不再每 128 次才看钟。
        if(LateExact::external_time_up()||elapsed()>=lim) break;
        RAVETrace trace;
        RAVETrace *trace_ptr=g_root_rave.active?&trace:nullptr;
        SimulationResult iter_result=node_uct(root,root_player,total,trace_ptr);
        if(trace_ptr) root_rave_update(trace,iter_result);

        if((i&127)==0){
            double t=chrono::duration<double>(chrono::steady_clock::now()-st).count();
            if(t>lim) break;
#if ENABLE_STOP_EARLY
            if(t>lim*0.68&&
               node_expanded_count(root)>=node_open_candidate_limit(root)){
                int best=NIL,best_vis=-1,second_vis=-1;
                for(const EdgeStats &es:pool[root].link){
                    if(es.child==NIL) continue;
                    int v=es.visits;
                    if(v>best_vis){
                        second_vis=best_vis;best_vis=v;best=es.child;
                    }else if(v>second_vis) second_vis=v;
                }
                if(pool[root].can_sac&&pool[root].sac_link.child!=NIL){
                    int v=pool[root].sac_link.visits;
                    if(v>best_vis){
                        second_vis=best_vis;best_vis=v;best=pool[root].sac_link.child;
                    }else if(v>second_vis) second_vis=v;
                }

                if(best!=NIL&&best==last_robust_child&&
                   best_vis>=96&&best_vis>=max(2*max(second_vis,1),96)){
                    stable_checks++;
                }else{
                    stable_checks=0;
                    last_robust_child=best;
                }
                if(stable_checks>=10) break;
            }
#endif
        }
    }

#if SAU_DEBUG_STDERR && ENABLE_ROOT_RAVE
    if(g_root_rave.active){
        int nonzero=0;
        for(int e=0;e<ecnt;e++) nonzero+=(g_root_rave.visits[e]>0);
        double mean_beta=g_root_rave.beta_calls?
            g_root_rave.beta_sum/(double)g_root_rave.beta_calls:0.0;
        cerr<<"ROOT_RAVE active=1 used="<<__builtin_popcountll(pool[root].board.used)
            <<" traces="<<g_root_rave.traces
            <<" updates="<<g_root_rave.updates
            <<" nonzero="<<nonzero
            <<" mean_beta="<<fixed<<setprecision(4)<<mean_beta
            <<" symmetry="<<(g_root_rave.symmetry_active?1:0)
            <<" sym_group="<<g_root_rave.symmetry_stabilizer_size
            <<" candidates="<<g_root_rave.symmetry_original_count
            <<"->"<<g_root_rave.symmetry_merged_count<<'\n';
    }
#endif

    struct Branch{
        int edge=NIL,child=NIL;
        double p=0.0;
        double margin=0.0;
        double nearWin=0.5;
        double nearMargin=0.0;
        int vis=0;
        bool provenWin=false;
        bool safe=false;
        bool strategic=false;
        bool nearKnown=false;
        bool nearExact=false;
        bool sac=false;
    };

    vector<Branch> branches;
    for(int i=0;i<(int)pool[root].link.size()&&i<(int)pool[root].edge.size();i++){
        const EdgeStats &es=pool[root].link[i];
        if(es.child==NIL) continue;
        int e=pool[root].edge[i];
        Branch br;
        br.edge=e;
        br.child=es.child;
        br.p=edge_mean_root(es);
        br.margin=edge_mean_margin_root(es);
        br.vis=es.visits;
        br.provenWin=(pool[es.child].winner==root_player);
        br.safe=!pool[root].board.bad_edge_check(e)||pool[root].board.good_edge_check(e);
        br.strategic=is_two_chain_middle_edge(pool[root].board,e)||(!br.safe);
        if(i<(int)g_root_edge_meta.near_known.size()&&g_root_edge_meta.near_known[i]){
            br.nearKnown=true;
            br.nearExact=(i<(int)g_root_edge_meta.near_exact.size()&&g_root_edge_meta.near_exact[i]);
            br.nearWin=g_root_edge_meta.near_win[i];
            br.nearMargin=g_root_edge_meta.near_margin[i];
        }
        branches.push_back(br);
    }

    if(pool[root].can_sac&&pool[root].sac_link.child!=NIL){
        const EdgeStats &es=pool[root].sac_link;
        Branch br;
        br.edge=pool[root].sac_edge;
        br.child=es.child;
        br.p=edge_mean_root(es);
        br.margin=edge_mean_margin_root(es);
        br.vis=es.visits;
        br.provenWin=(pool[es.child].winner==root_player);
        br.safe=!pool[root].board.bad_edge_check(br.edge)||pool[root].board.good_edge_check(br.edge);
        br.strategic=true;
        br.sac=true;
        branches.push_back(br);
    }

    int dynamicMinVisits=max((int)ROOT_SELECTION_MIN_VISITS,
        min((int)ROOT_SELECTION_MAX_DYNAMIC_VISITS,
            (int)ceil(ROOT_SELECTION_VISIT_FRACTION*(double)max(pool[root].visits,1))));

    auto better=[&](const Branch &a,const Branch &b){
        if(a.provenWin!=b.provenWin) return a.provenWin>b.provenWin;

        const bool a_ready=a.vis>=dynamicMinVisits;
        const bool b_ready=b.vis>=dynamicMinVisits;
        if(a_ready!=b_ready) return a_ready>b_ready;
        if(a_ready&&b_ready){
            if(fabs(a.p-b.p)>SAFE_PHASE_MCTS_CLOSE_EPS) return a.p>b.p;

            if(a.nearKnown&&b.nearKnown){
                if(a.nearExact!=b.nearExact&&fabs(a.nearWin-b.nearWin)>1e-12)
                    return a.nearWin>b.nearWin;
                if(fabs(a.nearWin-b.nearWin)>SAFE_PHASE_FORECAST_WIN_EPS)
                    return a.nearWin>b.nearWin;
                if(fabs(a.nearMargin-b.nearMargin)>SAFE_PHASE_FORECAST_MARGIN_EPS)
                    return a.nearMargin>b.nearMargin;
            }else if(a.nearKnown!=b.nearKnown){
                const Branch &known=a.nearKnown?a:b;
                if(known.nearExact&&(known.nearWin>=1.0-1e-12||known.nearWin<=1e-12))
                    return a.nearKnown?(known.nearWin>0.5):(known.nearWin<=0.5);
            }

            if(fabs(a.p-b.p)>ROOT_SELECTION_WIN_EPS) return a.p>b.p;
            bool loss_like=max(a.p,b.p)<=LOSS_MARGIN_WIN_THRESHOLD;
            if(loss_like&&fabs(a.margin-b.margin)>ROOT_SELECTION_MARGIN_EPS) return a.margin>b.margin;
            if(a.vis!=b.vis) return a.vis>b.vis;
            if(fabs(a.p-b.p)>1e-12) return a.p>b.p;
            if(loss_like&&fabs(a.margin-b.margin)>1e-12) return a.margin>b.margin;
        }else{
            if(a.vis!=b.vis) return a.vis>b.vis;
            if(a.nearKnown&&b.nearKnown){
                if(fabs(a.nearWin-b.nearWin)>SAFE_PHASE_FORECAST_WIN_EPS)
                    return a.nearWin>b.nearWin;
                if(fabs(a.nearMargin-b.nearMargin)>SAFE_PHASE_FORECAST_MARGIN_EPS)
                    return a.nearMargin>b.nearMargin;
            }
            if(fabs(a.p-b.p)>1e-12) return a.p>b.p;
        }
        return a.edge<b.edge;
    };

    Branch best,bestSafe;
    bool have=false,haveSafe=false;
    for(const Branch &br:branches){
        if(br.vis<=0) continue;
        if(!have||better(br,best)){
            best=br;
            have=true;
        }
        if(br.safe&&(!haveSafe||better(br,bestSafe))){
            bestSafe=br;
            haveSafe=true;
        }
    }
    if(haveSafe){
        ans.best_safe_edge=bestSafe.edge;
        ans.best_safe_win_prob=bestSafe.p;
        ans.best_safe_mean_margin=bestSafe.margin;
        ans.best_safe_visits=bestSafe.vis;
        ans.best_safe_near_known=bestSafe.nearKnown;
        ans.best_safe_near_exact=bestSafe.nearExact;
        ans.best_safe_near_win=bestSafe.nearWin;
        ans.best_safe_near_margin=bestSafe.nearMargin;
        ans.best_safe_theory_proven=bestSafe.provenWin;
    }

    if(pool[root].greedy_edge!=NIL){
        Branch sacBest,normalBest;
        bool haveSac=false,haveNormal=false;
        for(const Branch &br:branches){
            if(br.vis<=0) continue;
            if(br.sac){
                sacBest=br;
                haveSac=true;
            }else if(!haveNormal||better(br,normalBest)){
                normalBest=br;
                haveNormal=true;
            }
        }

        double normalP=haveNormal?normalBest.p:0.0;
        double normalMargin=haveNormal?normalBest.margin:-1.0;
        bool sac_margin_better=haveSac&&haveNormal&&
            max(sacBest.p,normalP)<=LOSS_MARGIN_WIN_THRESHOLD&&
            fabs(sacBest.p-normalP)<=ROOT_SELECTION_WIN_EPS&&
            sacBest.margin>normalMargin+ROOT_SELECTION_MARGIN_EPS;
        if(haveSac&&(sacBest.provenWin||sacBest.p>normalP+0.02||sac_margin_better)){
            best=sacBest;
            have=true;
        }else{
            ans.edge=pool[root].greedy_edge;
            ans.win_prob=normalP;
            ans.mean_margin=normalMargin;
            ans.visits=haveNormal?normalBest.vis:0;
            ans.theory_proven=haveNormal&&normalBest.provenWin;
            ans.strategic=false;
            return ans;
        }
    }

    if(have){
        ans.edge=best.edge;
        ans.win_prob=best.p;
        ans.mean_margin=best.margin;
        ans.visits=best.vis;
        ans.theory_proven=best.provenWin;
        ans.strategic=best.strategic;
    }
    return ans;
}


struct Bot{
    int player;
#if ENABLE_TIME_MANAGEMENT
    static int search_calls;

    static void reset_time_manager(){
        search_calls=0;
    }

    static double compute_time_budget(const Board &board){
#ifdef FAST_TEST
        (void)board;
        return 0.02;
#else
        (void)board;
        // Botzone has an independent per-run/per-turn clock, not a transferable whole-game bank.
        // C/C++ first run gets 2x the normal limit, so search uses 1.80s then 0.90s.
        return search_calls==0?(double)FIRST_SEARCH_MAX_SECONDS:
                               (double)COMPLEX_SEARCH_MAX_SECONDS;
#endif
    }

    static void account_time(double elapsed){
        (void)elapsed;
        search_calls++;
    }
#endif

    Bot(int p=0):player(p){}

    int get_action(const Board &src){
        auto st=chrono::steady_clock::now();
        LateExact::clear_active_cache();
        auto finish=[&](int e){
            LateExact::clear_external_deadline();
#if ENABLE_TIME_MANAGEMENT
            double elapsed=chrono::duration<double>(chrono::steady_clock::now()-st).count();
            account_time(elapsed);
#endif
            return e;
        };

        Board board=src;
        if(board.is_end()) return finish(NIL);

#if ENABLE_TIME_MANAGEMENT
        double lim=compute_time_budget(board);
#else
        int turn=__builtin_popcountll(board.used);
        double lim=(turn<=1?LIM1:LIM2);
        lim=min(lim,(double)SAU_MAX_MOVE_SECONDS);
#endif

        // 从 get_action() 入口起统一计时：Theory / Exact / MCTS / Rollout 共用同一墙钟。
        LateExact::set_external_deadline(
            st+chrono::duration_cast<chrono::steady_clock::duration>(chrono::duration<double>(lim))
        );

        int used_edges=__builtin_popcountll(board.used);
#if ENABLE_MIDGAME_TREE_REUSE
        // 前期 RAVE 和后期 LateExact 主阶段都不允许成为/延续复用链。
        if(!tree_reuse_phase_eligible(used_edges)) tree_reuse_invalidate_context();
#endif
        // Strict theory/proof is exact and keeps highest priority at every phase.
        int action=forced_theory_action(board,player,true);
        if(action!=NIL){
            bool unsafe=!board.good_edge_check(action)&&board.bad_edge_check(action);
            if(unsafe&&has_safe_edge(board)&&!is_two_chain_middle_edge(board,action)){
                int safe=first_safe_edge_deterministic(board);
                if(safe!=NIL) return finish(safe);
            }
            return finish(action);
        }

        // Botzone 1s exact handoff: strict theory first, then full LateExact only from used>=28.
        // Exact receives at most 0.50s and must leave >=0.30s for fallback/MCTS.
        bool late_exact_attempted=false;
#if ENABLE_LATE_EXACT_SOLVER
        if(used_edges>=LATE_EXACT_START_EDGES){
            late_exact_attempted=true;
            double spent=chrono::duration<double>(chrono::steady_clock::now()-st).count();
            double exact_room=max(0.0,lim-spent-(double)LATE_EXACT_FALLBACK_RESERVE_SECONDS);
            double exact_lim=min((double)LATE_EXACT_MAX_SECONDS,exact_room);
            if(exact_lim>0.005){
                LateExact::SolveResult er=LateExact::solve(board,exact_lim);
#if SAU_DEBUG_STDERR
                cerr<<"BOTZONE_LATE_EXACT used="<<used_edges
                    <<" solved="<<er.solved<<" timeout="<<er.timeout
                    <<" ms="<<er.elapsed_ms<<" nodes="<<er.nodes
                    <<" cache_hits="<<LateExact::active_cache_hits
                    <<" edge="<<er.edge<<" value="<<er.value<<'\n';
#endif
                if(er.solved&&er.edge!=NIL&&!board.edge_used(er.edge))
                    return finish(er.edge);
            }
        }
#else
        (void)used_edges;
#endif
        (void)late_exact_attempted;

        dfs_memo.clear();
        dfs_memo.reserve(1<<18);

        if(board.is_final()){
            Board b=board;
            predict_winner(b,player);
            int res=b.predict_edge;
            if(res!=NIL) return finish(res);
        }

        // V7.3.2：保留 V7.3.1 中期 Tree/DAG Reuse；根候选额外做 score-canonical D4 symmetry pruning。
        // 复用失败自动退回完全相同的 K2 reset + new root 路径。
        int root=prepare_mcts_root_with_optional_reuse(player,board);
        double used_time=chrono::duration<double>(chrono::steady_clock::now()-st).count();
        double reserve=min(0.08,max(0.02,lim*0.01));
        double left=lim-used_time-reserve;
        if(left<0.03) left=0.03;

        SearchResult sr=node_search(root,left);
        tree_reuse_note_completed_mcts(player,board);
#if SAU_DEBUG_STDERR && ENABLE_MCTS_DAG
        cerr<<"MCTS_DAG_V532 entries="<<mcts_dag_index.size()
            <<" hits="<<mcts_dag_index.hits
            <<" score_equiv_hits="<<mcts_dag_index.score_equiv_hits
            <<" misses="<<mcts_dag_index.misses
            <<" capacity_skips="<<mcts_dag_index.capacity_skips
            <<" avg_probe="<<fixed<<setprecision(3)<<mcts_dag_index.average_probes()
            <<" max_probe="<<mcts_dag_index.max_probe
            <<" nodes="<<pool.size()
            <<" root_sym="<<(g_root_symmetry_plan.active?1:0)
            <<" root_sym_group="<<g_root_symmetry_plan.stabilizer_size
            <<" root_sym_candidates="<<g_root_symmetry_plan.original_count
            <<"->"<<g_root_symmetry_plan.merged_count
#if ENABLE_MIDGAME_TREE_REUSE
            <<" reuse_attempts="<<g_midgame_tree_reuse.attempts
            <<" reuse_hits="<<g_midgame_tree_reuse.hits
            <<" reuse_misses="<<g_midgame_tree_reuse.misses
            <<" reuse_small="<<g_midgame_tree_reuse.rejected_too_small
            <<" reuse_mismatch="<<g_midgame_tree_reuse.rejected_mismatch
            <<" reuse_carried="<<g_midgame_tree_reuse.last_carried_action_visits
            <<" retained_nodes="<<g_midgame_tree_reuse.last_retained_nodes
#endif
            <<'\n';
#endif
        int res=sr.edge;
        if(res!=NIL){
            bool unsafe=!board.good_edge_check(res)&&board.bad_edge_check(res);
            if(!unsafe||!has_safe_edge(board)) return finish(res);

            // 置信度保护，而不是无条件改走安全边。
            if(sr.theory_proven) return finish(res);

            bool safeForecastStrong=sr.best_safe_near_known&&
                (sr.best_safe_near_exact?sr.best_safe_near_win>0.5:
                 (sr.best_safe_near_win>=0.65||sr.best_safe_near_margin>=1.0));

            if(is_two_chain_middle_edge(board,res)){
                int needVisits=TWO_CHAIN_MIN_VISITS+(safeForecastStrong?8:0);
                bool enough=sr.visits>=needVisits;
                double allowedGap=safeForecastStrong?-0.025:0.015;
                bool competitive=(sr.best_safe_edge==NIL||
                                  sr.win_prob+allowedGap>=sr.best_safe_win_prob);
                bool margin_better=(sr.best_safe_edge!=NIL&&
                                    max(sr.win_prob,sr.best_safe_win_prob)<=LOSS_MARGIN_WIN_THRESHOLD&&
                                    fabs(sr.win_prob-sr.best_safe_win_prob)<=ROOT_SELECTION_WIN_EPS&&
                                    sr.mean_margin+ROOT_SELECTION_MARGIN_EPS>=sr.best_safe_mean_margin);
                if(enough&&(competitive||margin_better)) return finish(res);
            }else{
                int needVisits=NORMAL_SAC_MIN_VISITS+(safeForecastStrong?16:0);
                bool enough=sr.visits>=needVisits;
                double needAdvantage=safeForecastStrong?0.07:0.04;
                bool clearly_better=(sr.best_safe_edge==NIL||
                                     sr.win_prob>=sr.best_safe_win_prob+needAdvantage);
                bool loss_margin_better=(sr.best_safe_edge!=NIL&&
                                         max(sr.win_prob,sr.best_safe_win_prob)<=LOSS_MARGIN_WIN_THRESHOLD&&
                                         fabs(sr.win_prob-sr.best_safe_win_prob)<=ROOT_SELECTION_WIN_EPS&&
                                         sr.mean_margin>=sr.best_safe_mean_margin+ROOT_SELECTION_MARGIN_EPS);
                if(enough&&(clearly_better||loss_margin_better)) return finish(res);
            }

            if(sr.best_safe_edge!=NIL) return finish(sr.best_safe_edge);
            int safe=first_safe_edge_deterministic(board);
            if(safe!=NIL) return finish(safe);
            return finish(res);
        }

        int safe=first_safe_edge_deterministic(board);
        if(safe!=NIL) return finish(safe);
        return finish(board.random_edge());
    }
};

#if ENABLE_TIME_MANAGEMENT
int Bot::search_calls=0;
#endif

// ============ Botzone Pencil / LongRunning adapter ============
// Real Botzone LongRunning:
//   1) first input is the full {requests,responses} envelope;
//   2) later inputs contain only the current request;
//   3) every response is followed by KEEP_RUNNING + flush;
//   4) process memory persists, enabling Board and Tree/DAG reuse across turns.
//   5) stdout 只允许协议内容；调试只能写 stderr。

struct BZMove{
    int x=-1,y=-1,pass=0;
};

static bool json_read_int_after_key(const string &s,const string &key,size_t begin,size_t end,int &val){
    string pat="\""+key+"\"";
    size_t p=s.find(pat,begin);
    if(p==string::npos||p>=end) return false;
    p=s.find(':',p+pat.size());
    if(p==string::npos||p>=end) return false;
    p++;
    while(p<end&&isspace((unsigned char)s[p])) p++;
    int sign=1;
    if(p<end&&s[p]=='-'){sign=-1;p++;}
    if(p>=end||!isdigit((unsigned char)s[p])) return false;
    long long x=0;
    while(p<end&&isdigit((unsigned char)s[p])){
        x=x*10+(s[p]-'0');
        p++;
    }
    val=(int)(sign*x);
    return true;
}

static bool json_parse_move_object(const string &s,size_t l,size_t r,BZMove &m){
    m=BZMove();
    bool okx=json_read_int_after_key(s,"x",l,r,m.x);
    bool oky=json_read_int_after_key(s,"y",l,r,m.y);
    int p=0;
    if(json_read_int_after_key(s,"pass",l,r,p)) m.pass=p;
    return okx&&oky;
}

static bool json_find_matching(const string &s,size_t p,char open_c,char close_c,size_t &q){
    if(p>=s.size()||s[p]!=open_c) return false;
    int dep=0;
    bool in_str=false,esc=false;
    for(size_t i=p;i<s.size();i++){
        char c=s[i];
        if(in_str){
            if(esc) esc=false;
            else if(c=='\\') esc=true;
            else if(c=='\"') in_str=false;
            continue;
        }
        if(c=='\"'){in_str=true;continue;}
        if(c==open_c) dep++;
        else if(c==close_c){
            dep--;
            if(dep==0){q=i;return true;}
        }
    }
    return false;
}

static bool json_extract_array_objects(const string &s,const string &key,vector<BZMove> &out){
    out.clear();
    string pat="\""+key+"\"";
    size_t p=s.find(pat);
    if(p==string::npos) return false;
    p=s.find('[',p+pat.size());
    if(p==string::npos) return false;
    size_t ar;
    if(!json_find_matching(s,p,'[',']',ar)) return false;
    size_t i=p+1;
    while(i<ar){
        size_t l=s.find('{',i);
        if(l==string::npos||l>=ar) break;
        size_t r;
        if(!json_find_matching(s,l,'{','}',r)||r>ar) return false;
        BZMove m;
        if(!json_parse_move_object(s,l,r+1,m)) return false;
        out.push_back(m);
        i=r+1;
    }
    return true;
}

static bool json_parse_single_request(const string &s,BZMove &m){
    size_t l=s.find('{');
    if(l==string::npos) return false;
    size_t r;
    if(!json_find_matching(s,l,'{','}',r)) return false;
    return json_parse_move_object(s,l,r+1,m);
}

static int botzone_xy_to_edge(int x,int y){
    if(x<0||x>=11||y<0||y>=11) return NIL;
    if(((x+y)&1)==0) return NIL;
    return id[x][y];
}

static pair<int,int> edge_to_botzone_xy(int e){
    if(e==NIL) return {-1,-1};
    return {ex[e],ey[e]};
}

static void apply_botzone_move(Board &board,int player,const BZMove &m){
    if(m.x<0||m.y<0) return;
    int e=botzone_xy_to_edge(m.x,m.y);
    if(e!=NIL&&!board.edge_used(e)) board.do_action(player,e);
}

static void botzone_output_response(int x,int y){
    cout<<"{\"response\":{\"x\":"<<x<<",\"y\":"<<y<<"}}\n";
    cout<<">>>BOTZONE_REQUEST_KEEP_RUNNING<<<\n";
    cout.flush();
}

static int choose_one_botzone_edge(Board &board,int my_player){
#ifdef PROTOCOL_ONLY_TEST
    (void)my_player;
    for(int i=0;i<ecnt;i++) if(!board.edge_used(i)) return i;
    return NIL;
#else
    int e=Bot(my_player).get_action(board);
    if(e!=NIL&&!board.edge_used(e)) return e;
    // Defensive fallback: always provide one legal edge if search returns NIL unexpectedly.
    for(int i=0;i<ecnt;i++) if(!board.edge_used(i)) return i;
    return NIL;
#endif
}

int main(){
    // build: botzone-pencil-longrunning-1s-integrated-reuse-v1
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    init_map();

    Board board;
    int my_player=-1;
    bool initialized=false;

    string line;
    while(getline(cin,line)){
        if(line.empty()) continue;

        BZMove current;
        if(!initialized){
            // First LongRunning turn is a normal Botzone JSON envelope with full history.
            vector<BZMove> req,res;
            if(!json_extract_array_objects(line,"requests",req)||
               !json_extract_array_objects(line,"responses",res)||req.empty()){
                // Keep preflight deterministic even on malformed input.
                botzone_output_response(-1,-1);
                continue;
            }

            // Pencil: only red's first request is (-1,-1,pass=0).
            my_player=(req[0].x==-1&&req[0].y==-1)?0:1;
            board=Board();
            reset_chain_plans();
            tree_reuse_hard_reset_all();
#if ENABLE_TIME_MANAGEMENT
            Bot::reset_time_manager();
#endif

            // Restore completed history. requests are opponent actions; responses are ours.
            size_t turns=res.size();
            for(size_t i=0;i<turns;i++){
                if(i<req.size()) apply_botzone_move(board,my_player^1,req[i]);
                apply_botzone_move(board,my_player,res[i]);
            }
            current=req.back();
            if(req.size()>turns) apply_botzone_move(board,my_player^1,current);
            initialized=true;
        }else{
            // After KEEP_RUNNING Botzone sends only this turn's request object.
            if(!json_parse_single_request(line,current)){
                botzone_output_response(-1,-1);
                continue;
            }
            apply_botzone_move(board,my_player^1,current);
        }

        // pass=1 means the opponent just scored and must continue; this Bot must emit a pass.
        if(current.pass==1){
            botzone_output_response(-1,-1);
            continue;
        }

        int e=choose_one_botzone_edge(board,my_player);
        auto [x,y]=edge_to_botzone_xy(e);
        if(e!=NIL) apply_botzone_move(board,my_player,BZMove{x,y,0});
        botzone_output_response(x,y);
    }
    return 0;
}

#undef main

// Combination experiment: independent switches; default is full winning-decision combination.
// 0=baseline, 1=refit, 2=refit+2way, 3=refit+MTD,
// 4=refit+2way+MTD, 5=refit+2way+MTD+WinProof.
static int ob_combo_variant=5;
#ifndef RESEARCH_GATE_LEFT
#define RESEARCH_GATE_LEFT 37
#endif
#ifndef RESEARCH_GATE_SAFE
#define RESEARCH_GATE_SAFE 15
#endif
static constexpr int OB_ROOT_EXACT_MAX_LEFT=RESEARCH_GATE_LEFT;
static constexpr int OB_ROOT_EXACT_MAX_SAFE=RESEARCH_GATE_SAFE;
// res 为落子前剩余空边数，两项条件必须同时满足。
inline bool ob_root_exact_gate(int res,int safe){
    return res<=OB_ROOT_EXACT_MAX_LEFT&&safe<=OB_ROOT_EXACT_MAX_SAFE;
}
// ===== OracleBox game.hpp =====
#include <bits/stdc++.h>
namespace ob {
using U64=uint64_t;
using Clock=std::chrono::steady_clock;
inline double seconds(){return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();}
inline int pop_soft(U64 x){
    x=x-((x>>1)&0x5555555555555555ULL);
    x=(x&0x3333333333333333ULL)+((x>>2)&0x3333333333333333ULL);
    return int((((x+(x>>4))&0x0f0f0f0f0f0f0f0fULL)*0x0101010101010101ULL)>>56);
}
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("popcnt"))) inline int pop_hw(U64 x){return __builtin_popcountll(x);}
#endif
inline int pop(U64 x){
#if defined(__x86_64__) && defined(__GNUC__)
    static const bool hw=__builtin_cpu_supports("popcnt");
    return hw?pop_hw(x):pop_soft(x);
#else
    return pop_soft(x);
#endif
}
inline int first(U64 x){return __builtin_ctzll(x);}
struct RNG {
    U64 x;
    explicit RNG(U64 seed=1):x(seed?seed:1){}
    U64 next(){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
    int pick(int n){return int(next()%n);}
    double unit(){return (next()>>11)*0x1.0p-53;}
};
struct Component {int size=0; bool loop=false; std::vector<int> boxes,edges;};
struct Board {
    int n,E,B,S;
    U64 full;
    std::array<int,60> x{},y{},cnt{};
    int eid[11][11],adj[60][2],bedge[25][4],sym[8][60];
    std::array<U64,25> bm{};
    U64 lookup[8][8][256]{};
    explicit Board(int size=5):n(size),E(2*size*(size+1)),B(size*size),S(2*size+1){
        if(n<1||n>5)throw std::runtime_error("board size must be 1..5");
        full=(1ULL<<E)-1;memset(eid,-1,sizeof eid);memset(adj,-1,sizeof adj);
        int k=0;
        for(int yy=0;yy<S;yy++)for(int xx=0;xx<S;xx++)if((xx+yy)&1){
            eid[xx][yy]=k;x[k]=xx;y[k]=yy;k++;
        }
        for(int by=0;by<n;by++)for(int bx=0;bx<n;bx++){
            int b=by*n+bx,xx=2*bx+1,yy=2*by+1;
            int a[4]={eid[xx-1][yy],eid[xx+1][yy],eid[xx][yy-1],eid[xx][yy+1]};
            for(int j=0;j<4;j++){int e=a[j];bedge[b][j]=e;bm[b]|=1ULL<<e;adj[e][cnt[e]++]=b;}
        }
        for(int t=0;t<8;t++)for(int e=0;e<E;e++){
            int xx=x[e],yy=y[e];if(t>=4)xx=S-1-xx;
            for(int j=0;j<(t&3);j++){int z=xx;xx=S-1-yy;yy=z;}
            sym[t][e]=eid[xx][yy];
        }
        for(int t=0;t<8;t++)for(int b=0;b<8;b++)for(int v=1;v<256;v++){
            int j=__builtin_ctz(v),e=8*b+j;
            lookup[t][b][v]=lookup[t][b][v&(v-1)]|(e<E?1ULL<<sym[t][e]:0);
        }
    }
    int id(int xx,int yy)const{return xx>=0&&xx<S&&yy>=0&&yy<S?eid[xx][yy]:-1;}
    int gain(U64 s,int e)const{
        U64 z=s|(1ULL<<e);int r=0;
        for(int j=0;j<cnt[e];j++){int b=adj[e][j];r+=(z&bm[b])==bm[b];}return r;
    }
    int remaining(U64 s)const{int r=B;for(int b=0;b<B;b++)r-=(s&bm[b])==bm[b];return r;}
    bool safe(U64 s,int e)const{
        for(int j=0;j<cnt[e];j++)if(pop(s&bm[adj[e][j]])==2)return false;
        return gain(s,e)==0;
    }
    // Barker/Korf的吃子归约：半开链只在末2格、双端开链只在末4格需要考虑让格。
    // 返回可安全先吃的一条边；其余形态保留所有走法，不做猜测性剪枝。
    int forced_capture(U64 s)const{
        int deg[25];for(int i=0;i<B;i++)deg[i]=pop(bm[i]&~s);
        for(int root=0;root<B;root++)if(deg[root]==1){
            int b=root,prev=-1,len=0;bool closed=false;int start=first(bm[root]&~s);
            for(int it=0;it<=B;it++){
                len++;U64 f=bm[b]&~s;if(prev>=0)f&=~(1ULL<<prev);
                if(!f){closed=true;break;}
                int e=first(f);if(cnt[e]==1)break;
                int v=adj[e][0]^adj[e][1]^b;
                if(deg[v]>2)break;
                prev=e;b=v;
            }
            if((!closed&&len!=2)||(closed&&len!=4))return start;
        }return -1;
    }
    U64 transform(U64 s,int t)const{
        U64 z=0;for(int b=0;b<8;b++){z|=lookup[t][b][s&255];s>>=8;}return z;
    }
    U64 canonical(U64 s)const{U64 z=s;for(int t=1;t<8;t++)z=std::min(z,transform(s,t));return z;}
#if FUSE_TWIN_ORBITS
    struct TwinOrbitInfo{unsigned char cls[26]{};bool any=false;};
    void twin_orbits(U64 s,TwinOrbitInfo& o)const{
        U64 nb[25]{};unsigned char ground[25]{},active[25]{};
        for(int b=0;b<B;b++){
            for(int j=0;j<4;j++){
                int e=bedge[b][j];if((s>>e)&1)continue;active[b]=1;
                if(cnt[e]==1)ground[b]++;
                else{int v=adj[e][0]^adj[e][1]^b;nb[b]|=1ULL<<v;}
            }
        }
        for(int i=0;i<26;i++)o.cls[i]=i;
        auto twin=[&](int u,int v)->bool{
            if(!active[u]||!active[v]||ground[u]!=ground[v])return false;
            U64 mu=nb[u]&~(1ULL<<v),mv=nb[v]&~(1ULL<<u);return mu==mv;
        };
        bool used[25]{};unsigned char next=0;
        for(int u=0;u<B;u++)if(active[u]&&!used[u]){
            int members[25],m=0;members[m++]=u;used[u]=true;
            for(int v=u+1;v<B;v++)if(active[v]&&!used[v]){
                bool ok=true;for(int i=0;i<m;i++)if(!twin(v,members[i])){ok=false;break;}
                if(ok){members[m++]=v;used[v]=true;}
            }
            for(int i=0;i<m;i++)o.cls[members[i]]=next;
            if(m>1){
                o.any=true;
            }
            ++next;
        }
        // completed coins are irrelevant to future play; give each a private class.
        for(int u=0;u<B;u++)if(!active[u])o.cls[u]=next++;
        o.cls[25]=next; // distinguished ground is never permuted with a coin.
    }
    unsigned short twin_move_key(const TwinOrbitInfo&o,int e)const{
        int u=adj[e][0],v=(cnt[e]==1?25:adj[e][1]);int a=o.cls[u],d=o.cls[v];if(d<a)std::swap(a,d);
        return (unsigned short)((a<<8)|d);
    }
#endif
#if FUSE_TWIN_ORBITS
    // Reversible incremental residual graph.  twin(u,v) depends only on the
    // incidence of u and v (ignoring their mutual edge). Drawing one edge
    // changes no incidences except for its at most two endpoints; all pair
    // relations between the other coins therefore remain unchanged.
    struct IncrementalTwin {
        const Board &board;
        U64 neighbor[25]{};
        unsigned char ground[25]{},degree[25]{};
        TwinOrbitInfo levels[64]{};
        bool valid[64]{};
        int last_edge[64]{};
        int depth=0;
        unsigned long long checked=0;
        explicit IncrementalTwin(const Board&bb):board(bb){}
        bool pair(int u,int v) const {
            if(degree[u]==0||degree[v]==0||ground[u]!=ground[v])return false;
#if TYPEB_REP_CLASSIFY
            // Twin relation is transitive. False twins have identical open
            // neighborhoods; true twins have identical closed neighborhoods.
            const U64 delta=neighbor[u]^neighbor[v];
            return delta==0 || delta==((1ULL<<u)|(1ULL<<v));
#else
            return (neighbor[u]&~(1ULL<<v))==(neighbor[v]&~(1ULL<<u));
#endif
        }
        void init(U64 s) {
            depth=0;
            memset(neighbor,0,sizeof(neighbor));memset(ground,0,sizeof(ground));memset(degree,0,sizeof(degree));
            for(int u=0;u<board.B;u++){
                U64 f=board.bm[u]&~s;degree[u]=(unsigned char)pop(f);
                while(f){int e=first(f);f&=f-1;
                    if(board.cnt[e]==1)++ground[u];
                    else neighbor[u]|=1ULL<<(board.adj[e][0]^board.adj[e][1]^u);
                }
            }
            board.twin_orbits(s,levels[0]);
            valid[0]=true;
        }
        void modify(int e,bool draw) {
            int u=board.adj[e][0];
            if(board.cnt[e]==1){
                if(draw){--degree[u];--ground[u];}
                else {++degree[u];++ground[u];}
            }else{
                int v=board.adj[e][1];
                if(draw){--degree[u];--degree[v];neighbor[u]&=~(1ULL<<v);neighbor[v]&=~(1ULL<<u);}
                else {++degree[u];++degree[v];neighbor[u]|=1ULL<<v;neighbor[v]|=1ULL<<u;}
            }
        }
        void reclassify(int e) {
            const int a=board.adj[e][0],b=board.cnt[e]==1?-1:board.adj[e][1];
            const TwinOrbitInfo &old=levels[depth-1];
            TwinOrbitInfo next{};
            unsigned char remap[26];for(int i=0;i<26;i++)remap[i]=255;
            int representatives[26],size[26]{};unsigned char total=0;
            // All unaffected classes retain pairwise equivalence exactly.
            for(int u=0;u<board.B;u++)if(u!=a&&u!=b&&degree[u]){
                int k=old.cls[u];
                if(remap[k]==255){remap[k]=total;representatives[total]=u;size[total]=0;total++;}
                int id=remap[k];next.cls[u]=id;size[id]++;
            }
            // Only the endpoints may detach from a class or join another.
            // Matching each class representative is enough by transitivity of
            // the undirected-graph twin relation.
            int affected[2]={a,b};
            for(int j=0;j<2;j++){
                int u=affected[j];if(u<0||!degree[u])continue;
                int id=-1;
                for(int k=0;k<total;k++)if(pair(u,representatives[k])){id=k;break;}
                if(id<0){id=total++;representatives[id]=u;size[id]=0;}
                next.cls[u]=(unsigned char)id;size[id]++;
            }
            for(int u=0;u<board.B;u++)if(!degree[u])next.cls[u]=total++;
            next.cls[25]=total;
            for(int i=0;i<26;i++)if(size[i]>1)next.any=true;
            levels[depth]=next;
            valid[depth]=true;
        }
        void full_classify(){
            TwinOrbitInfo next{};
            bool used[25]{};unsigned char id=0;
            for(int u=0;u<board.B;u++)if(degree[u]&&!used[u]){
                used[u]=true;next.cls[u]=id;int count=1;
                for(int v=u+1;v<board.B;v++)if(degree[v]&&!used[v]){
#if TYPEB_REP_CLASSIFY
                    // The equality of open neighborhoods (nonadjacent twins)
                    // or of closed neighborhoods (adjacent twins) is an
                    // equivalence relation: one class representative suffices.
                    const bool same=pair(u,v);
#else
                    bool same=true;
                    for(int k=u;k<v;k++)if(used[k]&&degree[k]&&next.cls[k]==id&&!pair(v,k)){same=false;break;}
#endif
                    if(same){used[v]=true;next.cls[v]=id;count++;}
                }
                if(count>1)next.any=true;
                id++;
            }
            for(int u=0;u<board.B;u++)if(!degree[u])next.cls[u]=id++;
            next.cls[25]=id;levels[depth]=next;valid[depth]=true;
        }
        void push(int e){
            modify(e,true);
            ++depth;
            last_edge[depth]=e;
#if TYPEB_TWIN_LAZY
            valid[depth]=false;
#else
            reclassify(e);
#endif
        }
        void pop_edge(int e) {modify(e,false);--depth;}
        const TwinOrbitInfo& info(){
            if(!valid[depth]){
                if(depth&&valid[depth-1])reclassify(last_edge[depth]);
                else full_classify();
            }
            return levels[depth];
        }
    };
#endif
    // 只识别每个未完成格恰有两条空边的未打开链/环，不把混合结构套入定理。
    bool components(U64 s,std::vector<Component>&out)const{
        bool vis[25]{};out.clear();
        for(int b=0;b<B;b++){int d=pop(bm[b]&~s);if(d!=0&&d!=2)return false;}
        for(int root=0;root<B;root++)if(!vis[root]&&(bm[root]&~s)){
            Component c;std::vector<int> q{root};vis[root]=true;U64 es=0;int boundary=0;
            for(size_t i=0;i<q.size();i++){
                int b=q[i];c.boxes.push_back(b);c.size++;
                U64 f=bm[b]&~s;es|=f;
                while(f){int e=first(f);f&=f-1;if(cnt[e]==1){boundary++;continue;}
                    int v=adj[e][0]^adj[e][1]^b;
                    if(!vis[v]){vis[v]=true;q.push_back(v);}
                }
            }
            if(boundary!=0&&boundary!=2)return false;
            c.loop=boundary==0;
            while(es){int e=first(es);es&=es-1;c.edges.push_back(e);}
            out.push_back(c);
        }return true;
    }
    // 棋盘通道使用 11x11；小棋盘仅用于验证和教师数据。
    static constexpr int CHANNELS=10;
    std::vector<float> features(U64 s,int diff)const{
        std::vector<float> a(CHANNELS*121,0);int deg[25];
        for(int b=0;b<B;b++)deg[b]=pop(bm[b]&~s);
        for(int yy=0;yy<S;yy++)for(int xx=0;xx<S;xx++){
            int p=yy*11+xx;a[8*121+p]=float(diff)/B;a[9*121+p]=1;
        }
        for(int e=0;e<E;e++){
            int p=y[e]*11+x[e];a[p]=(s>>e)&1;a[121+p]=!((s>>e)&1);
            if(!((s>>e)&1)){a[2*121+p]=gain(s,e)/2.f;a[3*121+p]=safe(s,e);}
        }
        // 对所有局面提取由度数为2的格形成的局部链段；不声称它们已是定理残局。
        bool vis[25]{};
        for(int root=0;root<B;root++)if(deg[root]==2&&!vis[root]){
            std::vector<int> q{root};vis[root]=true;int ends=0;
            for(size_t i=0;i<q.size();i++){
                int b=q[i];U64 f=bm[b]&~s;
                while(f){int e=first(f);f&=f-1;
                    if(cnt[e]==1){ends++;continue;}int v=adj[e][0]^adj[e][1]^b;
                    if(deg[v]!=2){ends++;continue;}
                    if(!vis[v]){vis[v]=true;q.push_back(v);}
                }
            }
            for(int b:q){int p=(2*(b/n)+1)*11+2*(b%n)+1;a[6*121+p]=q.size()/25.f;a[7*121+p]=ends==0;}
        }
        for(int b=0;b<B;b++){int p=(2*(b/n)+1)*11+2*(b%n)+1;a[4*121+p]=deg[b]/4.f;a[5*121+p]=deg[b]==1;}
        return a;
    }
};
struct Endgame {
    // V = 当前开局方今后得到的净格数。对方在全吃和留2/4格保控制中择优。
    std::unordered_map<std::string,int> memo;
    int rec(std::vector<int> a){
        if(a.empty())return 0;
        std::sort(a.begin(),a.end());std::string key;for(int z:a)key.push_back(char(z));
        auto it=memo.find(key);if(it!=memo.end())return it->second;
        int best=-100;
        for(size_t i=0;i<a.size();i++){
            if(i&&a[i]==a[i-1])continue;
            int z=a[i],len=z&31,k=(z&32)?4:2;
            auto rem=a;rem.erase(rem.begin()+i);int v=rec(rem);
            int take=-len-v,keep=2*k-len+v;
            best=std::max(best,std::min(take,keep));
        }
        memo[key]=best;return best;
    }
    bool eval(const Board&b,U64 s,int&v,int*move=nullptr){
        std::vector<Component> cs;if(!b.components(s,cs))return false;
        std::vector<int>a;
        for(auto&c:cs){if((!c.loop&&c.size<3)||(c.loop&&c.size<4))return false;a.push_back(c.size+(c.loop?32:0));}
        v=rec(a);
        if(move){*move=-1;for(size_t i=0;i<a.size();i++){
            auto rem=a;rem.erase(rem.begin()+i);int z=rec(rem),len=a[i]&31,k=(a[i]&32)?4:2;
            if(std::min(-len-z,2*k-len+z)==v){*move=cs[i].edges[0];break;}
        }}return true;
    }
};
}

// Proof-repair experiments: allow reproducible ablation via compile flags.
#ifndef PROOF_REPAIR_REFINE_WIN
#define PROOF_REPAIR_REFINE_WIN 1
#endif
#ifndef PROOF_REPAIR_REUSE_ROOT
#define PROOF_REPAIR_REUSE_ROOT 1
#endif
#ifndef PROOF_REPAIR_STATIC_WIN_ACTION
#define PROOF_REPAIR_STATIC_WIN_ACTION 1
#endif
#ifndef PROOF_CERT_LEDGER
#define PROOF_CERT_LEDGER 1
#endif
#ifndef PROOF_CERT_INVARIANTS
#define PROOF_CERT_INVARIANTS 1
#endif
// ===== OracleBox exact.hpp =====
// H: Fast Unified Exact
// 单一主精确搜索核心：PVS + D4 canonical bound TT + TT best move；
// LateExact 仅作为严格 chain/loop/opened-chain 理论 Oracle，经廉价必要条件 gate 后调用。
namespace ob {
struct Timeout{};
struct Entry {
    U64 key=~0ULL;
    int8_t lo=-100,hi=100,best=-1;
    uint16_t age=0;
};
struct ExactResult {
    bool winning=false;          // complete=true && winning=true: a winning witness is proven
    bool complete=false;         // a legal move with sufficient proof (win witness or exact value) exists
    bool outcome_proven=false;   // win/loss outcome proven even if exact margin/move is unfinished
    bool margin_exact=false;     // separate: full optimal margin was proved even if it equals win threshold
    bool exact_move_proven=false; // action verified for exact_value, not only a win threshold
    int exact_value=0;            // root optimal increment, valid iff margin_exact
    int outcome=0;               // +1 win, -1 loss from player-to-move perspective
    int value=0,move=-1;
    int root_lo=-100,root_hi=100;
    U64 nodes=0,hits=0;
    double elapsed=0;
};
// Strict isomorphism of residual coins (ground distinguished, ground-edge multiplicity kept).
// Ground is a single fixed vertex. Coin node ids may be permuted; no heuristic equivalence.
#ifndef TYPEB_RESIDUAL_ISO_HPP
#define TYPEB_RESIDUAL_ISO_HPP
struct ResidualIso {
    struct Graph {
        unsigned int nb[25]{};
        unsigned char ground[25]{},active[25]{};
        int count=0,edges=0;
    };
    static Graph make(const Board &b,U64 mask) {
        Graph g;U64 f=b.full^mask;
        while(f){int e=first(f);f&=f-1;int a=b.adj[e][0];
            g.active[a]=1;
            if(b.cnt[e]==1)g.ground[a]++;
            else{int c=b.adj[e][1];g.active[c]=1;
                g.nb[a]|=1u<<c;g.nb[c]|=1u<<a;}
            g.edges++;
        }
        for(int i=0;i<b.B;i++)g.count+=g.active[i];
        return g;
    }
    // Exact graph isomorphism (only matching color class candidates; every edge checked).
    // Budget exhaustion is false-negative only: never merges unverified actions.
    static bool equivalent(const Graph&A,const Graph&B,int budget=2000){
        if(A.count!=B.count || A.edges!=B.edges)return false;
        int a[25],b[25],n=0;
        for(int i=0;i<25;i++)if(A.active[i])a[n++]=i;
        int nb=0;for(int i=0;i<25;i++)if(B.active[i])b[nb++]=i;
        int ca[25]{},cb[25]{};
        auto initial=[](const Graph &g,int v){return 16*int(g.ground[v])+pop(g.nb[v]);};
        std::vector<int> vals;vals.reserve(50);
        for(int i=0;i<n;i++){vals.push_back(initial(A,a[i]));vals.push_back(initial(B,b[i]));}
        std::sort(vals.begin(),vals.end());vals.erase(std::unique(vals.begin(),vals.end()),vals.end());
        for(int i=0;i<n;i++){
            ca[a[i]]=int(std::lower_bound(vals.begin(),vals.end(),initial(A,a[i]))-vals.begin());
            cb[b[i]]=int(std::lower_bound(vals.begin(),vals.end(),initial(B,b[i]))-vals.begin());
        }
        // Joint 1-WL colors, avoiding independent-color relabelling mistakes.
        for(int it=0;it<=n;it++){
            std::vector<std::vector<int>> sig(2*n);
            for(int i=0;i<n;i++){
                auto build=[&](const Graph&g,const int*c,int v){
                    std::vector<int> z{c[v]};unsigned int nn=g.nb[v];
                    while(nn){int w=__builtin_ctz(nn);nn&=nn-1;z.push_back(c[w]);}
                    std::sort(z.begin()+1,z.end());return z;};
                sig[i]=build(A,ca,a[i]);sig[n+i]=build(B,cb,b[i]);
            }
            auto uniq=sig;std::sort(uniq.begin(),uniq.end());
            uniq.erase(std::unique(uniq.begin(),uniq.end()),uniq.end());
            int na[25]{},nc[25]{};
            for(int i=0;i<n;i++){
                na[a[i]]=int(std::lower_bound(uniq.begin(),uniq.end(),sig[i])-uniq.begin());
                nc[b[i]]=int(std::lower_bound(uniq.begin(),uniq.end(),sig[n+i])-uniq.begin());
            }
            std::vector<int> va,vb;
            for(int i=0;i<n;i++){va.push_back(na[a[i]]);vb.push_back(nc[b[i]]);}
            std::sort(va.begin(),va.end());std::sort(vb.begin(),vb.end());
            if(va!=vb)return false;
            bool same=true;
            for(int i=0;i<n;i++)if(na[a[i]]!=ca[a[i]] || nc[b[i]]!=cb[b[i]])same=false;
            for(int i=0;i<n;i++){ca[a[i]]=na[a[i]];cb[b[i]]=nc[b[i]];}
            if(same)break;
        }
        int mapping[25];bool taken[25]{};std::fill(mapping,mapping+25,-1);
        auto rec=[&](auto&&self,int depth)->bool {
            if(--budget<0)return false;
            if(depth==n)return true;
            int u=-1,bcount=100;
            for(int i=0;i<n;i++)if(mapping[a[i]]<0){
                int cnt=0;
                for(int j=0;j<n;j++)if(!taken[b[j]]&&ca[a[i]]==cb[b[j]]){
                    bool good=true;
                    for(int t=0;t<n;t++)if(mapping[a[t]]>=0 && bool(A.nb[a[i]]&(1u<<a[t]))!=bool(B.nb[b[j]]&(1u<<mapping[a[t]]))){good=false;break;}
                    if(good)cnt++;
                }
                if(cnt<bcount){u=a[i];bcount=cnt;}
            }
            if(!bcount)return false;
            for(int j=0;j<n;j++){
                int v=b[j];if(taken[v]||ca[u]!=cb[v])continue;
                bool good=true;
                for(int t=0;t<n;t++)if(mapping[a[t]]>=0 && bool(A.nb[u]&(1u<<a[t]))!=bool(B.nb[v]&(1u<<mapping[a[t]]))){good=false;break;}
                if(!good)continue;
                mapping[u]=v;taken[v]=true;
                if(self(self,depth+1))return true;
                taken[v]=false;mapping[u]=-1;
            }
            return false;
        };
        return rec(rec,0);
    }
    // Return retained representative moves, preserving prior ordering.
    static int filter(const Board&board,U64 s,std::array<std::pair<int,int>,60>&moves,int k,
                      unsigned long long*tested=nullptr,unsigned long long*cut=nullptr){
        Graph reps[60];int gains[60]{},nr=0;
        for(int i=0;i<k;i++){
            int e=moves[i].second,g=board.gain(s,e);
            Graph next=make(board,s|(1ULL<<e));bool duplicate=false;
            for(int j=0;j<nr;j++)if(g==gains[j]){
                if(tested)++*tested;
                if(equivalent(next,reps[j])){duplicate=true;break;}
            }
            if(duplicate){if(cut)++*cut;continue;}
            reps[nr]=next;gains[nr]=g;moves[nr++]=moves[i];
        }
        return nr;
    }
};
#endif

struct Exact {
    struct CanonInfo{U64 key;int sym;};

    const Board&b;
    // Search::rollout/expand/choose 的旧快路径仍直接访问 exact.end；
    // H 的 DFS 本身不再依赖这个较弱 Oracle，而使用 LateExact 严格理论。
    Endgame end;
#if TYPEB_TWIN_INCREMENTAL && FUSE_TWIN_ORBITS
    Board::IncrementalTwin twin_incremental;
    unsigned long long twin_incremental_push=0,twin_incremental_saves=0;
    struct TwinGuard {
        Board::IncrementalTwin &state; int edge;
        TwinGuard(Board::IncrementalTwin &s,int e):state(s),edge(e){state.push(edge);}
        ~TwinGuard(){state.pop_edge(edge);}
    };
#endif
#if TYPEB_TT_CHILD_CERT
    unsigned long long child_cert_hits=0,child_cert_checks=0;
#endif
    std::vector<Entry>tt;
    size_t mask;
    bool pvs=true,symmetry=true,oracle=true,chains=true;
    U64 nodes=0,hits=0,oracle_hits=0,node_limit=0,tt_move_order=0;
    U64 root_search_state=0;
#if TYPEB_SMALL_COMPONENT_ORBITS
    unsigned long long component_orbit_cuts=0;
#endif
    unsigned long long iso_tested=0,iso_cut=0;
#if TYPEB_TWIN_CACHE && FUSE_TWIN_ORBITS
    struct TwinCacheEntry {U64 mask=~0ULL;Board::TwinOrbitInfo info;};
    std::vector<TwinCacheEntry> twin_cache;
    unsigned long long twin_cache_hits=0,twin_cache_misses=0,twin_cut=0;
#endif
#if PROOF_CERT_LEDGER
    // Stores only independently completed proof certificates, never approximations.
    // Does not change the minimax DFS, PVS window, move ordering, or search budget.
    bool cert_valid=false;
    U64 cert_state=0;
    int cert_threshold=0;
    ExactResult cert_result{};
#endif
    double deadline=0;
    uint16_t age=0;
    int inv_sym[8][60]{};
    int late_edge[60]{};

    explicit Exact(const Board&board,int mb=64):b(board)
#if TYPEB_TWIN_INCREMENTAL && FUSE_TWIN_ORBITS
        ,twin_incremental(board)
#endif
        {
#if TYPEB_TWIN_CACHE && FUSE_TWIN_ORBITS
        twin_cache.resize(1u<<15);
#endif
        size_t n=1;
        while(n*2*sizeof(Entry)<=size_t(mb)*1024*1024)n*=2;
        tt.resize(n);mask=n-1;
        for(int t=0;t<8;t++)for(int e=0;e<b.E;e++)inv_sym[t][b.sym[t][e]]=e;
        for(int e=0;e<b.E;e++){
            int x=b.x[e],y=b.y[e];
            if((y&1)==0) late_edge[e]=LateExact::hid(y/2,(x-1)/2);
            else late_edge[e]=LateExact::vid(x/2,(y-1)/2);
        }
    }
    // Same total table capacity (64 MiB). Two adjacent slots form one set.
    Entry &slot_for(U64 key){
        size_t i=hash(key)&mask;
        if(ob_combo_variant!=2&&ob_combo_variant!=4&&ob_combo_variant!=5)return tt[i];
        i&=~size_t(1);
        Entry &a=tt[i],&c=tt[i+1];
        if(a.key==key)return a;
        if(c.key==key)return c;
        if(a.key==~0ULL)return a;
        if(c.key==~0ULL)return c;
        if(a.age!=age&&c.age==age)return a;
        if(c.age!=age&&a.age==age)return c;
        // Keep entries closer to the root; exact bounds break depth ties.
        int qa=pop(a.key)*2+(a.lo==a.hi?0:1);
        int qc=pop(c.key)*2+(c.lo==c.hi?0:1);
        return qa>=qc?a:c;
    }
    static U64 hash(U64 z){z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
    bool peek_bounds(U64 s,int &lo,int &hi)const{
        CanonInfo ci=canonical_info(s);U64 key=ci.key;size_t i=hash(key)&mask;
        if(ob_combo_variant!=2&&ob_combo_variant!=4&&ob_combo_variant!=5){
            const Entry &e=tt[i];if(e.key!=key)return false;lo=e.lo;hi=e.hi;return true;
        }
        i&=~size_t(1);const Entry &a=tt[i],&c=tt[i+1];
        if(a.key==key){lo=a.lo;hi=a.hi;return true;}
        if(c.key==key){lo=c.lo;hi=c.hi;return true;}
        return false;
    }

    CanonInfo canonical_info(U64 s)const{
        if(!symmetry)return {s,0};
        U64 best=s;int best_sym=0;
        for(int t=1;t<8;t++){
            U64 z=b.transform(s,t);
            if(z<best){best=z;best_sym=t;}
        }
        return {best,best_sym};
    }
    U64 to_late_mask(U64 s)const{
        U64 z=0;
        while(s){int e=first(s);s&=s-1;z|=1ULL<<late_edge[e];}
        return z;
    }
    inline U64 add_late(U64 lm,int e)const{return lm|(1ULL<<late_edge[e]);}

    // Audited TheoryLeaf eligibility: pure chain/loop theory requires no unfinished
    // boxes of residual degree >2, and no quiet-safe action. Only a strict
    // prefilter: it cannot declare a result exact, and the old oracle still proves it.
    bool theory_prefilter(U64 s)const{
#if FUSE_FAST_SAFE_GATE
        U64 degree_two_incident=0;
        for(int box=0;box<b.B;box++){
            const int degree=pop((~s)&b.bm[box]);
            if(degree>2)return false;
            if(degree==2)degree_two_incident|=b.bm[box];
        }
        // An undrawn edge touching no degree-2 box is quiet-safe. In opened
        // shapes degree-1 boxes are allowed and the oracle remains authoritative;
        // do not reject these when the oracle can handle an opened shape.
        (void)degree_two_incident;
        return true;
#else
        for(int box=0;box<b.B;box++){
            int drawn=pop(s&b.bm[box]);
            if(drawn<4&&drawn<2)return false;
        }
        return true;
#endif
    }
    bool strong_theory(U64 s,U64 lm,int &v){
        if(!oracle||!theory_prefilter(s))return false;
        if((national_cancelled()||seconds()>=deadline))throw Timeout{};
        bool ok=LateExact::theory_value_mask(lm,v,nullptr);
        if((national_cancelled()||seconds()>=deadline))throw Timeout{};
        if(ok)oracle_hits++;
        return ok;
    }

#if TYPEB_SMALL_COMPONENT_ORBITS
    // Strict action orbits between repeated, disconnected residual components.
    // Vertices = uncompleted coins; edges = undrawn shared sides; ground degree
    // counts undrawn outer-board sides. For a small component of n<=4, an action
    // has an exact canonical "marked edge" under every permutation of its coins.
    // Two identical marked signatures are related by a residual graph
    // automorphism; equal resulting minimax values permit pruning one move.
    // Avoid factorial work unless >=2 components pass an inexpensive invariant.
    uint64_t small_component_signature(const int* verts,int n,int marked,U64 s)const {
        int gd[4]{},index[25];std::fill(index,index+25,-1);
        bool link[4][4]{};
        for(int i=0;i<n;i++)index[verts[i]]=i;
        for(int i=0;i<n;i++){
            U64 f=b.bm[verts[i]]&~s;
            while(f){int e=first(f);f&=f-1;
                if(b.cnt[e]==1)gd[i]++;
                else{int v=b.adj[e][0]^b.adj[e][1]^verts[i];
                    if(index[v]>=0)link[i][index[v]]=true;
                }
            }
        }
        int x=index[b.adj[marked][0]];
        int y=b.cnt[marked]==1?-1:index[b.adj[marked][1]];
        if(x<0||(y<0&&b.cnt[marked]!=1))return ~0ULL;
        int perm[4]={0,1,2,3};uint64_t best=~0ULL;
        do{
            int inverse[4];for(int i=0;i<n;i++)inverse[perm[i]]=i;
            unsigned ground_code=0,edges_code=0;
            for(int i=0;i<n;i++)ground_code=(ground_code<<3)|unsigned(gd[perm[i]]);
            for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)
                edges_code=(edges_code<<1)|unsigned(link[perm[i]][perm[j]]);
            int a=inverse[x],d=(y<0?-1:inverse[y]);
            unsigned mark=d<0?(20+unsigned(a)):(5*unsigned(std::min(a,d))+unsigned(std::max(a,d)));
            uint64_t code=(uint64_t(n)<<23)|(uint64_t(ground_code)<<11)|(uint64_t(edges_code)<<5)|mark;
            best=std::min(best,code);
        }while(std::next_permutation(perm,perm+n));
        return best;
    }
    int prune_small_components(U64 s,std::array<std::pair<int,int>,60>& moves,int k){
        if(k<2||pop(b.full^s)>TYPEB_COMPONENT_MAX_FREE)return k;
        struct Comp{int coins[4]{},count=0,edges=0;unsigned long long invariant=0;bool candidate=false;};
        Comp comps[25]{};int cc=0,belong[25];std::fill(belong,belong+25,-1);
        int ground_degree[25]{};int active_degree[25]{};
        for(int u=0;u<b.B;u++){
            U64 f=b.bm[u]&~s;
            while(f){int e=first(f);f&=f-1;
                ++active_degree[u];if(b.cnt[e]==1)++ground_degree[u];
            }
        }
        for(int u=0;u<b.B;u++)if(active_degree[u]&&belong[u]<0){
            int queue[25],qn=0;queue[qn++]=u;belong[u]=cc;
            for(int i=0;i<qn;i++){
                int v=queue[i];U64 f=b.bm[v]&~s;
                while(f){int e=first(f);f&=f-1;
                    if(b.cnt[e]==1)continue;
                    int w=b.adj[e][0]^b.adj[e][1]^v;
                    if(belong[w]<0){belong[w]=cc;queue[qn++]=w;}
                }
            }
            if(qn>=2&&qn<=4){
                auto& c=comps[cc];c.count=qn;
                unsigned int packed=0;int g[4]{};
                for(int i=0;i<qn;i++){
                    c.coins[i]=queue[i];g[i]=ground_degree[queue[i]];
                    c.edges+=active_degree[queue[i]]-ground_degree[queue[i]];
                }
                c.edges/=2;std::sort(g,g+qn);
                for(int i=0;i<qn;i++)packed=(packed<<3)|g[i];
                c.invariant=(uint64_t(qn)<<16)|(uint64_t(c.edges)<<12)|packed;
            }
            ++cc;
        }
        bool useful=false;
        for(int i=0;i<cc;i++)if(comps[i].count){
            for(int j=0;j<i;j++)if(comps[i].invariant==comps[j].invariant&&comps[j].count){
                comps[i].candidate=comps[j].candidate=true;useful=true;
            }
        }
        if(!useful)return k;
        uint64_t seen[60];int nseen=0,nk=0;
        for(int i=0;i<k;i++){
            int e=moves[i].second;
            int c=belong[b.adj[e][0]];
            if(c<0||!comps[c].candidate){moves[nk++]=moves[i];continue;}
            uint64_t sig=small_component_signature(comps[c].coins,comps[c].count,e,s);
            bool repeated=false;
            for(int j=0;j<nseen;j++)if(seen[j]==sig){repeated=true;break;}
            if(repeated){++component_orbit_cuts;continue;}
            seen[nseen++]=sig;moves[nk++]=moves[i];
        }
        return nk;
    }
#endif
    int order(U64 s,int e)const{
        int g=b.gain(s,e),v=g*1000;
        if(!g){
            if(b.safe(s,e))v+=100;
            for(int j=0;j<b.cnt[e];j++)v-=pop(s&b.bm[b.adj[e][j]])*3;
        }
        return v;
    }
    int child(U64 s,U64 lm,int e,int a,int z){
        int g=b.gain(s,e);U64 t=s|(1ULL<<e),tl=add_late(lm,e);
#if TYPEB_TWIN_INCREMENTAL && FUSE_TWIN_ORBITS
        TwinGuard guard(twin_incremental,e);
        ++twin_incremental_push;
#endif
        return g?g+dfs(t,tl,a-g,z-g):-dfs(t,tl,-z,-a);
    }
    int dfs(U64 s,U64 lm,int alpha,int beta,int *root_witness=nullptr){
        ++nodes;
        if((nodes&255)==0&&((node_limit&&nodes>=node_limit)||(national_cancelled()||seconds()>=deadline)))throw Timeout{};
        if(s==b.full)return 0;

        if(chains){
            int e=b.forced_capture(s);
            if(e>=0){
                int g=b.gain(s,e);
#if TYPEB_TWIN_INCREMENTAL && FUSE_TWIN_ORBITS
                TwinGuard guard(twin_incremental,e);
                ++twin_incremental_push;
#endif
                return g+dfs(s|(1ULL<<e),add_late(lm,e),alpha-g,beta-g);
            }
        }

        int theory_value=0;
        if(strong_theory(s,lm,theory_value))return theory_value;

        CanonInfo ci=canonical_info(s);
        U64 key=ci.key;
        Entry &slot=slot_for(key);
        int rem=b.remaining(s);
        alpha=std::max(alpha,-rem);beta=std::min(beta,rem+1);
        if(alpha>=beta)return alpha;

        int preferred=-1;
        if(slot.key==key){
            hits++;
            if(slot.best>=0){
                int e=inv_sym[ci.sym][(unsigned char)slot.best];
                if(e>=0&&e<b.E&&!((s>>e)&1ULL)){preferred=e;tt_move_order++;}
            }
            if(slot.lo==slot.hi)return slot.lo;
            if(slot.lo>=beta)return slot.lo;
            if(slot.hi<=alpha)return slot.hi;
            alpha=std::max(alpha,int(slot.lo));beta=std::min(beta,int(slot.hi));
            if(alpha>=beta)return alpha;
        }

        int alpha0=alpha,beta0=beta,best=-100,best_edge=-1;
        std::array<std::pair<int,int>,60>moves;int k=0;U64 f=b.full^s;
#if FUSE_DEGREE_ORDER
        // Baseline RootExact degree-driven ordering: capture first, avoid
        // creating 3-sided boxes, break ties on local residual degree.
        int degree[25];for(int j=0;j<b.B;j++)degree[j]=pop(b.bm[j]&~s);
        while(f){int e=first(f);f&=f-1;
            int gain=0,danger=0,degree_sum=0;
            for(int j=0;j<b.cnt[e];j++){
                const int d=degree[b.adj[e][j]];
                gain+=(d==1);danger+=(d==2);degree_sum+=d;
            }
            moves[k++]={1000*gain-100*danger+degree_sum,e};
        }
#else
        while(f){int e=first(f);f&=f-1;moves[k++]={order(s,e),e};}
#endif
        std::sort(moves.begin(),moves.begin()+k,std::greater<std::pair<int,int>>());
#if FUSE_TWIN_ORBITS
        if(pop(b.full^s)<=FUSE_TWIN_MAX_FREE&&k>1){
            Board::TwinOrbitInfo ti;
#if TYPEB_TWIN_INCREMENTAL
            ti=twin_incremental.info();
            ++twin_incremental_saves;
#elif TYPEB_TWIN_CACHE
            unsigned cpos=(unsigned)(Exact::hash(s))&((1u<<15)-1);
            auto &hit=twin_cache[cpos];
            if(hit.mask==s){ti=hit.info;twin_cache_hits++;}
            else{b.twin_orbits(s,ti);hit.mask=s;hit.info=ti;twin_cache_misses++;}
#else
            b.twin_orbits(s,ti);
#endif
            if(ti.any){
                int nk=0;
#if TYPEB_FAST_CLASS_KEYS
                // At most 26 distinct coin classes + ground. A fixed 729-bit
                // table replaces a quadratic scan over prior action classes.
                uint64_t orbit_seen[12]{};
#else
                unsigned short seen[60];int sn=0;
#endif
                for(int i=0;i<k;i++){
                    const unsigned short cls=b.twin_move_key(ti,moves[i].second);
                    bool duplicate=false;
#if TYPEB_FAST_CLASS_KEYS
                    const unsigned int a=cls>>8,d=cls&255;
                    const unsigned int pos=a*27+d;
                    const uint64_t mask=1ULL<<(pos&63);
                    duplicate=(orbit_seen[pos>>6]&mask)!=0;
                    orbit_seen[pos>>6]|=mask;
#else
                    for(int j=0;j<sn;j++)if(seen[j]==cls){duplicate=true;break;}
#endif
                    if(duplicate){
#if TYPEB_TWIN_CACHE
                        twin_cut++;
#endif
                        continue;
                    }
#if !TYPEB_FAST_CLASS_KEYS
                    seen[sn++]=cls;
#endif
                    moves[nk++]=moves[i];
                }
                k=nk;
            }
        }
#endif
#if TYPEB_SMALL_COMPONENT_ORBITS
        k=prune_small_components(s,moves,k);
#endif
#if TYPEB_CHILD_D4
        // Exact child-state equivalence under D4: including capture amount.
        // Works regardless of symmetry of the parent, since continuation values
        // depend only on the canonical undrawn-edge topology and captured gain.
        if(k>1){
            U64 childkeys[60];int childgain[60],nk=0;
            for(int i=0;i<k;i++){
                int e=moves[i].second;int g=b.gain(s,e);
                U64 key=b.canonical(s|(1ULL<<e));
                bool dup=false;
                for(int j=0;j<nk;j++)if(childkeys[j]==key&&childgain[j]==g){dup=true;break;}
                if(!dup){childkeys[nk]=key;childgain[nk]=g;moves[nk++]=moves[i];}
            }
            k=nk;
        }
#endif
#if TYPEB_GENERAL_ISO
        if(k>1 && pop(b.full^s)>=TYPEB_ISO_MIN_FREE && pop(b.full^s)<=TYPEB_ISO_MAX_FREE &&
           (!TYPEB_ISO_ROOT_ONLY || s==root_search_state) && seconds()<deadline)
            k=ResidualIso::filter(b,s,moves,k,&iso_tested,&iso_cut);
#endif
        if(preferred>=0){
            int pos=-1;
            for(int i=0;i<k;i++)if(moves[i].second==preferred){pos=i;break;}
            if(pos>0){auto q=moves[pos];for(int i=pos;i>0;i--)moves[i]=moves[i-1];moves[0]=q;}
        }

        for(int i=0;i<k;i++){
            int e=moves[i].second,v;
            if(pvs&&i){
                v=child(s,lm,e,alpha,alpha+1);
                if(v>alpha&&v<beta)v=child(s,lm,e,alpha,beta);
            }else v=child(s,lm,e,alpha,beta);
            if(v>best){best=v;best_edge=e;}
            alpha=std::max(alpha,best);
            if(alpha>=beta)break;
        }

        // 递归可能覆盖 direct-mapped 槽，写回前重新取得当前 key 的槽。
        Entry &dst=slot_for(key);
        if(dst.key!=key){dst=Entry();dst.key=key;}
        dst.age=age;
        if(best<=alpha0)dst.hi=std::min<int>(dst.hi,best);
        else if(best>=beta0)dst.lo=std::max<int>(dst.lo,best);
        else dst.lo=dst.hi=best;
        if(best_edge>=0)dst.best=(int8_t)b.sym[ci.sym][best_edge];
        // This out-parameter is supplied ONLY by the actual root proof call.
        // A completed fail-high proves this child's lower bound as well.
        if(root_witness&&best>=beta0&&best_edge>=0)*root_witness=best_edge;
        if(dst.lo>dst.hi){dst.lo=dst.hi=(int8_t)best;if(best_edge>=0)dst.best=(int8_t)b.sym[ci.sym][best_edge];}
        return best;
    }

#if TYPEB_TT_CHILD_CERT
    // A TT bound on a child can verify a root move without re-running DFS.
    // Captures retain the turn: v(parent,e)=gain+v(child), require child LOWER.
    // Noncaptures flip turn: v(parent,e)=-v(child), require child UPPER.
    // Only same-player-independent completed TT *bounds* are consulted.
    bool certified_child(U64 s,int e,int threshold){
        ++child_cert_checks;
        if(s>>e&1ULL)return false;
        int g=b.gain(s,e),lo,hi;
        if(!peek_bounds(s|(1ULL<<e),lo,hi)||lo>hi)return false;
        if((g>0&&g+lo>=threshold)||(g==0&&-hi>=threshold)){
            ++child_cert_hits;return true;
        }
        return false;
    }
#endif
    // A bound returned by MTD or WinProof is never used as an exact margin.
    // Always verify the chosen root move: a fail-low TT best move is not a witness.
    int witness(U64 s,U64 lm,int threshold){
        CanonInfo ci=canonical_info(s);Entry &entry=slot_for(ci.key);
        int preferred=-1;
        if(entry.key==ci.key&&entry.best>=0){
            int e=inv_sym[ci.sym][(unsigned char)entry.best];
            if(e>=0&&e<b.E&&!(s>>e&1))preferred=e;
        }
        int forced=chains?b.forced_capture(s):-1;
        if(forced>=0)preferred=forced;
        if(preferred>=0){
            if((national_cancelled()||seconds()>=deadline))throw Timeout{};
#if TYPEB_TT_CHILD_CERT
            if(certified_child(s,preferred,threshold))return preferred;
#endif
            if(child(s,lm,preferred,threshold-1,threshold)>=threshold)return preferred;
        }
        U64 f=b.full^s;
        while(f){
            if((national_cancelled()||seconds()>=deadline))throw Timeout{};
            int e=first(f);f&=f-1;if(e==preferred)continue;
#if TYPEB_TT_CHILD_CERT
            if(certified_child(s,e,threshold))return e;
#endif
            if(child(s,lm,e,threshold-1,threshold)>=threshold)return e;
        }
        return -1;
    }
    // PROOF_REPAIR_V2: preserve the root interval and certified action separately.
    // An already proved win/loss or witnessed move survives any later timeout.
    ExactResult solve(U64 s,double sec,U64 limit=0,int threshold=100){
        ExactResult r;double start=seconds();
        if(sec<=0)return r;
        deadline=start+sec;node_limit=limit;nodes=hits=oracle_hits=tt_move_order=0;++age;root_search_state=s;iso_tested=iso_cut=0;
#if TYPEB_SMALL_COMPONENT_ORBITS
        component_orbit_cuts=0;
#endif
#if TYPEB_TWIN_INCREMENTAL && FUSE_TWIN_ORBITS
        twin_incremental.init(s);
        twin_incremental_push=twin_incremental_saves=0;
#endif
#if TYPEB_TT_CHILD_CERT
        child_cert_hits=child_cert_checks=0;
#endif
        const bool decision=(threshold!=100);
        const int rem=b.remaining(s);
        int lo=-rem,hi=rem,guess=0;
        // Bounds on future *incremental* score, not current total score.
        r.root_lo=lo;r.root_hi=hi;
        if(s==b.full){
            r.margin_exact=true;r.exact_value=0;r.value=0;
            r.root_lo=r.root_hi=0;
            if(decision){r.outcome_proven=true;r.outcome=(0>=threshold?1:-1);}
            r.complete=true;r.elapsed=seconds()-start;return r;
        }
        U64 lm=to_late_mask(s);
        try{
            // Existing bounds from previous complete searches can be reused.
#if PROOF_REPAIR_REUSE_ROOT
            int prior_lo,prior_hi;
            if(peek_bounds(s,prior_lo,prior_hi)&&prior_lo<=prior_hi){
                lo=std::max(lo,prior_lo);hi=std::min(hi,prior_hi);
                if(lo>hi){lo=-rem;hi=rem;}
            }
#endif
            r.root_lo=lo;r.root_hi=hi;
            if(decision&&lo>=threshold){r.outcome_proven=true;r.outcome=1;}
            if(decision&&hi<threshold){r.outcome_proven=true;r.outcome=-1;}
#if PROOF_REPAIR_STATIC_WIN_ACTION
            // Leading by more than all remaining unclaimed boxes: any legal move wins.
            // A legal move alone is NOT an exact-optimal move certificate.
            if(decision&&lo>=threshold&&lo==-rem){
                U64 legal=b.full^s;
                if(legal){r.move=first(legal);r.value=lo;r.complete=true;r.winning=true;}
            }
#endif
            if(ob_combo_variant==5&&decision&&lo<threshold&&threshold<=hi){
                // Complete zero-window proof: a valid lower/upper bound is obtained
                // BEFORE trying to extract a particular witnessed winning move.
                int root_proved_move=-1;
                int v=dfs(s,lm,threshold-1,threshold,&root_proved_move);
                if(v>=threshold){
                    lo=std::max(lo,v);r.root_lo=lo;
                    r.outcome_proven=true;r.outcome=1;
                    // A root proof is not automatically a legal move proof.
                    int e=root_proved_move;
                    if(e<0)e=witness(s,lm,threshold);
                    if(e>=0){r.move=e;r.value=threshold;r.complete=true;r.winning=true;}
                }else{
                    hi=std::min(hi,v);r.root_hi=hi;guess=v;
                    r.outcome_proven=true;r.outcome=-1;
                }
            }
            // Only refine a proved winning action when explicitly requested;
            // never discard that action if refinement or optimal-move verification times out.
            bool refine=!r.complete;
#if PROOF_REPAIR_REFINE_WIN
            refine=refine||(r.complete&&r.winning);
#endif
            if(refine){
                if(ob_combo_variant>=3){
                    guess=std::max(lo,std::min(hi,guess));
                    while(lo<hi){
                        if((national_cancelled()||seconds()>=deadline))throw Timeout{};
                        int beta=guess==lo?guess+1:guess;
                        guess=dfs(s,lm,beta-1,beta);
                        if(guess<beta)hi=std::min(hi,guess);
                        else lo=std::max(lo,guess);
                        r.root_lo=lo;r.root_hi=hi;
                        if(decision){
                            if(lo>=threshold){r.outcome_proven=true;r.outcome=1;}
                            else if(hi<threshold){r.outcome_proven=true;r.outcome=-1;}
                        }
                    }
                    r.exact_value=lo;r.margin_exact=true;
                }else{
                    const int v=dfs(s,lm,-b.B-1,b.B+1);
                    lo=hi=v;r.root_lo=v;r.root_hi=v;
                    r.exact_value=v;r.margin_exact=true;
                }
                if(decision){r.outcome_proven=true;r.outcome=(r.exact_value>=threshold?1:-1);}
                // An existing win witness remains valid but may not be value-optimal.
                // Always verify a separate optimal move before upgrading its margin.
                if(r.complete){
                    if(r.value==r.exact_value){r.exact_move_proven=true;}
                    else{
                        int e=witness(s,lm,r.exact_value);
                        if(e>=0){
                            r.move=e;r.value=r.exact_value;r.exact_move_proven=true;
                        }
                    }
                }else{
                    r.value=r.exact_value;
                    int e=witness(s,lm,r.exact_value);
                    if(e>=0){
                        r.move=e;r.complete=true;r.exact_move_proven=true;
                        r.winning=decision&&r.exact_value>=threshold;
                    }
                }
            }
        }catch(const Timeout&){}
        // Own persistent per-call interval is authoritative even when root TT is
        // evicted or theory/forced-capture returns before storing any root entry.
        int blo,bhi;
        if(peek_bounds(s,blo,bhi)&&blo<=bhi){
            r.root_lo=std::max(r.root_lo,blo);
            r.root_hi=std::min(r.root_hi,bhi);
        }
        if(r.root_lo>r.root_hi){
            // Defensive guard against a corrupted TT record: own completed
            // searches are still authoritative; do not invent an exact result.
            r.root_lo=lo;r.root_hi=hi;
        }
        if(decision){
            if(r.root_lo>=threshold){r.outcome_proven=true;r.outcome=1;}
            else if(r.root_hi<threshold){r.outcome_proven=true;r.outcome=-1;}
        }
#if PROOF_CERT_LEDGER
        if(cert_valid && cert_state==s && cert_threshold==threshold){
            const ExactResult &prev=cert_result;
            const int L=std::max(r.root_lo,prev.root_lo);
            const int U=std::min(r.root_hi,prev.root_hi);
            if(L<=U){r.root_lo=L;r.root_hi=U;}
            if(prev.outcome_proven&&!r.outcome_proven){
                r.outcome_proven=true;r.outcome=prev.outcome;
            }
            if(prev.margin_exact&&!r.margin_exact){
                r.margin_exact=true;r.exact_value=prev.exact_value;
            }
            // A previously verified optimal move is preferred over a mere win
            // witness. Otherwise preserve the old witness if the new search
            // timed out before proving *any* actionable move.
            if(prev.complete && (!r.complete || (prev.exact_move_proven&&!r.exact_move_proven))){
                r.complete=true;r.move=prev.move;r.value=prev.value;
                r.winning=prev.winning;r.exact_move_proven=prev.exact_move_proven;
            }
            // The root TT could be evicted. The prior completed certificate
            // remains valid, and we never replace it with a weaker status.
        }
        cert_valid=true;cert_state=s;cert_threshold=threshold;
        cert_result=r;
#endif
#if PROOF_CERT_INVARIANTS
        // Fail closed on *internal contradiction*. Does not claim to replace
        // independent minimax validation. The score parity is a game invariant:
        // each of the remaining boxes is eventually won by exactly one player.
        bool consistent=(-rem<=r.root_lo && r.root_lo<=r.root_hi && r.root_hi<=rem);
        if(r.margin_exact){
            consistent=consistent&&(r.root_lo<=r.exact_value && r.exact_value<=r.root_hi);
            consistent=consistent&&(((r.exact_value^rem)&1)==0);
        }
        if(r.complete) consistent=consistent&&r.move>=0&&r.move<b.E&&!(s>>r.move&1ULL);
        if(r.winning) consistent=consistent&&r.complete&&r.outcome_proven&&r.outcome==1;
        if(r.exact_move_proven) consistent=consistent&&r.complete&&r.margin_exact&&r.value==r.exact_value;
        if(r.outcome_proven&&decision){
            consistent=consistent&&((r.outcome==1&&r.root_lo>=threshold)||
                         (r.outcome==-1&&r.root_hi<threshold));
        }
        if(!consistent){
#if PROOF_CERT_LEDGER
            cert_valid=false;
#endif
            r=ExactResult{};r.root_lo=-rem;r.root_hi=rem;
        }
#endif
        r.nodes=nodes;r.hits=hits;r.elapsed=seconds()-start;return r;
    }
    ExactResult decide(U64 s,int score_diff,double sec){
        return solve(s,sec,0,1-score_diff);
    }
};
}

// ===== KataGomo Native Network =====
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define NN984_HAS_AVX2_KERNEL 1
#else
#define NN984_HAS_AVX2_KERNEL 0
#endif
// KataGomo native CPU network (165 float32 tensors used by inference).
// Architecture: 16x 4-head RoPE/SwiGLU transformer, 128 channels, odd-half trunk;
// spatial 22x11x11 + global19, policy logits4x122, win/loss/no-result logits3.
// No Python/PyTorch/ONNX/CUDA or external .so needed at runtime.
namespace ob {
struct Prediction {std::array<float,60> policy{};float win=0,margin=0;};
struct Network {
    mutable accel::Context acceleration;
    mutable std::uint64_t linear_calls=0;
    struct PackedLinear {int in=0,out=0;std::vector<float> data;};
    std::unordered_map<const float*,PackedLinear> packed;
    static bool supports_avx2(){
#if NN984_HAS_AVX2_KERNEL
        __builtin_cpu_init();return __builtin_cpu_supports("avx2");
#else
        return false;
#endif
    }
    bool simd_enabled=supports_avx2();
    const char* backend_name()const{return acceleration.mode==accel::NATIVE?(simd_enabled?"avx2_fp32":"scalar_fp32"):accel::name(acceleration.mode);}
    mutable double inference_max_s=0,inference_last_s=0;
    std::array<int,60> odd_positions{};
    float rope_cos[60][32]{},rope_sin[60][32]{};
    bool ready=false;
    uint64_t model_epoch=0; // 模型重载后使独立 NN 预测缓存失效。
    std::unordered_map<std::string,std::vector<float>> weights;
    std::string loaded_path;
    static float silu(float x){return x/(1.0f+std::exp(-x));}
    const float* get(const std::string &k,int required=-1)const{
        auto it=weights.find(k);
        if(it==weights.end()||(required>=0&&int(it->second.size())!=required))throw std::runtime_error("KataGomo missing tensor: "+k);
        return it->second.data();
    }
    static uint64_t checksum(const std::vector<unsigned char>&bytes,size_t off){
        uint64_t h=14695981039346656037ULL;
        for(size_t i=off;i<bytes.size();++i){h^=bytes[i];h*=1099511628211ULL;}return h;
    }
    bool load(const std::string &path){
        ++model_epoch;
        ready=false;inference_max_s=inference_last_s=0;
        packed.clear();weights.clear();loaded_path.clear();
        std::ifstream in(path,std::ios::binary|std::ios::ate);
        if(!in)return false;
        // KGCKPT03 binds this file to the designated cycle3548 SWA model identity.
        std::streamoff bytes=in.tellg();if(bytes!=12299435)return false;
        std::vector<unsigned char> file(size_t(bytes),0);
        in.seekg(0);if(!in.read(reinterpret_cast<char*>(file.data()),std::streamsize(file.size())))return false;
        if(file.size()<52||std::memcmp(file.data(),"KGCKPT03",8)!=0)return false;
        auto rd32=[&](size_t off)->uint32_t{
            if(off+4>file.size())throw std::runtime_error("truncated model");
            return uint32_t(file[off])|(uint32_t(file[off+1])<<8)|(uint32_t(file[off+2])<<16)|(uint32_t(file[off+3])<<24);
        };
        auto rd64=[&](size_t off)->uint64_t{return uint64_t(rd32(off))|(uint64_t(rd32(off+4))<<32);};
        try{
            uint32_t count=rd32(8);
            if(count!=165||rd64(12)!=checksum(file,52))return false;
            const char* expected_source=OB_NN_CHECKPOINT_ID_HEX;
            if(std::strlen(expected_source)!=64)return false;
            for(int j=0;j<32;j++){
                int hi=expected_source[2*j],lo=expected_source[2*j+1];
                hi=hi>='0'&&hi<='9'?hi-'0':hi>='a'&&hi<='f'?hi-'a'+10:-1;
                lo=lo>='0'&&lo<='9'?lo-'0':lo>='a'&&lo<='f'?lo-'a'+10:-1;
                if(hi<0||lo<0||file[20+j]!=((hi<<4)|lo))return false;
            }
            size_t at=52;
            for(uint32_t i=0;i<count;i++){
                if(at+6>file.size())return false;
                uint16_t length=uint16_t(file[at])|(uint16_t(file[at+1])<<8);
                uint32_t elems=rd32(at+2);at+=6;
                if(length==0||length>255||elems>1000000||at+length+size_t(elems)*4>file.size())return false;
                std::string key((const char*)&file[at],length);at+=length;
                std::vector<float> data(elems);std::memcpy(data.data(),file.data()+at,size_t(elems)*4);at+=size_t(elems)*4;
                for(float value:data)if(!std::isfinite(value))return false;
                if(!weights.emplace(key,std::move(data)).second)return false;
            }
            if(at!=file.size())return false;
            // Fail closed on weights of another network or an incomplete export.
            get("conv_spatial.weight",128*22*3*3);get("linear_global.weight",128*19);
            get("norm_trunkfinal.scale",128);get("norm_trunkfinal.beta",128);
            get("norm_trunkfinal.running_mean",128);get("norm_trunkfinal.running_std",128);
            for(int i=0;i<16;i++){
                std::string p="blocks."+std::to_string(i)+".";
                for(auto n:{"q_proj.weight","k_proj.weight","v_proj.weight","out_proj.weight"})get(p+n,128*128);
                get(p+"norm1.weight",128);get(p+"norm2.weight",128);
                get(p+"ffn_linear1.weight",320*128);get(p+"ffn_linear_gate.weight",320*128);
                get(p+"ffn_linear2.weight",128*320);
            }
            get("policy_head.conv1p.weight",32*128);get("policy_head.conv1g.weight",32*128);
            get("policy_head.biasg.beta",32);get("policy_head.bias2.beta",32);
            get("policy_head.linear_g.weight",32*96);get("policy_head.conv2p.weight",4*32);
            get("value_head.conv1.weight",32*128);get("value_head.bias1.beta",32);
            get("value_head.linear2.weight",96*96);get("value_head.linear2.bias",96);
            get("value_head.linear_valuehead.weight",3*96);get("value_head.linear_valuehead.bias",3);
            get("policy_head.linear_pass.weight",4*96);
            get("value_head.linear_miscvaluehead.weight",10*96);get("value_head.linear_miscvaluehead.bias",10);
            const float* norm_std=get("norm_trunkfinal.running_std",128);
            for(int j=0;j<128;j++)if(norm_std[j]<=0)return false;
        }catch(...){weights.clear();return false;}
        prepare_rope();
        if(simd_enabled)prepare_linear_weights();
        acceleration.prepare(*this);
        ready=true;loaded_path=path;return true;
    }
    void prepare_rope(){
        int t=0;
        for(int pos=0;pos<121;pos++)if((pos/11+pos%11)%2){
            odd_positions[t]=pos;int px=pos%11,py=pos/11;
            for(int j=0;j<16;j++){
                float freq=std::pow(100.f,-float(j%8)/8.f);
                float angle=(j<8?py:px)*freq;
                rope_cos[t][2*j]=rope_cos[t][2*j+1]=std::cos(angle);
                rope_sin[t][2*j]=rope_sin[t][2*j+1]=std::sin(angle);
            }++t;
        }
    }
    void pack_linear(const std::string&name,int in,int out){
        const float*w=get(name,in*out);PackedLinear item;item.in=in;item.out=out;
        item.data.resize(size_t(in)*out);
        for(int j=0;j<in;j++)for(int o=0;o<out;o++)item.data[size_t(j)*out+o]=w[size_t(o)*in+j];
        packed.emplace(w,std::move(item));
    }
    void prepare_linear_weights(){
        for(int block=0;block<16;block++){
            std::string p="blocks."+std::to_string(block)+".";
            for(auto name:{"q_proj.weight","k_proj.weight","v_proj.weight","out_proj.weight"})
                pack_linear(p+name,128,128);
            pack_linear(p+"ffn_linear1.weight",128,320);
            pack_linear(p+"ffn_linear_gate.weight",128,320);
            pack_linear(p+"ffn_linear2.weight",320,128);
        }
        for(auto name:{"policy_head.conv1p.weight","policy_head.conv1g.weight","value_head.conv1.weight"})
            pack_linear(name,128,32);
        pack_linear("policy_head.linear_g.weight",96,32);
        pack_linear("value_head.linear2.weight",96,96);
    }
#if NN984_HAS_AVX2_KERNEL
    // Accumulate along the original input order, parallelizing output channels.
    // Separate multiply/add preserves FP32 rounding; no FMA or quantization.
    __attribute__((target("avx2,no-fma"),optimize("fp-contract=off")))
    static void matmul_avx2(const float*src,const float*w,const float*bias,
                            int rows,int in,int out,float*dst){
        const __m256 zero=_mm256_setzero_ps();
        for(int r=0;r<rows;r+=2){
            const float*x0=src+size_t(r)*in;
            const float*x1=r+1<rows?x0+in:x0;
            for(int o=0;o<out;o+=32){
                __m256 a0=bias?_mm256_loadu_ps(bias+o):zero;
                __m256 a1=bias?_mm256_loadu_ps(bias+o+8):zero;
                __m256 a2=bias?_mm256_loadu_ps(bias+o+16):zero;
                __m256 a3=bias?_mm256_loadu_ps(bias+o+24):zero;
                __m256 b0=a0,b1=a1,b2=a2,b3=a3;
                for(int j=0;j<in;j++){
                    const float*k=w+size_t(j)*out+o;
                    __m256 u=_mm256_set1_ps(x0[j]),v=_mm256_set1_ps(x1[j]);
                    __m256 k0=_mm256_loadu_ps(k),k1=_mm256_loadu_ps(k+8);
                    __m256 k2=_mm256_loadu_ps(k+16),k3=_mm256_loadu_ps(k+24);
                    a0=_mm256_add_ps(a0,_mm256_mul_ps(u,k0));b0=_mm256_add_ps(b0,_mm256_mul_ps(v,k0));
                    a1=_mm256_add_ps(a1,_mm256_mul_ps(u,k1));b1=_mm256_add_ps(b1,_mm256_mul_ps(v,k1));
                    a2=_mm256_add_ps(a2,_mm256_mul_ps(u,k2));b2=_mm256_add_ps(b2,_mm256_mul_ps(v,k2));
                    a3=_mm256_add_ps(a3,_mm256_mul_ps(u,k3));b3=_mm256_add_ps(b3,_mm256_mul_ps(v,k3));
                }
                float*y=dst+size_t(r)*out+o;
                _mm256_storeu_ps(y,a0);_mm256_storeu_ps(y+8,a1);
                _mm256_storeu_ps(y+16,a2);_mm256_storeu_ps(y+24,a3);
                if(r+1<rows){y+=out;
                    _mm256_storeu_ps(y,b0);_mm256_storeu_ps(y+8,b1);
                    _mm256_storeu_ps(y+16,b2);_mm256_storeu_ps(y+24,b3);
                }
            }
        }
    }
#endif
    void matmul(const float*src,const float*w,const float*bias,int rows,int in,int out,std::vector<float>&dst)const{
        dst.resize(size_t(rows)*out);
        ++linear_calls;
        if(acceleration.linear(src,w,bias,rows,in,out,dst))return;
#if NN984_HAS_AVX2_KERNEL
        if(simd_enabled&&out%32==0){
            auto it=packed.find(w);
            if(it!=packed.end()&&it->second.in==in&&it->second.out==out){
                matmul_avx2(src,it->second.data.data(),bias,rows,in,out,dst.data());return;
            }
        }
#endif
        for(int i=0;i<rows;i++){
            const float*x=src+size_t(i)*in;float*y=dst.data()+size_t(i)*out;
            for(int o=0;o<out;o++){
                const float*k=w+size_t(o)*in;float s=bias?bias[o]:0.f;
                for(int j=0;j<in;j++)s+=x[j]*k[j];
                y[o]=s;
            }
        }
    }
#if NN984_HAS_AVX2_KERNEL
    // Range reduction plus a degree-8 polynomial, all FP32; unusual lanes use expf.
    __attribute__((target("avx2,no-fma"),optimize("fp-contract=off")))
    static __m256 exp_avx2(__m256 input){
        __m256 x=_mm256_min_ps(_mm256_max_ps(input,_mm256_set1_ps(-80.f)),_mm256_set1_ps(80.f));
        __m256 scaled=_mm256_mul_ps(x,_mm256_set1_ps(1.4426950408889634f));
        __m256i n=_mm256_cvtps_epi32(scaled);__m256 nf=_mm256_cvtepi32_ps(n);
        __m256 r=_mm256_sub_ps(x,_mm256_mul_ps(nf,_mm256_set1_ps(.693359375f)));
        r=_mm256_sub_ps(r,_mm256_mul_ps(nf,_mm256_set1_ps(-.00021219444005469058f)));
        __m256 p=_mm256_set1_ps(1.f/40320.f);
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(1.f/5040.f));
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(1.f/720.f));
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(1.f/120.f));
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(1.f/24.f));
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(1.f/6.f));
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(.5f));
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(1.f));
        p=_mm256_add_ps(_mm256_mul_ps(p,r),_mm256_set1_ps(1.f));
        __m256 power=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n,_mm256_set1_epi32(127)),23));
        __m256 result=_mm256_mul_ps(p,power);
        __m256 exceptional=_mm256_or_ps(_mm256_cmp_ps(input,_mm256_set1_ps(-80.f),_CMP_LT_OQ),
                                       _mm256_cmp_ps(input,_mm256_set1_ps(80.f),_CMP_GT_OQ));
        exceptional=_mm256_or_ps(exceptional,_mm256_cmp_ps(input,input,_CMP_UNORD_Q));
        int mask=_mm256_movemask_ps(exceptional);
        if(mask){float original[8],values[8];_mm256_storeu_ps(original,input);_mm256_storeu_ps(values,result);
            for(int j=0;j<8;j++)if(mask&(1<<j))values[j]=std::exp(original[j]);
            result=_mm256_loadu_ps(values);
        }return result;
    }
    __attribute__((target("avx2,no-fma"),optimize("fp-contract=off")))
    static void silu_avx2(float*x,const float*gate,size_t size){
        size_t i=0;const __m256 one=_mm256_set1_ps(1.f),zero=_mm256_setzero_ps();
        for(;i+8<=size;i+=8){
            __m256 a=_mm256_loadu_ps(x+i);
            __m256 z=_mm256_div_ps(a,_mm256_add_ps(one,exp_avx2(_mm256_sub_ps(zero,a))));
            if(gate)z=_mm256_mul_ps(z,_mm256_loadu_ps(gate+i));
            _mm256_storeu_ps(x+i,z);
        }
        for(;i<size;i++)x[i]=silu(x[i])*(gate?gate[i]:1.f);
    }
#endif
    void activate(std::vector<float>&x,const float*gate=nullptr)const{
#if NN984_HAS_AVX2_KERNEL
        if(simd_enabled){silu_avx2(x.data(),gate,x.size());return;}
#endif
        for(size_t i=0;i<x.size();i++)x[i]=silu(x[i])*(gate?gate[i]:1.f);
    }
#if NN984_HAS_AVX2_KERNEL
    __attribute__((target("avx2,no-fma"),optimize("fp-contract=off")))
    static void attention_scores_avx2(const float*q,const float*keys,float*score){
        const __m256 scale=_mm256_set1_ps(std::sqrt(32.f));
        for(int u=0;u<64;u+=8){
            __m256 total=_mm256_setzero_ps();
            for(int j=0;j<32;j++)
                total=_mm256_add_ps(total,_mm256_mul_ps(_mm256_set1_ps(q[j]),_mm256_loadu_ps(keys+j*64+u)));
            _mm256_storeu_ps(score+u,_mm256_div_ps(total,scale));
        }
    }
    __attribute__((target("avx2,no-fma"),optimize("fp-contract=off")))
    static void attention_exp_avx2(float*score,float maximum){
        const __m256 m=_mm256_set1_ps(maximum);
        int u=0;for(;u+8<=60;u+=8)
            _mm256_storeu_ps(score+u,exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(score+u),m)));
        for(;u<60;u++)score[u]=std::exp(score[u]-maximum);
    }
    __attribute__((target("avx2,no-fma"),optimize("fp-contract=off")))
    static void attention_values_avx2(const float*score,float sum,const float*v,float*dst){
        __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0;
        for(int u=0;u<60;u++){
            __m256 mass=_mm256_set1_ps(score[u]/sum);const float*row=v+u*128;
            a0=_mm256_add_ps(a0,_mm256_mul_ps(mass,_mm256_loadu_ps(row)));
            a1=_mm256_add_ps(a1,_mm256_mul_ps(mass,_mm256_loadu_ps(row+8)));
            a2=_mm256_add_ps(a2,_mm256_mul_ps(mass,_mm256_loadu_ps(row+16)));
            a3=_mm256_add_ps(a3,_mm256_mul_ps(mass,_mm256_loadu_ps(row+24)));
        }
        _mm256_storeu_ps(dst,a0);_mm256_storeu_ps(dst+8,a1);
        _mm256_storeu_ps(dst+16,a2);_mm256_storeu_ps(dst+24,a3);
    }
#endif
    static void rms(std::vector<float>&x,const float*w,int rows){
        for(int i=0;i<rows;i++){
            float *p=x.data()+i*128;float norm=1e-6f;
            for(int j=0;j<128;j++)norm+=p[j]*p[j]/128.f;
            norm=1.f/std::sqrt(norm);
            for(int j=0;j<128;j++)p[j]*=norm*w[j];
        }
    }
    static void pool(const std::vector<float>&x,int channels,bool withMax,std::vector<float>&out){
        out.resize(channels*3);float stretch=(std::sqrt(121.f)-14.f)/10.f;
        for(int c=0;c<channels;c++){
            float sum=0,maxv=-1e30f;
            for(int k=0;k<121;k++){
                float z=x[k*channels+c];sum+=z;maxv=std::max(maxv,z);
            }
            float avg=sum/121.f;
            out[c]=avg;out[channels+c]=avg*stretch;
            out[channels*2+c]=withMax?maxv:avg*(stretch*stretch-.1f);
        }
    }
    void inputV7(const Board&b,U64 s,int diff,int toMove,std::vector<float>&sp,std::vector<float>&global)const{
        sp.assign(22*121,0.f);global.assign(19,0.f);
        for(int y=0;y<11;y++)for(int x=0;x<11;x++){
            int t=y*11+x;sp[t]=1.f;
            if((x&1)==0&&(y&1)==0)sp[121+t]=1.f;
            if((x&1)&&(y&1))sp[2*121+t]=1.f;
        }
        for(int e=0;e<b.E;e++)if((s>>e)&1ULL){int pos=b.y[e]*11+b.x[e];sp[3*121+pos]=1.f;}
        // Exact implementation of KataGomo/DotsAndBoxes NNInputs::fillRowV7 for
        // a standard 5x5 game, board 11x11, komi=0, playoutDoublingAdvantage=0.
        // ResultsBeforeNN::init sets inited=true and leaves winner=C_WALL.
        global[1]=1.f;
        float score=float(diff);
        global[6]=score*.25f;
        global[7]=score*.2f; // sqrt(25) = 5
        global[8]=score*.16f; // 4/25
        global[9]=1.f;       // 25 boxes is odd
        global[11]=float(pop(s)&1);
        global[12]=float(diff&1);
    }
    void raw_logits(const Board&b,U64 s,int diff,int toMove,float policy[122],float value[3],float*scoreMean=nullptr)const{
        if(!ready)throw std::runtime_error("KataGomo weights not loaded");
        const double forward_begin=seconds();
        linear_calls=0;
        accel::Workspace local_workspace;
        auto& workspace=acceleration.reuse()?acceleration.workspace:local_workspace;
        auto& sp=workspace.sp;auto& gl=workspace.gl;inputV7(b,s,diff,toMove,sp,gl);
        const float*stem=get("conv_spatial.weight");const float*wg=get("linear_global.weight");
        float globals[128]{};
        for(int c=0;c<128;c++)for(int k=0;k<19;k++)globals[c]+=wg[c*19+k]*gl[k];
        auto& trunk=workspace.trunk;trunk.assign(121*128,0.f);
        if(!acceleration.sparse()){
        {
        for(int y=0;y<11;y++)for(int x=0;x<11;x++){
            float *dst=trunk.data()+(y*11+x)*128;
            for(int c=0;c<128;c++){
                float z=globals[c];
                for(int ic=0;ic<22;ic++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++){
                    int yy=y+ky-1,xx=x+kx-1;
                    if((unsigned)yy>=11||(unsigned)xx>=11)continue;
                    z+=stem[((c*22+ic)*3+ky)*3+kx]*sp[ic*121+yy*11+xx];
                }
                dst[c]=z;
            }
        }
        }
        }
        const auto&ids=odd_positions;
        auto& x=workspace.x;x.resize(60*128);
        if(acceleration.sparse())acceleration.stem(b,s,globals,x);
        else for(int t=0;t<60;t++)std::copy_n(trunk.data()+ids[t]*128,128,x.data()+t*128);
        const float (*ropeC)[32]=rope_cos,(*ropeS)[32]=rope_sin;
        // Reuse capacities across the16 blocks within this synchronous forward.
        auto& norm=workspace.norm;auto& q=workspace.q;auto& k=workspace.k;auto& v=workspace.v;
        auto& attended=workspace.attended;auto& key_columns=workspace.key_columns;
        auto& proj=workspace.proj;auto& a=workspace.a;auto& gate=workspace.gate;
        for(int block=0;block<16;block++){
            std::string p="blocks."+std::to_string(block)+".";
            norm=x;
            rms(norm,get(p+"norm1.weight"),60);
            if(acceleration.fused()){
                matmul(norm.data(),acceleration.qkv_weights[block].data(),nullptr,60,128,384,workspace.qkv);
                q.resize(60*128);k.resize(60*128);v.resize(60*128);
                for(int t=0;t<60;t++){
                    std::copy_n(workspace.qkv.data()+t*384,128,q.data()+t*128);
                    std::copy_n(workspace.qkv.data()+t*384+128,128,k.data()+t*128);
                    std::copy_n(workspace.qkv.data()+t*384+256,128,v.data()+t*128);
                }
            }else{
                matmul(norm.data(),get(p+"q_proj.weight"),nullptr,60,128,128,q);
                matmul(norm.data(),get(p+"k_proj.weight"),nullptr,60,128,128,k);
                matmul(norm.data(),get(p+"v_proj.weight"),nullptr,60,128,128,v);
            }
            for(int t=0;t<60;t++)for(int h=0;h<4;h++)for(int j=0;j<16;j++){
                int off=t*128+h*32+j*2;float c=ropeC[t][2*j],sn=ropeS[t][2*j];
                float a=q[off],bq=q[off+1];q[off]=a*c-bq*sn;q[off+1]=a*sn+bq*c;
                float ak=k[off],bk=k[off+1];k[off]=ak*c-bk*sn;k[off+1]=ak*sn+bk*c;
            }
            attended.assign(60*128,0.f);
#if NN984_HAS_AVX2_KERNEL
            if(simd_enabled){
                key_columns.assign(4*32*64,0.f);
                for(int h=0;h<4;h++)for(int j=0;j<32;j++)for(int u=0;u<60;u++)
                    key_columns[(h*32+j)*64+u]=k[u*128+h*32+j];
            }
#endif
            for(int h=0;h<4;h++)for(int t=0;t<60;t++){
                float score[64],maxscore=-1e30f;
#if NN984_HAS_AVX2_KERNEL
                if(simd_enabled)attention_scores_avx2(q.data()+t*128+h*32,key_columns.data()+h*32*64,score);
                else
#endif
                for(int u=0;u<60;u++){
                    float z=0;const float*qa=q.data()+t*128+h*32,*ka=k.data()+u*128+h*32;
                    for(int j=0;j<32;j++)z+=qa[j]*ka[j];
                    score[u]=z/ std::sqrt(32.f);
                }
                for(int u=0;u<60;u++)maxscore=std::max(maxscore,score[u]);
#if NN984_HAS_AVX2_KERNEL
                if(simd_enabled)attention_exp_avx2(score,maxscore);
                else
#endif
                for(int u=0;u<60;u++)score[u]=std::exp(score[u]-maxscore);
                float sum=0;for(int u=0;u<60;u++)sum+=score[u];
                float*dst=attended.data()+t*128+h*32;
#if NN984_HAS_AVX2_KERNEL
                if(simd_enabled)attention_values_avx2(score,sum,v.data()+h*32,dst);
                else
#endif
                for(int u=0;u<60;u++){
                    float mass=score[u]/sum;const float*vs=v.data()+u*128+h*32;
                    for(int j=0;j<32;j++)dst[j]+=mass*vs[j];
                }
            }
            matmul(attended.data(),get(p+"out_proj.weight"),nullptr,60,128,128,proj);
            for(size_t i=0;i<x.size();i++)x[i]+=proj[i];
            norm=x;rms(norm,get(p+"norm2.weight"),60);
            if(acceleration.fused()){
                matmul(norm.data(),acceleration.upgate_weights[block].data(),nullptr,60,128,640,workspace.upgate);
                a.resize(60*320);gate.resize(60*320);
                for(int t=0;t<60;t++){
                    std::copy_n(workspace.upgate.data()+t*640,320,a.data()+t*320);
                    std::copy_n(workspace.upgate.data()+t*640+320,320,gate.data()+t*320);
                }
            }else{
                matmul(norm.data(),get(p+"ffn_linear1.weight"),nullptr,60,128,320,a);
                matmul(norm.data(),get(p+"ffn_linear_gate.weight"),nullptr,60,128,320,gate);
            }
            activate(a,gate.data());
            matmul(a.data(),get(p+"ffn_linear2.weight"),nullptr,60,320,128,proj);
            for(size_t i=0;i<x.size();i++)x[i]+=proj[i];
        }
        // Restore odd-half transformer trunk back to the full board.
        std::fill(trunk.begin(),trunk.end(),0.f);
        for(int t=0;t<60;t++)std::copy_n(x.data()+t*128,128,trunk.data()+ids[t]*128);
        const float *scale=get("norm_trunkfinal.scale"),*beta=get("norm_trunkfinal.beta");
        const float *means=get("norm_trunkfinal.running_mean"),*stds=get("norm_trunkfinal.running_std");
        for(int j=0;j<121;j++)for(int c=0;c<128;c++){
            float z=trunk[j*128+c];z=((z-means[c])/stds[c])*scale[c]+beta[c];
            trunk[j*128+c]=z;
        }
        activate(trunk);
        auto& pp=workspace.pp;auto& pg=workspace.pg;
        matmul(trunk.data(),get("policy_head.conv1p.weight"),nullptr,121,128,32,pp);
        matmul(trunk.data(),get("policy_head.conv1g.weight"),nullptr,121,128,32,pg);
        const float *bg=get("policy_head.biasg.beta"),*b2=get("policy_head.bias2.beta");
        for(int i=0;i<121;i++)for(int c=0;c<32;c++)pg[i*32+c]+=bg[c];
        activate(pg);
        auto& pooled=workspace.pooled;auto& poolmap=workspace.poolmap;
        pool(pg,32,true,pooled);
        matmul(pooled.data(),get("policy_head.linear_g.weight"),nullptr,1,96,32,poolmap);
        for(int i=0;i<121;i++)for(int c=0;c<32;c++)pp[i*32+c]=pp[i*32+c]+poolmap[c]+b2[c];
        activate(pp);
        auto& plog=workspace.plog;
        matmul(pp.data(),get("policy_head.conv2p.weight"),nullptr,121,32,4,plog);
        // Policy head 0 = present player's policy; 121=pass (not a legal normal move).
        for(int i=0;i<121;i++)policy[i]=plog[i*4];
        float passpooled[4]{};const float*wpass=get("policy_head.linear_pass.weight",4*96);
        for(int j=0;j<4;j++)for(int k=0;k<96;k++)passpooled[j]+=wpass[j*96+k]*pooled[k];
        policy[121]=passpooled[0];
        auto& vconv=workspace.vconv;auto& vpool=workspace.vpool;auto& hidden=workspace.hidden;auto& output=workspace.output;
        matmul(trunk.data(),get("value_head.conv1.weight"),nullptr,121,128,32,vconv);
        const float*b1=get("value_head.bias1.beta");
        for(int i=0;i<121;i++)for(int c=0;c<32;c++)vconv[i*32+c]+=b1[c];
        activate(vconv);
        pool(vconv,32,false,vpool);
        matmul(vpool.data(),get("value_head.linear2.weight"),get("value_head.linear2.bias"),1,96,96,hidden);
        activate(hidden);
        matmul(hidden.data(),get("value_head.linear_valuehead.weight"),get("value_head.linear_valuehead.bias"),1,96,3,output);
        for(int i=0;i<3;i++)value[i]=output[i];
        if(scoreMean){
            float z=get("value_head.linear_miscvaluehead.bias",10)[0];
            const float*m=get("value_head.linear_miscvaluehead.weight",10*96);
            for(int j=0;j<96;j++)z+=hidden[j]*m[j];
            *scoreMean=z;
        }
        inference_last_s=seconds()-forward_begin;
        inference_max_s=std::max(inference_max_s,inference_last_s);
    }
    Prediction predict(const Board&b,U64 s,int diff,int toMove=0)const{
        Prediction out;float pol[122],val[3],scoreMean;raw_logits(b,s,diff,toMove,pol,val,&scoreMean);
        float maxp=-1e30f;
        for(int i=0;i<b.E;i++)if(!(s>>i&1ULL)){
            int pos=b.y[i]*11+b.x[i];maxp=std::max(maxp,pol[pos]);
        }
        float sum=0;
        for(int i=0;i<b.E;i++)if(!(s>>i&1ULL)){
            int pos=b.y[i]*11+b.x[i];out.policy[i]=std::exp(pol[pos]-maxp);sum+=out.policy[i];
        }
        if(sum>0)for(int i=0;i<b.E;i++)out.policy[i]/=sum;
        float m=std::max(val[0],std::max(val[1],val[2]));
        float a=std::exp(val[0]-m),z=std::exp(val[1]-m),c=std::exp(val[2]-m);
        out.win=(a-z)/(a+z+c);out.margin=(20.f*scoreMean-float(diff))/float(b.B);
        return out;
    }
};
}

// ===== OracleBox search.hpp =====
#ifndef OB_ROLLOUT_HANDOUT_PATCH_HPP
#define OB_ROLLOUT_HANDOUT_PATCH_HPP

// 放在 ob::Board 定义之后、ob::Search 定义之前。
// 只供快速 rollout 使用；返回 true 也不得据此把起始 MCTS 节点标记 solved。
// 支持的剩余结构严格限制为：一个 2 格单端开链尾或 4 格双端开链尾，
// 加若干未打开的长链(>=3格)/环(>=4格)。其余结构一律返回 false。
namespace ob {
struct RolloutHandoutStats {
    U64 checks=0,degree_pass=0,chain2_hits=0,tail4_hits=0;
    U64 handout_preferred=0,take_preferred=0,ties=0,dp_transitions=0;
};
struct RolloutHandoutResult {
    int value=0,take_value=0,handout_value=0;
    int move=-1,tail_size=0,closed_components=0;
};

inline bool rollout_handout_tail_probe(const Board &b,U64 s,
                                      RolloutHandoutResult &out,
                                      RolloutHandoutStats *stats=nullptr){
    if(stats)++stats->checks;
    if(b.B<1||b.B>25||(s&~b.full))return false;
    int degree[25],total_ones=0;
    uint32_t active=0;
    for(int i=0;i<b.B;i++){
        degree[i]=pop(b.bm[i]&~s);
        if(degree[i]>2)return false;
        if(degree[i])active|=uint32_t(1)<<i;
        if(degree[i]==1&&++total_ones>2)return false;
    }
    if(!active||total_ones<1)return false;
    if(stats)++stats->degree_pass;

    int length[7],leave[7],count=0,tail=0,take_move=-1,handout_move=-1;
    uint32_t seen=0;
    for(int root=0;root<b.B;root++){
        if(!(active>>root&1)||(seen>>root&1))continue;
        int queue[25],head=0,back=0,ones=0,boundary=0;
        U64 component_edges=0;
        queue[back++]=root;seen|=uint32_t(1)<<root;
        while(head<back){
            int box=queue[head++];ones+=degree[box]==1;
            U64 free=b.bm[box]&~s;component_edges|=free;
            while(free){
                int edge=first(free);free&=free-1;
                if(b.cnt[edge]==1){++boundary;continue;}
                if(b.cnt[edge]!=2)return false;
                int next=b.adj[edge][0]^b.adj[edge][1]^box;
                if(next<0||next>=b.B||degree[next]==0)return false;
                if(!(seen>>next&1)){
                    seen|=uint32_t(1)<<next;queue[back++]=next;
                }
            }
        }
        if(ones==0){
            if(count>=7)return false;
            if(boundary==2&&back>=3){length[count]=back;leave[count++]=2;}
            else if(boundary==0&&back>=4){length[count]=back;leave[count++]=4;}
            else return false;
        }else{
            if(tail)return false; // 多个已经打开的组件不套用本补丁公式。
            if(ones==1&&boundary==1&&back==2)tail=2;
            else if(ones==2&&boundary==0&&back==4)tail=4;
            else return false;
            while(component_edges){
                int edge=first(component_edges);component_edges&=component_edges-1;
                if(b.gain(s,edge)>0){if(take_move<0)take_move=edge;}
                else{
                    if(handout_move>=0)return false;
                    handout_move=edge;
                }
            }
            if(take_move<0||handout_move<0)return false;
        }
    }
    if(!tail)return false;

    // 至多 (25-2)/3=7 个闭合组件，128 个子集、最多448次转移。
    // 局部栈上DP，不增加持久缓存，不调用通用Exact或LateExact。
    int dp[128];dp[0]=0;
    for(int mask=1;mask<(1<<count);mask++){
        int best=-100;
        for(int i=0;i<count;i++)if(mask>>i&1){
            int rest=dp[mask^(1<<i)];
            int take=-length[i]-rest;
            int keep=2*leave[i]-length[i]+rest;
            best=std::max(best,std::min(take,keep));
            if(stats)++stats->dp_transitions;
        }
        dp[mask]=best;
    }
    int rest=dp[(1<<count)-1];
    RolloutHandoutResult result;
    result.take_value=tail+rest;
    result.handout_value=-tail-rest;
    result.value=std::max(result.take_value,result.handout_value);
    result.move=result.handout_value>result.take_value?handout_move:take_move;
    result.tail_size=tail;result.closed_components=count;out=result;
    if(stats){
        if(tail==2)++stats->chain2_hits;else ++stats->tail4_hits;
        if(result.handout_value>result.take_value)++stats->handout_preferred;
        else if(result.take_value>result.handout_value)++stats->take_preferred;
        else ++stats->ties;
    }
    return true;
}

inline bool rollout_handout_tail_value(const Board &b,U64 s,int &value,
                                      RolloutHandoutStats *stats=nullptr){
    RolloutHandoutResult result;
    if(!rollout_handout_tail_probe(b,s,result,stats))return false;
    value=result.value;return true;
}
} // namespace ob

#endif

// Process sampling is infrequent; memory accounting remains available if the OS query fails.
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <unistd.h>
#endif
static_assert(sizeof(void*)>=8,"National15 v6 requires a 64-bit compiler");
namespace national_memory {
static constexpr std::size_t mib=1024ULL*1024ULL;
#if defined(_WIN32)
typedef BOOL (WINAPI *MemoryQuery)(HANDLE,PPROCESS_MEMORY_COUNTERS,DWORD);
static MemoryQuery resolve_query(){
    HMODULE module=GetModuleHandleA("kernel32.dll");
    MemoryQuery query=module?reinterpret_cast<MemoryQuery>(GetProcAddress(module,"K32GetProcessMemoryInfo")):nullptr;
    if(query)return query;
    // Dynamic resolution keeps the existing build_windows.bat link command usable.
    module=LoadLibraryA("psapi.dll");
    return module?reinterpret_cast<MemoryQuery>(GetProcAddress(module,"GetProcessMemoryInfo")):nullptr;
}
static std::size_t process_bytes(){
    static MemoryQuery query=resolve_query();
    if(!query)return 0;
    PROCESS_MEMORY_COUNTERS_EX data{};data.cb=sizeof(data);
    if(!query(GetCurrentProcess(),reinterpret_cast<PPROCESS_MEMORY_COUNTERS>(&data),sizeof(data)))return 0;
    return std::size_t(data.PrivateUsage);
}
static const char* measurement(){return "windows_private_commit";}
#elif defined(__linux__)
static std::size_t process_bytes(){
    FILE* file=std::fopen("/proc/self/statm","r");
    if(!file)return 0;
    unsigned long long virtual_pages=0,resident_pages=0;
    int count=std::fscanf(file,"%llu %llu",&virtual_pages,&resident_pages);std::fclose(file);
    long page_size=sysconf(_SC_PAGESIZE);
    return count==2&&page_size>0?std::size_t(resident_pages)*std::size_t(page_size):0;
}
static const char* measurement(){return "linux_resident";}
#else
static std::size_t process_bytes(){return 0;}
static const char* measurement(){return "accounting_only";}
#endif
}

namespace ob {
inline double utility(int total,int boxes){return (total>0?0.97:total<0?-0.97:0)+0.03*double(total)/boxes;}
struct TreeEdge {int move=-1,child=-1,n=0;float prior=0;double sum=0;bool twin_seeded=false;};
struct TreeNode {U64 state=0;int diff=0;bool expanded=false,solved=false,exact_proven=false;double value=0;int visits=0;std::vector<TreeEdge>edges;};
struct SearchStats {U64 simulations=0,exact_nodes=0,neural_evals=0,rollouts=0,quota_calls=0,nn_guard_stops=0;
    double root_exact_budget_s=0,root_exact_s=0,mcts_budget_s=0,mcts_s=0;
    RolloutHandoutStats rollout_control;
    double quota_s=0,nn_s=0;int danger_zero_before=0,danger_zero_after=0;
    U64 root_cover_calls=0;double root_cover_s=0;
    int root_cover_candidates=0,root_cover_underfilled=0;
    U64 oracle_checks=0,oracle_gate_rejects=0,oracle_calls=0,oracle_cache_hits=0;
    U64 oracle_expand_hits=0,oracle_rollout_hits=0;double oracle_s=0;
    U64 frontier_exact_nodes=0,frontier_tt_hits=0;int frontier_probes=0,frontier_solved=0,frontier_refuted=0,frontier_candidates=0;
    double frontier_s=0;int nodes=0,recycles=0,peak_nodes=0;U64 created_nodes=0;
    U64 nn_cache_lookups=0,nn_cache_hits=0,nn_cache_writes=0,nn_cache_evictions=0;
    U64 twin_proof_seeds=0,twin_proof_checks=0,twin_class_builds=0,twin_class_hits=0;
    double twin_proof_s=0;int inherited_visits=0,inherited_edges=0,tree_nodes_before=0;
    bool proven=false,margin_exact=false,exact_move_proven=false;double elapsed=0,value=0;std::string method;};
struct NeuralPredictionCache {
    // Independent cache, 2-way set associative, full exact keys. Inspired by
    // KataGo's separate NNEvaluator/NNCacheTable lifecycle, NOT a code port.
    // Holds Policy+Value; NEVER contains visits, Q, proof or subtree statistics.
    // Same input/weights -> same result. No D4/Twin NN inference sharing.
    // Current predict() always uses toMove=0; include the argument anyway to
    // prevent accidentally reusing a different NN input if that changes later.
    struct Slot {
        U64 state=0;
        int diff=0, to_move=0;
        Prediction prediction{};
        uint32_t last=0;
        bool valid=false;
    };
    std::vector<Slot> slots;
    const Network *model=nullptr;
    uint64_t model_epoch=~uint64_t(0);
    U64 requests=0,hits=0,writes=0,collisions=0;
    size_t capacity=8192;
    uint32_t tick=0;

    void configure(size_t requested){
        if(requested==0){std::vector<Slot>().swap(slots);tick=0;return;}
        if(requested<16||requested>4194304)
            throw std::invalid_argument("bad NN cache capacity");
        size_t n=16;
        while(n<requested)n<<=1;
        slots.assign(n,Slot{});
        tick=0;
    }
    void bind(const Network *p){
        uint64_t epoch=p?p->model_epoch:0;
        if(p!=model||model_epoch!=epoch){
            model=p;model_epoch=epoch;
            for(auto &s:slots)s.valid=false;
            tick=0;
        }
    }
    size_t bucket(U64 state,int diff,int to_move)const{
        U64 h=Exact::hash(state);
        h^=Exact::hash(U64(uint32_t(diff+64))*0x9e3779b97f4a7c15ULL);
        h^=Exact::hash(U64(uint32_t(to_move+7))*0xbf58476d1ce4e5b9ULL);
        return size_t(h)&((slots.size()/2)-1);
    }
    bool lookup(U64 state,int diff,Prediction &out,int to_move=0){
        ++requests;
        if(slots.empty())return false;
        size_t off=bucket(state,diff,to_move)*2;
        for(size_t k=0;k<2;k++){
            Slot &s=slots[off+k];
            if(s.valid&&s.state==state&&s.diff==diff&&s.to_move==to_move){
                s.last=++tick;out=s.prediction;++hits;return true;
            }
        }
        return false;
    }
    void insert(U64 state,int diff,const Prediction &value,int to_move=0){
        if(slots.empty())return;
        size_t off=bucket(state,diff,to_move)*2;
        size_t target=off;
        for(size_t k=0;k<2;k++){
            const Slot &s=slots[off+k];
            if(s.valid&&s.state==state&&s.diff==diff&&s.to_move==to_move){target=off+k;break;}
            if(!s.valid){target=off+k;break;}
            if(k==1){
                // Compare ages with subtraction, robust across uint32_t wrap.
                uint32_t age0=tick-slots[off].last,age1=tick-slots[off+1].last;
                target=off+(age1>age0?1:0);
            }
        }
        Slot &s=slots[target];
        if(s.valid&&(s.state!=state||s.diff!=diff||s.to_move!=to_move))++collisions;
        s.state=state;s.diff=diff;s.to_move=to_move;
        s.prediction=value;s.valid=true;s.last=++tick;++writes;
    }
    size_t bytes()const{return slots.capacity()*sizeof(Slot);}
};
struct NeuralBudgetStop {};
struct Search {
    // Cover low-prior root alternatives before ordinary PUCT, within its deadline.
    static constexpr int ROOT_COVER_K=6,ROOT_COVER_MIN_VISITS=4;
    static constexpr double ROOT_COVER_FRACTION=.60;
    // Cold estimate is conservative and is refined by a persistent observed maximum.
    // Native inference is synchronous; this admission check cannot interrupt a call.
    double nn_call_max_s=0;
    double neural_estimate_s()const{
        double observed=std::max(nn_call_max_s,net?net->inference_max_s:0.0);
        if(observed>0)return std::max(.003,observed);
        return net&&net->simd_enabled?.050:.14;
    }
    double neural_reserve_s()const{return neural_estimate_s()*1.75+.035;}
    bool neural_enabled(U64 s)const{return use_network&&net&&net->ready&&pop(s)>=neural_min_ply;}
    const Board&b;Exact exact;Network*net=nullptr;RNG rng;std::vector<TreeNode>tree;
    std::unordered_map<U64,int>index;int root=-1;size_t max_nodes=500000;bool recycle_during_move=true;
    bool retain_game_tree=false;
    size_t edge_capacity_bytes=0,memory_last_node_count=0;
    size_t memory_budget_bytes=4096ULL*national_memory::mib;
    size_t memory_soft_bytes=3584ULL*national_memory::mib,memory_hard_bytes=3891ULL*national_memory::mib;
    size_t memory_auxiliary_reserve=128ULL*national_memory::mib;
    size_t memory_process_bytes=0,memory_estimated_bytes=0,memory_peak_bytes=0;
    U64 memory_tree_generation=0,memory_samples=0,memory_reclaims=0,memory_pruned_nodes=0,memory_frontier_reclaims=0,memory_oom_events=0;
    double memory_next_check=0,memory_next_reclaim=0;
    bool memory_force_reclaim=false,memory_blocked=false;
    // Phase 6: observed-move-driven re-rooting. These counters are intentionally
    // separate from per-choose SearchStats so they survive resets and prove
    // that the per-move mechanism actually ran.
    struct RootLifecycleStats {
        U64 switches=0,direct_hits=0,transposition_hits=0,misses=0;
        U64 swept_nodes=0,retained_nodes=0,miss_discarded=0;
        U64 exact_drops=0,invalid_transitions=0;
        U64 first_step_hits=0,second_step_hits=0,two_ply_verified=0,
            path_fallbacks=0,sweep_skips=0,sweeps=0;
    } lifecycle;
    bool eager_actual_reroot=true;
    // Independent A/B controls; NOT defaults for the release build.
    bool eager_sweep_each_move=true;
    bool two_stage_sync=true,adaptive_sweep=true;
    bool pending_own=false;U64 pending_after_state=0;int pending_after_diff=0;
    bool eager_preserve_unreachable_on_miss=false;
    bool real_state_known=false;
    U64 real_state=0;
    int real_diff=0;
    // 独立缓存不会随 MCTS 树清理；Twin 缓存只依赖父节点编号，压缩后清空。
    NeuralPredictionCache nn_predictions;bool detached_nn_cache_enabled=true,twin_proof_enabled=true;
    struct TwinKeys {std::array<unsigned short,60> key{};bool any=false;};
    std::unordered_map<int,TwinKeys> twin_parent_keys;
    double deadline=0,cpuct=1.5;int leaf_exact=12,neural_min_ply=20,root_sym=0;bool use_network=true,canonical_tree=false,merge_symmetry=false,collapse_forced=false;SearchStats stats;
    double (*expert_rollout)(const Board&,U64,int,double)=nullptr;
    double root_prior_mix=0,root_floor_seconds=0,rollout_sacrifice=0;
    bool rollout_control=false;
    int root_danger_floor=0;
    // 缓存仅保存当前行动方视角的未来净格数，和历史比分无关。
    // 完整棋盘key核对；碰撞只覆盖缓存，不会产生错误证明。
    struct OracleEntry {U64 key=~0ULL;int8_t value=0;bool proven=false;};
    std::vector<OracleEntry> oracle_cache;
    int mcts_oracle_mode=0;
    int frontier_mode=0; // 0 off, 1 equal-budget Top-K proof, 2 Sequential-Halving proof budget
    bool frontier_refute=false; // S1 default: Frontier Proof/refutation disabled
    bool mcts_theory(U64 s,int &value,bool in_rollout=false){
        if(mcts_oracle_mode==0||(in_rollout&&mcts_oracle_mode<2)||!exact.oracle||b.n!=5)return false;
        ++stats.oracle_checks;
        if(!exact.theory_prefilter(s)){++stats.oracle_gate_rejects;return false;}
        double begin=seconds();
        // 极短剩余预算不启动新识别；不使用Exact对象里上次搜索的deadline。
        if(deadline-begin<.0005)return false;
        if(oracle_cache.empty())oracle_cache.resize(1<<16);
        OracleEntry &entry=oracle_cache[Exact::hash(s)&((1<<16)-1)];
        bool ok=false;
        if(entry.key==s){++stats.oracle_cache_hits;ok=entry.proven;value=entry.value;}
        else{
            ++stats.oracle_calls;
            ok=LateExact::theory_value_mask(exact.to_late_mask(s),value,nullptr);
            entry.key=s;entry.proven=ok;entry.value=ok?value:0;
        }
        stats.oracle_s+=seconds()-begin;
        if(ok){if(in_rollout)++stats.oracle_rollout_hits;else ++stats.oracle_expand_hits;}
        return ok;
    }
    explicit Search(const Board&board,int mb=64,U64 seed=1):b(board),exact(board,mb),rng(seed){tree.reserve(10000);}
    U64 statekey(U64 s,int diff)const{return Exact::hash(s)^Exact::hash(U64(diff+32)*0x9e3779b97f4a7c15ULL);}
    U64 nn_cache_hits=0,nn_cache_misses=0,nn_cache_evictions=0;
    void init_nn_cache(size_t count){nn_predictions.capacity=count;nn_predictions.configure(count);}
    Prediction cached_prediction(U64 s,int d){
        if(national_cancelled())throw NeuralBudgetStop{};
        Prediction p;
        if(detached_nn_cache_enabled){
            nn_predictions.bind(net);
            if(nn_predictions.slots.empty())nn_predictions.configure(nn_predictions.capacity);
            ++stats.nn_cache_lookups;
            if(nn_predictions.lookup(s,d,p)){++nn_cache_hits;++stats.nn_cache_hits;return p;}
        }
        if(deadline-seconds()<=neural_reserve_s()){++stats.nn_guard_stops;throw NeuralBudgetStop{};}
        double begin=seconds();p=net->predict(b,s,d);double cost=seconds()-begin;
        stats.nn_s+=cost;++stats.neural_evals;++nn_cache_misses;nn_call_max_s=std::max(nn_call_max_s,cost);
        if(detached_nn_cache_enabled){
            const U64 old_evictions=nn_predictions.collisions;nn_predictions.insert(s,d,p);
            ++stats.nn_cache_writes;const U64 n=nn_predictions.collisions-old_evictions;
            stats.nn_cache_evictions+=n;nn_cache_evictions+=n;
        }
        return p;
    }
    int create(U64 s,int d){
        if(canonical_tree)s=b.canonical(s);
        U64 key=statekey(s,d);auto it=index.find(key);
        if(it!=index.end()&&tree[it->second].state==s&&tree[it->second].diff==d)return it->second;
        int id=tree.size();tree.push_back(TreeNode{});stats.created_nodes++;stats.peak_nodes=std::max(stats.peak_nodes,int(tree.size()));tree[id].state=s;tree[id].diff=d;index[key]=id;return id;
    }
    int actual_move(int e)const{if(root_sym==0)return e;for(int z=0;z<b.E;z++)if(b.sym[root_sym][z]==e)return z;return -1;}
    // 仅保留新根可达的DAG，回收已不可能到达的历史分支。
    void compact(int from){
        if(from<0||from>=int(tree.size()))return;
        std::vector<int> ids{from},remap(tree.size(),-1);remap[from]=0;
        for(size_t i=0;i<ids.size();i++)for(const auto&a:tree[ids[i]].edges)
            if(a.child>=0&&a.child<int(tree.size())&&remap[a.child]<0){remap[a.child]=int(ids.size());ids.push_back(a.child);}
        rebuild_selected(ids,remap,from);
    }
    // Phase 6: Only MCTS nodes and node-ID-indexed side tables are discarded.
    // Exact TT, theoretical oracles, ProofBook (outside Search), and detached NN
    // predictions have independent lifetimes. Do not discard these on tree miss.
    void release_mcts_tree(){
        std::vector<TreeNode>().swap(tree);
        if(eager_actual_reroot){
            std::unordered_map<U64,int>().swap(index);
            decltype(twin_parent_keys)().swap(twin_parent_keys);
        }else{
            index.clear();twin_parent_keys.clear();
            
        }
        root=-1;root_sym=0;edge_capacity_bytes=0;
        ++memory_tree_generation;memory_blocked=false;memory_force_reclaim=false;
        memory_next_check=0;memory_next_reclaim=0;
    }
    void discard_mcts_when_proven(){
        if(retain_game_tree)return;
        if(eager_actual_reroot){
            if(!tree.empty())++lifecycle.exact_drops;
            release_mcts_tree();
        }
    }
    // Return only nodes with a full, verified game-state match. A hash alone
    // is NEVER a legal transposition certificate.
    int strict_tree_lookup(U64 s,int d)const{
        if(canonical_tree)s=b.canonical(s);
        const auto it=index.find(statekey(s,d));
        if(it==index.end()||it->second<0||it->second>=int(tree.size()))return -1;
        int id=it->second;
        return (tree[id].state==s&&tree[id].diff==d)?id:-1;
    }
    // Remember the played action WITHOUT modifying the search tree after JSON
    // selection. No large cleanup is allowed in the output tail.
    void note_own_action(U64 before,int before_diff,int move){
        pending_own=false;
        if(!eager_actual_reroot||!real_state_known||real_state!=before||
           real_diff!=before_diff||move<0||move>=b.E||(before>>move&1ULL))return;
        int gain=b.gain(before,move);
        pending_after_state=before|(1ULL<<move);
        pending_after_diff=gain?before_diff+gain:-before_diff;
        pending_own=true;
    }
    // Move-specific DAG successor lookup: never manufacture visits, Q, NN prior
    // or an unexpanded child. Handles orientation using canonical whole states.
    int child_matching(int parent,U64 next,int nd)const{
        if(parent<0||parent>=int(tree.size()))return -1;
        const TreeNode &p=tree[parent];
        U64 target=canonical_tree?b.canonical(next):next;
        if(pop(next)!=pop(p.state)+1)return -1;
        for(const auto &a:p.edges){
            if(a.child<0||a.child>=int(tree.size())||a.move<0||a.move>=b.E||
               (p.state>>a.move&1ULL))continue;
            int g=b.gain(p.state,a.move),childdiff=g?p.diff+g:-p.diff;
            if(childdiff!=nd)continue;
            U64 childstate=p.state|(1ULL<<a.move);
            if(canonical_tree)childstate=b.canonical(childstate);
            if(childstate!=target)continue;
            const TreeNode &c=tree[a.child];
            if(c.state==target&&c.diff==nd)return a.child;
        }
        return -1;
    }
    // The request is always treated as a REAL decision, not a forced pass.
    // If more than the expected two moves occurred, abandon path inference and
    // only accept an independently strict full-state DAG lookup.
    void synchronize_real_root(U64 s,int d){
        if(!eager_actual_reroot)return;
        if(real_state_known&&s==real_state&&d==real_diff)return;
        bool path_verified=false,has_reply=false;
        U64 intermediate=0;int intermediate_diff=0;
        if(two_stage_sync&&pending_own&&real_state_known&&
           !(real_state&~s)&&!(pending_after_state&~s)){
            U64 added=s&~pending_after_state;
            has_reply=pop(added)==1;
            if(added==0 || has_reply){
                int expected=pending_after_diff;
                if(has_reply){int e=first(added),g=b.gain(pending_after_state,e);
                    expected=g?pending_after_diff+g:-pending_after_diff;}
                if(expected==d){path_verified=true;intermediate=pending_after_state;
                    intermediate_diff=pending_after_diff;++lifecycle.two_ply_verified;}
            }
        }else if(!two_stage_sync&&real_state_known){
            // Legacy diagnostic count: one-step-only interpretation (A/B).
            U64 added=s&~real_state;
            bool one_move=!(real_state&~s)&&pop(added)==1;
            if(one_move){int e=first(added),g=b.gain(real_state,e);
                int expected=g?real_diff+g:-real_diff;
                if(expected!=d)++lifecycle.invalid_transitions;
            }else if(s!=real_state)++lifecycle.invalid_transitions;
        }
        if(two_stage_sync&&pending_own&&!path_verified)++lifecycle.path_fallbacks;
        pending_own=false;
        // State progression is already validated by the external game board.
        // Never interpret a legal two-step advance as an illegal one-step move.
        real_state=s;real_diff=d;real_state_known=true;
        ++lifecycle.switches;
        int found=-1,mid=-1;
        if(two_stage_sync&&path_verified){
            // First honor the ACTUAL own successor before opponent response.
            mid=child_matching(root,intermediate,intermediate_diff);
            if(mid<0)mid=strict_tree_lookup(intermediate,intermediate_diff);
            if(mid>=0)++lifecycle.first_step_hits;
            if(!has_reply){found=mid;}
            else if(mid>=0){
                found=child_matching(mid,s,d);
                if(found>=0)++lifecycle.second_step_hits;
            }
        }else if(root>=0&&root<int(tree.size())&&
                 pop(s)==pop(tree[root].state)+1){
            found=child_matching(root,s,d);
        }
        if(found>=0)++lifecycle.direct_hits;
        else{
            found=strict_tree_lookup(s,d);
            if(found>=0)++lifecycle.transposition_hits;
        }
        if(found<0){
            ++lifecycle.misses;
            if(retain_game_tree){root=-1;++lifecycle.sweep_skips;return;}
            if(eager_preserve_unreachable_on_miss&&tree.size()<max_nodes*3/4){
                root=-1;return;
            }
            lifecycle.miss_discarded+=tree.size();
            release_mcts_tree();
            return;
        }
        root=found;
        if(retain_game_tree){++lifecycle.sweep_skips;return;}
        bool sweep=eager_sweep_each_move;
        if(sweep&&adaptive_sweep){
            // No full graph walk just to estimate the reclaimable fraction.
            // Keep useful orphan transpositions while the DAG is small, sweep
            // when memory pressure grows or periodically at meaningful size.
            sweep=tree.size()>=max_nodes*3/5 ||
                  (tree.size()>=3072&&(lifecycle.switches%4)==0);
            if(!sweep)++lifecycle.sweep_skips;
        }
        if(!sweep){
            if(tree.size()>=max_nodes*3/4){
                size_t before=tree.size();compact(found);
                lifecycle.swept_nodes+=before-tree.size();++lifecycle.sweeps;
            }
            return;
        }
        size_t before=tree.size();
        compact(found);
        lifecycle.swept_nodes+=before-tree.size();
        lifecycle.retained_nodes+=tree.size();++lifecycle.sweeps;
    }
    void reset_observed_history(){
        release_mcts_tree();real_state_known=false;pending_own=false;
    }
    // 树在一次对局内复用；满额边界必须回收，不能永远停在size==max_nodes。
    void setroot(U64 s,int d){
        root=create(s,d);
        if(retain_game_tree){manage_tree_memory();return;}
        if(tree.size()>=max_nodes*3/4)compact(root);
        if(tree.size()>=max_nodes)recycle_root_frontier();
    }
    int rollout_move(U64 s){
        int caps[60],safe[60],other[60],nc=0,ns=0,no=0;
        U64 f=b.full^s;
        while(f){int e=first(f);f&=f-1;if(b.gain(s,e))caps[nc++]=e;else if(b.safe(s,e))safe[ns++]=e;else other[no++]=e;}
        // rollout是估计策略，不把贪吃当成精确剪枝。小概率探索让格。
        if(nc&&rng.pick(12)!=0)return caps[rng.pick(nc)];
        if(ns){
            if(no&&rollout_sacrifice>0&&rng.unit()<rollout_sacrifice)return other[rng.pick(no)];
            return safe[rng.pick(ns)];
        }
        if(nc)return caps[rng.pick(nc)];
        return no?other[rng.pick(no)]:-1;
    }
    double rollout(U64 s,int diff){
        stats.rollouts++;
        int sign=1,d=diff;
        while(s!=b.full){
            int v;if(exact.end.eval(b,s,v))return sign*utility(d+v,b.B);
            if(rollout_control&&rollout_handout_tail_value(b,s,v,&stats.rollout_control))return sign*utility(d+v,b.B);
            if(mcts_theory(s,v,true))return sign*utility(d+v,b.B);
            int e=rollout_move(s);if(e<0)break;int g=b.gain(s,e);s|=1ULL<<e;
            if(g)d+=g;else{d=-d;sign=-sign;}
            int rem=b.remaining(s);if(std::abs(d)>rem)return sign*utility(d,b.B);
        }return sign*utility(d,b.B);
    }
    double expand(int id){
        U64 s=tree[id].state;int d=tree[id].diff,rem=b.remaining(s);int v=0;
        if(s==b.full||std::abs(d)>rem){tree[id].solved=true;tree[id].exact_proven=(s==b.full);tree[id].value=utility(d,b.B);return tree[id].value;}
        if(exact.oracle&&exact.end.eval(b,s,v)){tree[id].solved=true;tree[id].exact_proven=true;tree[id].value=utility(d+v,b.B);return tree[id].value;}
        if(id!=root&&mcts_theory(s,v)){
            tree[id].solved=true;tree[id].exact_proven=true;tree[id].value=utility(d+v,b.B);return tree[id].value;
        }
        if(b.E-pop(s)<=leaf_exact&&deadline-seconds()>.003){
            auto er=exact.solve(s,std::min(.008,(deadline-seconds())*.1),5000);stats.exact_nodes+=er.nodes;
            if(er.complete){tree[id].solved=true;tree[id].exact_proven=er.margin_exact&&er.exact_move_proven;tree[id].value=utility(d+er.value,b.B);return tree[id].value;}
        }
        // 与精确搜索同一强制吃子归约，减少内部树重复评估确定的连续动作。
        if(collapse_forced&&exact.chains){
            int forced=b.forced_capture(s);
            if(forced>=0){
                size_t before=tree[id].edges.capacity();TreeEdge a;a.move=forced;a.prior=1;
                tree[id].edges.push_back(a);edge_capacity_bytes+=(tree[id].edges.capacity()-before)*sizeof(TreeEdge);
                tree[id].expanded=true;return visit(id);
            }
        }
        Prediction p;bool nn=neural_enabled(s);
        if(nn)p=cached_prediction(s,d);
        size_t old_capacity=tree[id].edges.capacity();
        tree[id].edges.reserve(pop(b.full^s));
        edge_capacity_bytes+=(tree[id].edges.capacity()-old_capacity)*sizeof(TreeEdge);
        double sum=0;U64 f=b.full^s;std::vector<std::pair<U64,int>>successors;
        while(f){int e=first(f);f&=f-1;TreeEdge a;a.move=e;
            a.prior=nn?std::max(1e-5f,p.policy[e]):b.gain(s,e)?4.f:b.safe(s,e)?2.f:.2f;
            sum+=a.prior;
            // 仅合并走后规范化棋盘与行动方分差都相同的严格等价动作。
            if(merge_symmetry){
                int g=b.gain(s,e),nd=g?d+g:-d;std::pair<U64,int>key{b.canonical(s|(1ULL<<e)),nd};
                int match=-1;for(int j=0;j<int(successors.size());j++)if(successors[j]==key){match=j;break;}
                if(match>=0){tree[id].edges[match].prior+=a.prior;continue;}
                successors.push_back(key);
            }
            tree[id].edges.push_back(a);
        }
        for(auto&a:tree[id].edges)a.prior/=sum;
        tree[id].expanded=true;
        if(nn)tree[id].value=.97*p.win+.03*std::clamp((d+p.margin*b.B)/b.B,-1.f,1.f);
        else if(expert_rollout){stats.rollouts++;tree[id].value=expert_rollout(b,s,d,deadline);}
        else{double z=0;for(int k=0;k<4;k++)z+=rollout(s,d);tree[id].value=z/4;}
        return tree[id].value;
    }
    // 只在严格残余图 Twin 轨道内传递精确价值，不移植 NN、Q 或访问数。
    void twin_seed_exact_siblings(int parent_id,int source_idx,int source_child){
#if FUSE_TWIN_ORBITS
        if(national_cancelled()||!twin_proof_enabled||!tree[source_child].exact_proven)return;
        const U64 state=tree[parent_id].state;
        const int edge=tree[parent_id].edges[source_idx].move;
        const int gain=b.gain(state,edge),diff=tree[source_child].diff;
        const double value=tree[source_child].value,begin=seconds();
        auto it=twin_parent_keys.find(parent_id);
        if(it==twin_parent_keys.end()){
            Board::TwinOrbitInfo orbit{};b.twin_orbits(state,orbit);
            TwinKeys keys;keys.any=orbit.any;++stats.twin_class_builds;
            if(keys.any)for(const auto &a:tree[parent_id].edges)
                keys.key[a.move]=b.twin_move_key(orbit,a.move);
            it=twin_parent_keys.emplace(parent_id,keys).first;
        }else ++stats.twin_class_hits;
        if(it->second.any){
            const auto keys=it->second.key;const int n=int(tree[parent_id].edges.size());
            for(int j=0;j<n;j++){
                if(national_cancelled())break;
                if(j==source_idx)continue;
                const int e=tree[parent_id].edges[j].move;
                if(keys[e]!=keys[edge])continue;
                ++stats.twin_proof_checks;
                const int g=b.gain(state,e),nd=g?tree[parent_id].diff+g:-tree[parent_id].diff;
                if(g!=gain||nd!=diff)continue;
                int child=tree[parent_id].edges[j].child;
                if(child<0){
                    if(tree.size()>=max_nodes-64)break;
                    child=create(state|(1ULL<<e),nd);tree[parent_id].edges[j].child=child;
                }
                if(tree[child].exact_proven)continue;
                tree[child].solved=true;tree[child].exact_proven=true;tree[child].value=value;
                ++stats.twin_proof_seeds;
            }
        }
        stats.twin_proof_s+=seconds()-begin;
#else
        (void)parent_id;(void)source_idx;(void)source_child;
#endif
    }
    double visit(int id,int forced_choice=-1){
        if(national_cancelled())throw NeuralBudgetStop{};
        if(tree[id].solved)return tree[id].value;
        if(!tree[id].expanded)return expand(id);
        if(seconds()>=deadline)return tree[id].value;
        int choice=-1;double best=-1e50;
        for(int j=0;j<int(tree[id].edges.size());j++){
            auto&a=tree[id].edges[j];double q=a.n?a.sum/a.n:tree[id].value-.1;
            double score=q+cpuct*a.prior*std::sqrt(double(tree[id].visits+1))/(a.n+1);
            if(score>best){best=score;choice=j;}
        }
        if(id==root&&forced_choice>=0&&forced_choice<int(tree[id].edges.size()))choice=forced_choice;
        if(choice<0)return tree[id].value;
        int e=tree[id].edges[choice].move,g=b.gain(tree[id].state,e),ch=tree[id].edges[choice].child;
        if(ch<0){U64 s=tree[id].state|(1ULL<<e);int d=g?tree[id].diff+g:-tree[id].diff;
            ch=create(s,d);tree[id].edges[choice].child=ch;
        }
        double v=visit(ch);if(!g)v=-v;
        if(twin_proof_enabled&&tree[ch].exact_proven&&!tree[id].edges[choice].twin_seeded){
            tree[id].edges[choice].twin_seeded=true;twin_seed_exact_siblings(id,choice,ch);
        }
        auto&a=tree[id].edges[choice];a.n++;a.sum+=v;tree[id].visits++;
        // 已证明获胜分支可直接采用；全部子节点已解时再求精确极大值。
        bool all=true,all_exact=true,win=false;double solvedbest=-2;
        for(auto&z:tree[id].edges){
            if(z.child<0||!tree[z.child].solved){all=false;all_exact=false;continue;}
            if(!tree[z.child].exact_proven)all_exact=false;
            double u=tree[z.child].value;if(!b.gain(tree[id].state,z.move))u=-u;
            solvedbest=std::max(solvedbest,u);if(u>.9)win=true;
        }
        if(all||win){tree[id].solved=true;tree[id].exact_proven=all&&all_exact;tree[id].value=solvedbest;}
        return v;
    }
    struct FrontierCandidate{int id=-1,parent=-1,incoming=0,left=0;double rank=0;};
    void refresh_solved_chain(int id,const std::vector<int>&parent){
        int u=id;
        for(int it=0;it<64&&u>=0;it++){
            int p=parent[u];if(p<0||p>=int(tree.size()))break;
            if(tree[p].solved){u=p;continue;}
            bool all=tree[p].expanded&&!tree[p].edges.empty(),win=false;double best=-2;
            for(auto &z:tree[p].edges){
                if(z.child<0||!tree[z.child].solved){all=false;continue;}
                double v=tree[z.child].value;if(!b.gain(tree[p].state,z.move))v=-v;
                best=std::max(best,v);if(v>.9)win=true;
            }
            if(all||win){
                bool all_exact=all;
                if(all_exact)for(const auto &z:tree[p].edges)
                    if(z.child<0||!tree[z.child].exact_proven){all_exact=false;break;}
                tree[p].solved=true;tree[p].exact_proven=all_exact;tree[p].value=best;u=p;
            }
            else break;
        }
    }
    bool apply_frontier_result(int id,const ExactResult &er,const std::vector<int>&parent){
        if(id<0||id>=int(tree.size())||tree[id].solved)return false;
        bool solved=false;
        if(er.complete){
            tree[id].solved=true;tree[id].exact_proven=er.margin_exact&&er.exact_move_proven;
            tree[id].value=utility(tree[id].diff+er.value,b.B);
            solved=true;++stats.frontier_solved;
        }else if(frontier_refute&&er.outcome_proven){
            // 5x5 has 25 boxes, hence no draw. A completed fail-low of the
            // root win-threshold is a rigorous loss proof even if the exact
            // losing margin was not finished.
            tree[id].solved=true;
            tree[id].exact_proven=false;tree[id].value=utility(er.outcome>0?1:-1,b.B);
            solved=true;
            if(er.outcome<0)++stats.frontier_refuted;
            else ++stats.frontier_solved;
        }
        if(solved)refresh_solved_chain(id,parent);
        return solved;
    }
    std::vector<FrontierCandidate> collect_frontier_candidates(){
        std::vector<int>incoming(tree.size(),0),parent(tree.size(),-1),bestn(tree.size(),-1);
        for(int u=0;u<int(tree.size());u++)if(tree[u].expanded){
            for(auto &e:tree[u].edges)if(e.child>=0&&e.child<int(tree.size())){
                incoming[e.child]+=e.n;
                if(e.n>bestn[e.child]){bestn[e.child]=e.n;parent[e.child]=u;}
            }
        }
        std::vector<FrontierCandidate>v;v.reserve(64);
        for(int id=0;id<int(tree.size());id++){
            if(id==root||tree[id].solved)continue;
            int left=b.E-pop(tree[id].state);
            if(left<26||left>40)continue;
            int inc=incoming[id];if(inc<=0)continue;
            // Search importance first, then exact tractability (deeper states).
            double rank=std::log1p(double(inc))*100.0+(40-left)*7.0+(tree[id].expanded?4.0:0.0);
            v.push_back({id,parent[id],inc,left,rank});
        }
        std::sort(v.begin(),v.end(),[](const FrontierCandidate&a,const FrontierCandidate&b){
            if(a.rank!=b.rank)return a.rank>b.rank;
            return a.id<b.id;
        });
        if(v.size()>8)v.resize(8);
        return v;
    }
    void run_frontier_proofs(){
        if(frontier_mode<=0||root<0||root>=int(tree.size())||tree[root].solved)return;
        int root_left=b.E-pop(tree[root].state);
        if(root_left<36||root_left>48)return;
        double begin=seconds(),remain=deadline-begin;
        if(remain<.070)return;
        auto cand=collect_frontier_candidates();stats.frontier_candidates=cand.size();
        if(cand.empty())return;
        std::vector<int>parent(tree.size(),-1),bestn(tree.size(),-1);
        for(int u=0;u<int(tree.size());u++)if(tree[u].expanded)for(auto&e:tree[u].edges)if(e.child>=0&&e.child<int(tree.size())&&e.n>bestn[e.child]){bestn[e.child]=e.n;parent[e.child]=u;}
        // At most ~16% of a full 930ms move. Keep a substantial MCTS tail.
        double total=std::min(.150,std::max(.035,remain*.22));
        total=std::min(total,std::max(0.0,remain-.080));
        if(total<=.010)return;
        auto one=[&](int id,double sec){
            if(id<0||tree[id].solved||sec<=.001||seconds()+.002>=deadline)return;
            sec=std::min(sec,std::max(0.0,deadline-seconds()-.075));if(sec<=.001)return;
            ++stats.frontier_probes;double st=seconds();
            auto er=exact.decide(tree[id].state,tree[id].diff,sec);
            stats.frontier_s+=seconds()-st;stats.frontier_exact_nodes+=er.nodes;stats.frontier_tt_hits+=er.hits;stats.exact_nodes+=er.nodes;
            apply_frontier_result(id,er,parent);
        };
        if(frontier_mode==1){
            double each=total/double(cand.size());
            for(auto &c:cand)one(c.id,each);
        }else{
            // Sequential Halving is used only to allocate Exact probe budget.
            // It never replaces root PUCT/MCTS action selection.
            std::vector<FrontierCandidate>alive=cand;double spent=0;int round=0;
            while(!alive.empty()&&spent<total-.002){
                double frac=(round==0?.18:round==1?.24:round==2?.28:.30);
                double round_budget=std::min(total-spent,total*frac);
                double each=round_budget/std::max<size_t>(1,alive.size());
                for(auto &c:alive)one(c.id,each);
                spent+=round_budget;
                if(alive.size()<=1)break;
                // Keep unsolved candidates with greatest game-tree importance and
                // most advanced Exact root interval. Proven nodes need no more budget.
                std::vector<std::pair<double,FrontierCandidate>>scored;
                for(auto &c:alive)if(!tree[c.id].solved){
                    int lo=-100,hi=100;bool ok=exact.peek_bounds(tree[c.id].state,lo,hi);
                    int width=ok?hi-lo:200;
                    double q=c.rank-(ok?double(width)*4.0:40.0);
                    scored.push_back({q,c});
                }
                if(scored.empty())break;
                std::sort(scored.begin(),scored.end(),[](auto&a,auto&b){return a.first>b.first;});
                size_t keep=std::max<size_t>(1,(scored.size()+1)/2);alive.clear();
                for(size_t i=0;i<keep;i++)alive.push_back(scored[i].second);
                round++;
            }
        }
        stats.frontier_s=seconds()-begin;
    }


    // v6: account for reserved buffers, not just live node count.
    size_t accounted_memory_bytes()const{
        size_t total=memory_auxiliary_reserve+tree.capacity()*sizeof(TreeNode)+edge_capacity_bytes+tree.size()*2*sizeof(void*);
        total+=index.bucket_count()*sizeof(void*)+index.size()*(sizeof(std::pair<const U64,int>)+3*sizeof(void*));
        total+=twin_parent_keys.bucket_count()*sizeof(void*)+twin_parent_keys.size()*(sizeof(std::pair<const int,TwinKeys>)+3*sizeof(void*));
        total+=nn_predictions.bytes()+exact.tt.capacity()*sizeof(Entry)+oracle_cache.capacity()*sizeof(OracleEntry);
#if TYPEB_TWIN_CACHE && FUSE_TWIN_ORBITS
        total+=exact.twin_cache.capacity()*sizeof(Exact::TwinCacheEntry);
#endif
        return total;
    }
    size_t sample_memory(){
        ++memory_samples;memory_last_node_count=tree.size();memory_process_bytes=national_memory::process_bytes();
        memory_estimated_bytes=accounted_memory_bytes();
        memory_peak_bytes=std::max(memory_peak_bytes,std::max(memory_process_bytes,memory_estimated_bytes));
        return std::max(memory_process_bytes,memory_estimated_bytes);
    }
    // ids/remap are computed at an outer simulation boundary. Edge buffers are moved.
    void rebuild_selected(const std::vector<int>&ids,const std::vector<int>&remap,int old_root){
        if(ids.empty()||old_root<0||old_root>=int(remap.size())||remap[old_root]<0)return;
        // All allocations happen before moving any node, so allocation failure leaves the old graph intact.
        std::unordered_map<U64,int> rebuilt;rebuilt.reserve(std::max<size_t>(16,ids.size()));
        for(size_t i=0;i<ids.size();i++)rebuilt[statekey(tree[ids[i]].state,tree[ids[i]].diff)]=int(i);
        std::vector<TreeNode> kept;
        size_t slack=std::min<size_t>(8192,std::max<size_t>(512,ids.size()/4));
        kept.reserve(retain_game_tree?max_nodes+64:std::min(max_nodes+64,ids.size()+slack));
        size_t edge_bytes=0;
        for(int id:ids){
            kept.push_back(std::move(tree[id]));
            for(auto&a:kept.back().edges){
                a.child=a.child>=0&&a.child<int(remap.size())?remap[a.child]:-1;
                if(a.child<0)a.twin_seeded=false;
            }
            edge_bytes+=kept.back().edges.capacity()*sizeof(TreeEdge);
        }
        tree.swap(kept);std::vector<TreeNode>().swap(kept);
        edge_capacity_bytes=edge_bytes;root=remap[old_root];twin_parent_keys.clear();
        index.swap(rebuilt);
        ++memory_tree_generation;++stats.recycles;
    }
    size_t prune_incompatible_states(){
        if(root<0||root>=int(tree.size()))return 0;
        if(canonical_tree)return 0; // Containment pruning needs a fixed board orientation.
        const U64 required=tree[root].state;
        const size_t before=tree.size();
        std::vector<int> ids;ids.reserve(before);
        std::vector<int> remap(before,-1);
        for(size_t i=0;i<before;i++)if((tree[i].state&required)==required){
            remap[i]=int(ids.size());ids.push_back(int(i));
        }
        if(ids.size()==before)return 0;
        rebuild_selected(ids,remap,root);
        size_t dropped=before-tree.size();memory_pruned_nodes+=dropped;
        lifecycle.swept_nodes+=dropped;++lifecycle.sweeps;
        return dropped;
    }
    // Retained nodes with compatible full states remain available for future transpositions.
    // Sample once per second or per 4096 new nodes; ordinary root changes never trigger a sweep.
    void manage_tree_memory(bool force=false){
        if(!retain_game_tree||root<0||root>=int(tree.size())||national_cancelled())return;
        double now=seconds();bool full=tree.size()>=max_nodes-64;
        bool fast_growth=tree.size()>=memory_last_node_count+4096;
        if(!force&&!full&&!memory_force_reclaim&&!fast_growth&&now<memory_next_check)return;
        memory_next_check=now+1.0;
        size_t used=sample_memory();
        if(used<memory_hard_bytes)memory_blocked=false;
        if(!full&&!memory_force_reclaim&&used<memory_soft_bytes)return;
        if(!full&&!memory_force_reclaim&&used<memory_hard_bytes&&now<memory_next_reclaim)return;
        ++memory_reclaims;
        try{
            prune_incompatible_states();used=sample_memory();
            if(tree.size()>=max_nodes-64||used>=memory_hard_bytes||memory_force_reclaim){
                size_t before=tree.size();compact(root);
                lifecycle.swept_nodes+=before-tree.size();++lifecycle.sweeps;
                used=sample_memory();
            }
            if(tree.size()>=max_nodes-64||used>=memory_hard_bytes||memory_force_reclaim){
                recycle_root_frontier();++memory_frontier_reclaims;used=sample_memory();
            }
        }catch(const std::bad_alloc&){
            ++memory_oom_events;
            try{recycle_root_frontier();++memory_frontier_reclaims;used=sample_memory();}
            catch(const std::bad_alloc&){memory_blocked=true;memory_force_reclaim=true;return;}
        }
        memory_force_reclaim=false;memory_blocked=used>=memory_hard_bytes;
        memory_next_reclaim=seconds()+5.0;
    }

    // Run only at an outer simulation boundary: visit() can hold vector references.
    // Preserve root and every immediate successor, including proven outcomes and
    // per-edge n/sum/prior. Deeper pointers are detached, not their edge statistics.
    void recycle_root_frontier(){
        if(root<0||root>=int(tree.size()))return;
        std::vector<int> ids{root},remap(tree.size(),-1);remap[root]=0;
        for(const auto&a:tree[root].edges)if(a.child>=0&&a.child<int(tree.size())&&remap[a.child]<0){
            remap[a.child]=int(ids.size());ids.push_back(a.child);
        }
        // Preserve root and immediate successors with all edge statistics/proofs.
        rebuild_selected(ids,remap,root);
    }
    bool prepare_tree_visit(){
        if(national_cancelled())return false;
        if(root<0||root>=int(tree.size())||tree[root].solved||seconds()>=deadline)return false;
        // 1-second Botzone fix: full KataGomo CPU inference is non-preemptible.
        // Starting a new leaf prediction in the final ~1-2 inference intervals
        // can overshoot the wall deadline even if the outer loop checks time.
        // Leave time to finish a visit, serialize JSON, and flush stdout.
        if(neural_enabled(tree[root].state)){
            const double reserve=neural_reserve_s();
            if(deadline-seconds()<=reserve){
                stats.nn_guard_stops++;
                return false;
            }
        }
        // A visit follows one path; every new child adds an edge. Board::E<=60,
        // including collapsed forced captures, hence 64 spare slots suffice.
        if(max_nodes<=128)return false;
        if(retain_game_tree){
            manage_tree_memory();
            return !memory_blocked&&tree.size()<max_nodes-64&&seconds()<deadline&&!national_cancelled();
        }
        if(tree.size()>=max_nodes-64){
            if(!recycle_during_move)return false;
            if(deadline-seconds()<.050)return false;
            recycle_root_frontier();
        }
        return tree.size()<max_nodes-64&&seconds()<deadline;
    }

    bool guarded_visit(int id,int forced_choice=-1){
        try{visit(id,forced_choice);return true;}
        catch(const NeuralBudgetStop&){return false;}
        catch(const std::bad_alloc&){++memory_oom_events;memory_force_reclaim=true;return false;}
    }
    int legal_fallback(U64 s)const{
        int best=-1,rank=-1;U64 legal=b.full^s;
        while(legal){int e=first(legal);legal&=legal-1;
            int r=b.gain(s,e)?2:b.safe(s,e)?1:0;
            if(r>rank){rank=r;best=e;}
        }return best;
    }
    int choose(U64 s,int diff,double budget,double root_exact_reference=-1,double hard_deadline=-1){
        double start=seconds();deadline=start+std::max(.001,budget);stats=SearchStats{};root=-1;root_sym=0;
        if(hard_deadline>=0)deadline=std::min(deadline,hard_deadline);
        U64 legal=b.full^s;if(!legal)return -1;
        int fallback=legal_fallback(s),ev,em;
        if(seconds()>=deadline){stats.method="clock_fallback";stats.elapsed=seconds()-start;return fallback;}
        if(exact.chains){int forced=b.forced_capture(s);if(forced>=0){root=-1;stats.method="forced_capture";return forced;}}
        if(exact.oracle&&exact.end.eval(b,s,ev,&em)&&em>=0){stats.method="endgame";stats.proven=true;stats.margin_exact=true;stats.exact_move_proven=true;stats.value=utility(diff+ev,b.B);return em;}
        int left=b.E-pop(s),safe=0;for(int e=0;e<b.E;e++)if(!((s>>e)&1)&&b.safe(s,e))safe++;
        if(ob_root_exact_gate(left,safe)&&(left<=22||(left<=38&&safe<=4))){
            double reference=root_exact_reference<0?budget:std::max(0.0,root_exact_reference-(seconds()-start));
            double quota=std::min(std::max(0.0,deadline-seconds()),reference*(left<=16?.85:.30));
            stats.root_exact_budget_s=quota;
            if(quota>.0001){
                double probe_begin=seconds();auto er=exact.decide(s,diff,quota);
                stats.root_exact_s=seconds()-probe_begin;stats.exact_nodes+=er.nodes;
                if(er.complete){stats.proven=true;stats.margin_exact=er.margin_exact;stats.exact_move_proven=er.exact_move_proven;stats.method=er.winning?"win_proof":"exact";stats.value=utility(diff+er.value,b.B);stats.elapsed=seconds()-start;return er.move;}
            }
        }
        if(seconds()>=deadline){stats.method="clock_fallback";stats.elapsed=seconds()-start;return fallback;}
        double mcts_begin=seconds();stats.mcts_budget_s=std::max(0.0,deadline-mcts_begin);
        if(canonical_tree){U64 raw=s;for(int t=1;t<8;t++){U64 z=b.transform(raw,t);if(z<s){s=z;root_sym=t;}}fallback=legal_fallback(s);}
        setroot(s,diff);stats.inherited_visits=tree[root].visits;stats.inherited_edges=tree[root].edges.size();stats.tree_nodes_before=tree.size();stats.peak_nodes=std::max(stats.peak_nodes,int(tree.size()));
        if(!tree[root].expanded&&!tree[root].solved){
            try{expand(root);}
            catch(const NeuralBudgetStop&){
                stats.method="nn_budget_fallback";stats.nodes=tree.size();
                stats.elapsed=seconds()-start;stats.mcts_s=seconds()-mcts_begin;
                return actual_move(fallback);
            }
        }
        // Temporary root mixing also covers roots retained from the previous tree.
        std::vector<float> original_priors;
        if(root_prior_mix>0&&!tree[root].edges.empty()){
            double uniform=1.0/tree[root].edges.size();
            for(auto &a:tree[root].edges){original_priors.push_back(a.prior);a.prior=(1-root_prior_mix)*a.prior+root_prior_mix*uniform;}
        }
        // This phase consumes the existing deadline, never adds time to the move.
        double floor_begin=seconds(),floor_end=floor_begin,total_deadline=deadline;
        if(root_danger_floor>0&&root_floor_seconds>0&&deadline-floor_end>=.100)
            floor_end+=std::min(root_floor_seconds,.10*(deadline-floor_end));
        for(auto &a:tree[root].edges)if(!b.gain(s,a.move)&&!b.safe(s,a.move)&&a.n==0)stats.danger_zero_before++;
        if(floor_end>floor_begin)deadline=floor_end;
        int floor_offset=floor_end>floor_begin&&!tree[root].edges.empty()?rng.pick(tree[root].edges.size()):0;
        while(seconds()<floor_end&&!tree[root].solved&&prepare_tree_visit()){
            int candidate=-1,lowest=root_danger_floor;
            for(int k=0;k<int(tree[root].edges.size());k++){
                int j=(k+floor_offset)%tree[root].edges.size();
                auto &a=tree[root].edges[j];
                if(a.child>=0&&tree[a.child].solved)continue;
                if(!b.gain(s,a.move)&&!b.safe(s,a.move)&&a.n<lowest){candidate=j;lowest=a.n;}
            }
            if(candidate<0)break;
            if(!guarded_visit(root,candidate))break;
            stats.simulations++;stats.quota_calls++;
        }
        deadline=total_deadline;
        // Reused root visits count toward the quota; already proven children need
        // no further visits. Safe and dangerous edges are both eligible.
        if(!tree[root].solved&&!tree[root].edges.empty()){
            const double cover_begin=seconds();
            std::vector<int> choices;
            for(int j=0;j<int(tree[root].edges.size());j++)choices.push_back(j);
            std::stable_sort(choices.begin(),choices.end(),[&](int a,int b){
                return tree[root].edges[a].prior>tree[root].edges[b].prior;
            });
            if(int(choices.size())>ROOT_COVER_K)choices.resize(ROOT_COVER_K);
            stats.root_cover_candidates=int(choices.size());
            const double now=seconds();
            deadline=std::min(total_deadline,now+ROOT_COVER_FRACTION*std::max(0.0,total_deadline-now));
            while(seconds()<deadline&&!tree[root].solved&&prepare_tree_visit()){
                int candidate=-1,lowest=ROOT_COVER_MIN_VISITS;
                for(int j:choices){
                    const auto &edge=tree[root].edges[j];
                    if(edge.child>=0&&tree[edge.child].solved)continue;
                    if(edge.n<lowest){candidate=j;lowest=edge.n;}
                }
                if(candidate<0||!guarded_visit(root,candidate))break;
                ++stats.simulations;++stats.quota_calls;++stats.root_cover_calls;
            }
            deadline=total_deadline;
            for(int j:choices){
                const auto &edge=tree[root].edges[j];
                if(edge.n<ROOT_COVER_MIN_VISITS&&
                   !(edge.child>=0&&tree[edge.child].solved))++stats.root_cover_underfilled;
            }
            stats.root_cover_s=seconds()-cover_begin;
        }
        stats.quota_s=seconds()-floor_begin;
        for(auto &a:tree[root].edges)if(!b.gain(s,a.move)&&!b.safe(s,a.move)&&a.n==0)stats.danger_zero_after++;
        if(frontier_mode>0&&!tree[root].solved){
            // Short ordinary-MCTS warmup builds a meaningful visited frontier.
            double warm_end=std::min(deadline-.080,seconds()+std::min(.055,std::max(.018,budget*.07)));
            while(seconds()<warm_end&&!tree[root].solved&&prepare_tree_visit()){if(!guarded_visit(root))break;stats.simulations++;}
            run_frontier_proofs();
        }
        while(seconds()<deadline&&!tree[root].solved&&prepare_tree_visit()){if(!guarded_visit(root))break;stats.simulations++;}
        int best=-1;double score=-1e50;float best_prior=-1;
        for(auto&a:tree[root].edges){
            double q=a.n?a.sum/a.n:-2,rank=a.n+.01*q;
            if(a.child>=0&&tree[a.child].solved){double u=tree[a.child].value;if(!b.gain(s,a.move))u=-u;
                if(u>.9)rank=1e12+u;else if(u<-.9)rank=-1e10+u;else if(tree[root].solved)rank=1e9+u;
            }
            // With zero simulations, rank is identical for every unsolved edge.
            // Keep proven outcomes first; break zero-visit ties using NN policy.
            if(rank>score||(rank==score&&a.n==0&&a.prior>best_prior)){
                score=rank;best=a.move;best_prior=a.prior;stats.value=q;
            }
        }
        stats.nodes=tree.size();stats.proven=tree[root].solved;stats.margin_exact=tree[root].exact_proven;stats.exact_move_proven=tree[root].exact_proven;stats.elapsed=seconds()-start;stats.mcts_s=seconds()-mcts_begin;
        stats.method=use_network&&net&&net->ready?"neural_mcts":"rollout_mcts";
        if(!original_priors.empty())for(size_t j=0;j<original_priors.size();j++)tree[root].edges[j].prior=original_priors[j];
        return actual_move(best>=0?best:fallback);
    }
};
}

// ===== OracleBox hybrid_v7.hpp =====
// V7的理论/精确搜索前置，未完成时交给OracleBox的网络PUCT。
// 调用方先包含用户原始V7源码，再包含search.hpp。
inline int choose_v7_hybrid(const ::Board&board,int player,ob::Search&search,double budget){
    double begin=ob::seconds();ob::U64 state=0;const auto&g=search.b;
    for(int e=0;e<60;e++)if(board.used>>e&1)state|=1ULL<<g.id(::ex[e],::ey[e]);
    LateExact::set_external_deadline(std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(budget)));
    LateExact::clear_active_cache();search.stats=ob::SearchStats{};search.root=-1;
    int move=forced_theory_action(board,player,true);
    if(move!=NIL){search.stats.method="v7_theory_or_priority";search.stats.elapsed=ob::seconds()-begin;LateExact::clear_external_deadline();return g.id(::ex[move],::ey[move]);}
    ob::U64 nodes=0;
    int left=g.E-ob::pop(state),safe=0;
    for(int e=0;e<g.E;e++)if(!(state>>e&1))safe+=g.safe(state,e);
    if(ob_root_exact_gate(left,safe)&&__builtin_popcountll(board.used)>=28){
        double available=std::max(0.,budget-(ob::seconds()-begin));
        if(available>.1){
            // H：后期根节点正式 Exact 也统一走同一个 search.exact，避免切回第二套通用 DFS。
            auto result=search.exact.decide(state,board.score[player]-board.score[player^1],std::min(.5,available*.60));nodes=result.nodes;
            if(result.complete&&result.move>=0){
                search.stats.method=result.winning?"unified_win_proof":"unified_exact";search.stats.proven=true;search.stats.exact_nodes=nodes;search.stats.elapsed=ob::seconds()-begin;
                search.stats.value=ob::utility(board.score[player]-board.score[player^1]+result.value,25);
                LateExact::clear_external_deadline();return result.move;
            }
        }
    }
    int out=search.choose(state,board.score[player]-board.score[player^1],std::max(.001,budget-(ob::seconds()-begin)));
    search.stats.exact_nodes+=nodes;search.stats.elapsed=ob::seconds()-begin;LateExact::clear_external_deadline();return out;
}


// ===== AdaptiveExact 入口：由 800 局面实测拟合的 1s 调度 =====
static bool ob_pilot_commit=true;
struct AdaptiveExactStats{
    bool eligible=false,attempted=false,solved=false,winning=false,margin_exact=false,pilot=false,committed=false,outcome_refuted=false;
    int used=0,left=0,safe=0,captures=0,complex=0,branching=0,margin=0,move_guaranteed_margin=0;
    bool exact_move_proven=false;
    int root_lo=-100,root_hi=100;
    ob::U64 nodes=0,hits=0;
    double planned=0,elapsed=0,pilot_s=0,commit_s=0;
};

inline double adaptive_exact_budget_seconds(const AdaptiveExactStats &a){
    if(ob_combo_variant>=1){
        if(a.safe<=6)return .100;
        if(a.safe<8||a.safe>15)return 0;
        if(a.left<=34)return .200;
        if(a.left==35)return a.branching<=11?.300:.500;
        if(a.left==36){
            if(a.branching<=9)return .300;
            if(a.branching<=12)return .500;
            if(a.branching==13&&a.safe<=8)return .300;
        }
        if(a.left==37&&(a.branching<=11||(a.branching==12&&a.safe<=8)))return .500;
        return 0;
    }
    // 原 Safe6 高成功率入口保留。
    if(a.safe<=6) return .100;

    // 先处理 safe × left 的高置信区域。left=37,safe<=10 使用500ms，
    // 这是本次败局（safe=9,left=37）的直接回归门槛。
    if(a.left<=35&&a.safe<=12) return .400;
    if(a.left==36&&a.safe<=10) return .400;
    if(a.left==37&&a.safe<=10) return .500;

    // branching_excess 是当前每个未完成格子的 max(0, missing_edges-2) 之和。
    // 结构越接近链/环，精确搜索越容易，用它补充高 safe 但结构简单的局面。
    if(a.branching<=9) return .300;
    if(a.branching==10) return .400;
    if(a.branching==11&&a.left<=37) return .500;
    if(a.branching==12&&a.left<=35) return .500;
    if(a.branching==12&&a.left==36&&a.safe<=12) return .500;
    if(a.branching==13&&a.left<=34&&a.safe<=13) return .500;
    return 0;
}

inline int choose_adaptive_exact(const ::Board&board,int player,ob::Search&search,double budget,
                                 bool enabled,AdaptiveExactStats&extra){
    double begin=ob::seconds();const auto&b=search.b;ob::U64 s=0;
    for(int e=0;e<60;e++)if(board.used>>e&1)s|=1ULL<<b.id(::ex[e],::ey[e]);

    extra=AdaptiveExactStats{};extra.used=ob::pop(s);extra.left=b.E-extra.used;
    for(int e=0;e<b.E;e++)if(!(s>>e&1)){
        extra.safe+=b.safe(s,e);
        extra.captures+=b.gain(s,e)>0;
    }
    for(int i=0;i<b.B;i++){
        int d=ob::pop(b.bm[i]&~s);
        extra.complex+=d>=3;
        extra.branching+=std::max(0,d-2);
    }

    // 原有根 Exact/LateExact 入口继续拥有优先权，避免重复探测。
    bool gate=ob_root_exact_gate(extra.left,extra.safe);
    bool original=gate&&(extra.used>=28||extra.left<=22||(extra.left<=38&&extra.safe<=4));
    extra.eligible=enabled&&gate&&extra.used>=20&&extra.complex>0&&!original;
    if(extra.eligible) extra.planned=adaptive_exact_budget_seconds(extra);

    // Pilot→Commit: a short first proof is allowed one layer earlier (left<=40).
    // It only commits most of the move when structural complexity or the root TT
    // interval indicates that the position is close to the exact frontier.
    double remain=budget-(ob::seconds()-begin);
    bool pilot_eligible=enabled&&gate&&ob_pilot_commit&&extra.used>=20&&extra.complex>0&&!original;
    if(enabled&&((extra.eligible&&extra.planned>0)||pilot_eligible)&&remain>.070){
        extra.attempted=true;
        double first_budget=extra.planned;
        if(ob_pilot_commit)first_budget=std::min(first_budget>0?first_budget:.080,.080);
        first_budget=std::min(first_budget,std::max(0.0,remain-.070));
        if(first_budget>.003){
            extra.pilot=ob_pilot_commit;
            auto result=search.exact.decide(s,board.score[player]-board.score[player^1],first_budget);
            extra.pilot_s=result.elapsed;extra.elapsed+=result.elapsed;extra.nodes+=result.nodes;extra.hits+=result.hits;
            extra.root_lo=result.root_lo;extra.root_hi=result.root_hi;
            if(result.complete&&result.move>=0){
                extra.solved=true;extra.winning=result.winning;extra.margin_exact=result.margin_exact;extra.exact_move_proven=result.exact_move_proven;
                extra.margin=board.score[player]-board.score[player^1]+(result.margin_exact?result.exact_value:result.value);extra.move_guaranteed_margin=board.score[player]-board.score[player^1]+result.value;
                search.stats=ob::SearchStats{};search.root=-1;
                search.stats.proven=true;search.stats.method=result.winning?"pilot_win_proof":"pilot_exact";
                search.stats.value=ob::utility(extra.move_guaranteed_margin,b.B);search.stats.exact_nodes=extra.nodes;search.stats.elapsed=ob::seconds()-begin;
                return result.move;
            }
            extra.outcome_refuted=result.outcome_proven&&result.outcome<0;
            if(ob_pilot_commit){
                int width=(result.root_lo<=result.root_hi?result.root_hi-result.root_lo:200);
                bool commit=false;
                if(extra.left<=36)commit=true;
                else if(extra.left==37)commit=(extra.branching<=13&&extra.safe<=13);
                else if(extra.left==38)commit=(extra.branching<=10)||(width<=4&&extra.branching<=13);
                else if(extra.left==39)commit=(extra.branching<=8&&extra.safe<=11&&width<=4);
                else if(extra.left==40)commit=(extra.branching<=7&&width<=2);
                // A completed root win-refutation is already useful evidence that
                // the TT has crossed the outcome threshold; allow a deeper margin search.
                if(extra.outcome_refuted&&extra.left<=39)commit=true;
                double now_remain=budget-(ob::seconds()-begin);
                if(commit&&now_remain>.125){
                    extra.committed=true;
                    double second=std::min(.760,std::max(0.0,now_remain-.100));
                    if(second>.010){
                        auto r2=search.exact.decide(s,board.score[player]-board.score[player^1],second);
                        extra.commit_s=r2.elapsed;extra.elapsed+=r2.elapsed;extra.nodes+=r2.nodes;extra.hits+=r2.hits;
                        extra.root_lo=r2.root_lo;extra.root_hi=r2.root_hi;
                        if(r2.complete&&r2.move>=0){
                            extra.solved=true;extra.winning=r2.winning;extra.margin_exact=r2.margin_exact;extra.exact_move_proven=r2.exact_move_proven;extra.margin=board.score[player]-board.score[player^1]+(r2.margin_exact?r2.exact_value:r2.value);extra.move_guaranteed_margin=board.score[player]-board.score[player^1]+r2.value;
                            search.stats=ob::SearchStats{};search.root=-1;search.stats.proven=true;
                            search.stats.method=r2.winning?"commit_win_proof":"commit_exact";
                            search.stats.value=ob::utility(extra.move_guaranteed_margin,b.B);search.stats.exact_nodes=extra.nodes;search.stats.elapsed=ob::seconds()-begin;
                            return r2.move;
                        }
                    }
                }
            }else if(extra.planned>first_budget+.003){
                // Preserve legacy H-refit total budget when Pilot mode is disabled.
                double now_remain=budget-(ob::seconds()-begin);
                double second=std::min(extra.planned-first_budget,std::max(0.0,now_remain-.050));
                if(second>.003){
                    auto r2=search.exact.decide(s,board.score[player]-board.score[player^1],second);
                    extra.elapsed+=r2.elapsed;extra.nodes+=r2.nodes;extra.hits+=r2.hits;
                    if(r2.complete&&r2.move>=0){
                        extra.solved=true;extra.winning=r2.winning;extra.margin_exact=r2.margin_exact;extra.exact_move_proven=r2.exact_move_proven;extra.margin=board.score[player]-board.score[player^1]+(r2.margin_exact?r2.exact_value:r2.value);extra.move_guaranteed_margin=board.score[player]-board.score[player^1]+r2.value;
                        search.stats=ob::SearchStats{};search.root=-1;search.stats.proven=true;search.stats.method=r2.winning?"adaptive_win_proof":"adaptive_exact";
                        search.stats.value=ob::utility(extra.move_guaranteed_margin,b.B);search.stats.exact_nodes=extra.nodes;search.stats.elapsed=ob::seconds()-begin;return r2.move;
                    }
                }
            }
        }
    }

    // 超时只保留合法TT边界，不把半成品值当精确值；剩余时间完整交回原混合搜索。
    int move=choose_v7_hybrid(board,player,search,std::max(.001,budget-(ob::seconds()-begin)));
    search.stats.exact_nodes+=extra.nodes;search.stats.elapsed=ob::seconds()-begin;
    return move;
}

// ===== 内嵌FP32权重（Base64无损编码） =====
// Baseline embedded CNN weight string and decoder were removed.
// BotArena：首请求为 requests/responses，后续为 {"request":payload}；也兼容裸 request。
// 每一回合都先输出 JSON，然后再输出 KEEP_RUNNING 独立一行，并刷新缓冲区。
static void ob_bz_apply(::Board&b,int player,const BZMove&m){
    if(m.x==-1&&m.y==-1)return;
    int e=botzone_xy_to_edge(m.x,m.y);
    if(e<0||b.edge_used(e))throw std::runtime_error("invalid or repeated history edge");
    b.do_action(player,e);
}
static void ob_bz_check(const BZMove&m){
    if(m.pass!=0&&m.pass!=1)throw std::runtime_error("invalid pass flag");
    if(m.x==-1&&m.y==-1)return;
    if(botzone_xy_to_edge(m.x,m.y)<0)throw std::runtime_error("invalid input coordinate");
}
#ifndef ORACLEBOX_PROOF_BOOK_HPP
#define ORACLEBOX_PROOF_BOOK_HPP
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Include after ob::Board is defined. Data must come from a completed proof;
// structural checks below do not replace a solver's proof certificate.
namespace ob {
class ProofBook {
public:
    enum class Kind { WinWitness, ExactMargin };
    struct InlineEntry {
        U64 mask;
        int diff, move_x, move_y, outcome;
        const char *kind;
    };

    explicit ProofBook(const Board &board):board_(board) {
        for(int t=0;t<8;t++)for(int e=0;e<board_.E;e++)
            inverse_[t][board_.sym[t][e]]=e;
    }

    static Kind parse_kind(const std::string &text) {
        if(text=="win_witness")return Kind::WinWitness;
        if(text=="exact_margin")return Kind::ExactMargin;
        throw std::runtime_error("invalid proof kind");
    }

    bool register_entry(U64 mask,int diff,int x,int y,int outcome,Kind kind) {
        validate_state(mask,diff);
        if(kind!=Kind::WinWitness&&kind!=Kind::ExactMargin)
            throw std::runtime_error("invalid proof kind");
        if(outcome!=1&&outcome!=-1)throw std::runtime_error("outcome must be +1 or -1");
        if(kind==Kind::WinWitness&&outcome!=1)
            throw std::runtime_error("win_witness requires outcome +1");
        int move=board_.id(x,y);
        if(move<0||move>=board_.E||(mask&(U64(1)<<move)))
            throw std::runtime_error("invalid or occupied proof move");
        int remaining=board_.remaining(mask);
        if((diff>remaining&&outcome<0)||(diff<-remaining&&outcome>0))
            throw std::runtime_error("outcome conflicts with already decided score");

        Canonical state=canonical(mask);
        move=board_.sym[state.sym][move];
        // A symmetric board can have several equally minimal transforms.
        // Normalize equivalent moves under its stabilizer as well.
        int representative=move;
        for(int t=0;t<8;t++)if(board_.transform(state.mask,t)==state.mask)
            representative=std::min(representative,board_.sym[t][move]);
        Key key{state.mask,diff};
        Value value{representative,outcome,kind};
        auto found=entries_.find(key);
        if(found!=entries_.end()) {
            const Value &old=found->second;
            if(old.move!=value.move||old.outcome!=value.outcome||old.kind!=value.kind)
                throw std::runtime_error("conflicting duplicate proof entry");
            return false;
        }
        entries_.emplace(key,value);
        return true;
    }

    bool register_entry(U64 mask,int diff,int x,int y,int outcome,const std::string &kind) {
        return register_entry(mask,diff,x,y,outcome,parse_kind(kind));
    }

    // Return an edge in the caller's orientation, or -1 on a miss.
    // outcome is reset to 0 on a miss. Equality checks both full mask and diff.
    int lookup(U64 rawmask,int diff,int &outcome) const {
        outcome=0;
        if(!valid_state(rawmask,diff))return -1;
        Canonical state=canonical(rawmask);
        auto found=entries_.find(Key{state.mask,diff});
        if(found==entries_.end())return -1;
        int move=inverse_[state.sym][found->second.move];
        if(move<0||move>=board_.E||(rawmask&(U64(1)<<move)))
            throw std::runtime_error("corrupt proof book move");
        outcome=found->second.outcome;
        hits_++;
        return move;
    }

    // Exact six tab-separated columns. The exact header is optional on line 1.
    // Empty lines, comments, extra columns and whitespace in numbers are rejected.
    // Import is transactional: errors never leave a partially loaded book.
    size_t load_tsv(std::istream &input) {
        ProofBook staged(*this);
        size_t original=staged.size(),line_number=0;
        std::string line;
        while(std::getline(input,line)) {
            line_number++;
            if(!line.empty()&&line.back()=='\r')line.pop_back();
            if(line_number==1&&line=="mask_hex\tdiff\tmove_x\tmove_y\toutcome\tkind")continue;
            try {
                std::vector<std::string> fields=split_fields(line);
                if(fields.size()!=6)throw std::runtime_error("expected exactly six TSV columns");
                for(const std::string &field:fields)
                    if(field.empty())throw std::runtime_error("empty TSV field");
                staged.register_entry(parse_hex(fields[0]),parse_int(fields[1]),
                    parse_int(fields[2]),parse_int(fields[3]),parse_int(fields[4]),fields[5]);
            }catch(const std::exception &error) {
                throw std::runtime_error("proof TSV line "+std::to_string(line_number)+": "+error.what());
            }
        }
        if(input.bad())throw std::runtime_error("proof TSV read failed");
        size_t added=staged.size()-original;
        entries_.swap(staged.entries_);
        return added;
    }

    size_t load_tsv(const std::string &path) {
        std::ifstream input(path);
        if(!input)throw std::runtime_error("cannot open proof TSV: "+path);
        return load_tsv(input);
    }

    size_t load_inline(const InlineEntry *entries,size_t count) {
        if(count&&!entries)throw std::runtime_error("null inline proof entries");
        ProofBook staged(*this);
        size_t original=staged.size();
        for(size_t i=0;i<count;i++) {
            const InlineEntry &entry=entries[i];
            if(!entry.kind)throw std::runtime_error("null inline proof kind");
            staged.register_entry(entry.mask,entry.diff,entry.move_x,entry.move_y,
                entry.outcome,std::string(entry.kind));
        }
        size_t added=staged.size()-original;
        entries_.swap(staged.entries_);
        return added;
    }

    template<size_t N> size_t load_inline(const InlineEntry (&entries)[N]) {
        return load_inline(entries,N);
    }

    size_t size() const {return entries_.size();}
    uint64_t hits() const {return hits_;}
    void reset_hits() const {hits_=0;}

private:
    struct Key {
        U64 mask;
        int diff;
        bool operator==(const Key &other) const {
            return mask==other.mask&&diff==other.diff;
        }
    };
    struct Hash {
        size_t operator()(const Key &key) const {
            U64 value=key.mask^(U64(uint32_t(key.diff))*0x9e3779b97f4a7c15ULL);
            value=(value^(value>>30))*0xbf58476d1ce4e5b9ULL;
            value=(value^(value>>27))*0x94d049bb133111ebULL;
            return size_t(value^(value>>31));
        }
    };
    struct Value {int move,outcome;Kind kind;};
    struct Canonical {U64 mask;int sym;};
    const Board &board_;
    int inverse_[8][60]{};
    std::unordered_map<Key,Value,Hash> entries_;
    mutable uint64_t hits_=0;

    Canonical canonical(U64 mask) const {
        Canonical result{mask,0};
        for(int t=1;t<8;t++) {
            U64 candidate=board_.transform(mask,t);
            if(candidate<result.mask)result=Canonical{candidate,t};
        }
        return result;
    }

    bool valid_state(U64 mask,int diff) const {
        if(mask&~board_.full)return false;
        int completed=board_.B-board_.remaining(mask);
        return diff>=-completed&&diff<=completed&&((completed-diff)&1)==0;
    }

    void validate_state(U64 mask,int diff) const {
        if(!valid_state(mask,diff))
            throw std::runtime_error("invalid mask or score difference");
    }

    static std::vector<std::string> split_fields(const std::string &line) {
        std::vector<std::string> result;
        size_t begin=0;
        for(;;) {
            size_t end=line.find('\t',begin);
            result.push_back(line.substr(begin,end==std::string::npos?end:end-begin));
            if(end==std::string::npos)break;
            begin=end+1;
        }
        return result;
    }

    static U64 parse_hex(const std::string &text) {
        size_t begin=text.size()>=2&&text[0]=='0'&&(text[1]=='x'||text[1]=='X')?2:0;
        if(begin==text.size()||text.size()-begin>16)
            throw std::runtime_error("invalid hexadecimal mask");
        U64 value=0;
        for(size_t i=begin;i<text.size();i++) {
            char c=text[i];int digit=-1;
            if(c>='0'&&c<='9')digit=c-'0';
            else if(c>='a'&&c<='f')digit=c-'a'+10;
            else if(c>='A'&&c<='F')digit=c-'A'+10;
            if(digit<0)throw std::runtime_error("invalid hexadecimal mask");
            value=(value<<4)|U64(digit);
        }
        return value;
    }

    static int parse_int(const std::string &text) {
        size_t begin=!text.empty()&&text[0]=='-'?1:0;
        if(begin==text.size())throw std::runtime_error("invalid integer");
        uint64_t value=0,limit=uint64_t(std::numeric_limits<int>::max())+(begin?1:0);
        for(size_t i=begin;i<text.size();i++) {
            if(text[i]<'0'||text[i]>'9')throw std::runtime_error("invalid integer");
            unsigned digit=unsigned(text[i]-'0');
            if(value>(limit-digit)/10)throw std::runtime_error("integer out of range");
            value=value*10+digit;
        }
        if(begin&&value==uint64_t(std::numeric_limits<int>::max())+1)
            return std::numeric_limits<int>::min();
        return begin?-int(value):int(value);
    }
};
} // namespace ob
#endif

static const ob::ProofBook::InlineEntry ob_proof_book_entries[]={
    {361396399518654656ULL,0,10,7,1,"win_witness"},
    {361405195611709632ULL,0,10,5,1,"win_witness"},
    {379419594121191624ULL,0,10,5,1,"win_witness"},
    {523534782197047497ULL,0,10,5,1,"win_witness"},
    {615665215439112908ULL,0,7,10,1,"win_witness"},
    {975953185628752588ULL,0,10,5,1,"win_witness"},
    {22777785770904073ULL,0,1,10,1,"win_witness"},
    {397099944563851339ULL,0,0,3,1,"win_witness"},
    {22734245498034824ULL,0,2,5,1,"win_witness"},
    {23967172397809784ULL,0,0,7,1,"win_witness"},
    {23967215347482744ULL,0,6,5,1,"win_witness"},
    {59431429687591018ULL,0,3,4,1,"win_witness"},
    {874948061773699616ULL,0,5,2,1,"win_witness"},
    {874948096133437988ULL,0,5,4,1,"win_witness"},
    {54608682937748761ULL,0,9,10,1,"win_witness"},
    {327778874359386424ULL,0,3,4,1,"win_witness"},
};

// BotArena per-side cumulative clock. Between-request stdin waits are excluded.
struct LongClock {
    double total=900,used=0,step_cap=150,override_step=0,first_cap=5.5;
    bool mcts_extra=true;
    static double weight(int ply) {
        if(ply<14)return .18;
        if(ply<18)return .50;
        if(ply<26)return 2.60;
        if(ply<32)return 1.70;
        if(ply<40)return .80;
        return .25;
    }
    double reserve()const{return std::min(20.0,std::max(.10,total*.0223));}
    double left()const{return std::max(0.0,total-used);}
    // 原分配额度仍以90秒封顶，供两层根Exact使用。
    double base_allocation(int ply,bool first)const{
        double bank=std::max(0.0,left()-reserve());
        double horizon=0;
        for(int p=ply;p<60;p++)horizon+=weight(p)*.5;
        double target=bank*weight(ply)/std::max(weight(ply),horizon);
        target=std::min(std::min(90.0,step_cap),target);
        if(override_step>0)target=std::min(std::min(90.0,step_cap),std::min(override_step,bank));
        // Upload health-check allows 8 seconds, separate from the game clock.
        if(first)target=std::min(target,first_cap);
        // Near exhaustion keep enough time for all remaining requests/pass replies.
        double emergency=left()/std::max(2,62-ply);
        return std::max(.0001,std::min(left()*.90,std::max(target,std::min(.002,emergency))));
    }
    static double phase_target(int ply){
        if(ply<10)return 20;
        if(ply<14)return 40;
        if(ply<18)return 75;
        if(ply<22)return 120;
        if(ply<26)return 60;
        if(ply<32)return 25;
        if(ply<40)return 10;
        return 3;
    }
    double allocation(int ply,bool first,bool allow_extension=true)const{
        double base=base_allocation(ply,first);
        // 显式--seconds始终控制总请求预算；吃格连续行动不追加阶段额度。
        if(!mcts_extra||override_step>0||!allow_extension)return base;
        double bank=std::max(0.0,left()-reserve());
        if(bank<=.002)return base;
        double phase=phase_target(ply)*std::min(1.0,total/900.0),horizon=0;
        for(int p=ply;p<60;p++)horizon+=phase_target(p)*std::min(1.0,total/900.0)*.5;
        double scaled=phase*std::min(1.0,bank/std::max(phase,horizon));
        double target=std::min(step_cap,std::min(bank,std::max(base,scaled)));
        if(first)target=std::min(target,first_cap);
        return std::max(.0001,std::min(left()*.90,target));
    }
    void charge(double elapsed){used+=std::max(0.0,elapsed)+.002;}
};

static int ob_long_policy=2;
static int ob_one_second_profile=0; // 0=unaltered policy, 1=conditional exact budget, 2=lighter exact budget
inline int choose_long(const ::Board&board,int player,ob::Search&search,double budget,
                       bool enabled,AdaptiveExactStats&extra,double game_seconds,double base_budget=-1){
    if(ob_long_policy==0)return choose_adaptive_exact(board,player,search,budget,enabled,extra);
    double begin=ob::seconds();const auto&b=search.b;ob::U64 s=0;
    const double request_deadline=begin+budget;
    const double base_deadline=begin+std::min(budget,base_budget<0?budget:std::max(0.0,base_budget));
    for(int e=0;e<60;e++)if(board.used>>e&1)s|=1ULL<<b.id(::ex[e],::ey[e]);
    extra=AdaptiveExactStats{};extra.used=ob::pop(s);extra.left=b.E-extra.used;
    for(int e=0;e<b.E;e++)if(!(s>>e&1)){
        extra.safe+=b.safe(s,e);extra.captures+=b.gain(s,e)>0;
    }
    for(int i=0;i<b.B;i++){
        int missing=ob::pop(b.bm[i]&~s);
        extra.complex+=missing>=3;extra.branching+=std::max(0,missing-2);
    }
    LateExact::set_external_deadline(std::chrono::steady_clock::now()+
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(std::max(0.0,base_deadline-ob::seconds()))));
    LateExact::clear_active_cache();search.stats=ob::SearchStats{};search.root=-1;
    int theory=forced_theory_action(board,player,true);
    if(theory!=NIL){
        search.stats.method="v7_theory_or_priority";search.stats.elapsed=ob::seconds()-begin;
        LateExact::clear_external_deadline();return b.id(::ex[theory],::ey[theory]);
    }
    double available=std::max(0.0,base_deadline-ob::seconds());
    double scale=std::min(1.0,game_seconds/900.0),quota=0;
    extra.eligible=enabled&&ob_root_exact_gate(extra.left,extra.safe);
    if(extra.eligible){
        if(ob_long_policy==1){
            if(extra.left>=43)quota=3*scale;
            else if(extra.left==42)quota=40*scale;
            else if(extra.left==41)quota=72*scale;
            else quota=40*scale;
            quota=std::min(quota,available*.80);
        }else{
            double fraction=extra.left<=40?.85:extra.left==41?.80:extra.left==42?.65:extra.left==43?.30:.08;
            quota=available*fraction;
        }
    }
    // Ablation: conditional 1-second Exact/NN-MCTS allocation. The complete
    // original modules, network, theorem and search algorithms are retained.
    // This only changes the budget offered to Exact and pilot->commit.
    // Phase-aware expanded-frontier pilot. Never expands the logic of any proof.
    // For high-safe states, a small decisive-probe budget guards NN/MCTS time.
    if(ob_one_second_profile==3&&extra.eligible&&ob_long_policy==2){
        double f;
        if(extra.safe>=16 || extra.left>=39) f=.22;
        else if(extra.left<=30 && extra.safe<=6) f=.82;
        else if(extra.left<=34 && extra.safe<=9) f=.72;
        else f=.55;
        quota=std::min(available*f,std::max(0.,base_deadline-ob::seconds())*.87);
    }
    if(ob_one_second_profile&&ob_one_second_profile!=3&&extra.eligible&&ob_long_policy==2){
        double f=0.85;
        if(ob_one_second_profile==1){
            if(extra.left<=30 || extra.safe<=5)f=.91;
            else if(extra.left>=34 && extra.safe>=10 && extra.branching>=10)f=.45;
            else if(extra.left>=33 && extra.safe>=9)f=.60;
            else f=.76;
        }else if(ob_one_second_profile==2){
            if(extra.left<=29 || extra.safe<=4)f=.87;
            else if(extra.left>=34 && extra.safe>=9)f=.35;
            else f=.60;
        }
        quota=std::min(available*f,std::max(0.,base_deadline-ob::seconds())*.92);
    }
    extra.planned=quota;
    if(quota>.004){
        extra.attempted=true;
        // Policy 2 first probes the TT interval, then commits only inside the
        // useful exact frontier or when the first probe proves an outcome.
        double first=ob_long_policy==2?std::min(quota,std::max(.02,std::min(2*scale,quota*.12))):quota;
        if(ob_one_second_profile==3)first=std::min(quota,std::max(.015,std::min(.045,quota*.30)));
        if(ob_one_second_profile==1)first=std::min(quota,std::max(.025,std::min(.065,quota*.18)));
        if(ob_one_second_profile==2)first=std::min(quota,std::max(.020,std::min(.045,quota*.12)));
        extra.pilot=ob_long_policy==2;
        ob::ExactResult result=search.exact.decide(s,board.score[player]-board.score[player^1],first);
        extra.elapsed=result.elapsed;extra.pilot_s=result.elapsed;
        extra.nodes=result.nodes;extra.hits=result.hits;
        extra.root_lo=result.root_lo;extra.root_hi=result.root_hi;
        if(!result.complete&&ob_long_policy==2&&quota-first>.004){
            int width=result.root_hi-result.root_lo;
            bool commit=extra.left<=42||(width<=4&&extra.branching<=25)||result.outcome_proven;
            if(ob_one_second_profile==3)commit=(extra.left<=29||extra.safe<=5||extra.branching<=6||width<=4||result.outcome_proven);
            if(ob_one_second_profile==1)commit=(extra.left<=32||extra.safe<=7||extra.branching<=8||width<=6||result.outcome_proven);
            if(ob_one_second_profile==2)commit=(extra.left<=29||extra.safe<=5||width<=3||result.outcome_proven);
            if(commit){
                extra.committed=true;
                double second=std::min(quota-first,std::max(0.0,base_deadline-ob::seconds()-available*.15));
                if(second>.004){
                    result=search.exact.decide(s,board.score[player]-board.score[player^1],second);
                    extra.commit_s=result.elapsed;extra.elapsed+=result.elapsed;
                    extra.nodes+=result.nodes;extra.hits+=result.hits;
                    extra.root_lo=result.root_lo;extra.root_hi=result.root_hi;
                }
            }
        }
        extra.outcome_refuted=result.outcome_proven&&result.outcome<0;
        if(result.complete&&result.move>=0){
            extra.solved=true;extra.winning=result.winning;extra.margin_exact=result.margin_exact;extra.exact_move_proven=result.exact_move_proven;
            extra.margin=board.score[player]-board.score[player^1]+(result.margin_exact?result.exact_value:result.value);extra.move_guaranteed_margin=board.score[player]-board.score[player^1]+result.value;
            search.stats.method=result.winning?"long_win_proof":"long_exact";
            search.stats.proven=true;search.stats.value=ob::utility(extra.move_guaranteed_margin,b.B);
            search.stats.exact_nodes=extra.nodes;search.stats.elapsed=ob::seconds()-begin;
            LateExact::clear_external_deadline();return result.move;
        }
    }
    // 前置理论与两层根Exact使用原额度；新增截止时间留给MCTS阶段。
    LateExact::set_external_deadline(std::chrono::steady_clock::now()+
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(std::max(0.0,request_deadline-ob::seconds()))));
    double base_left=std::max(0.0,base_deadline-ob::seconds());
    int move=search.choose(s,board.score[player]-board.score[player^1],std::max(.0001,request_deadline-ob::seconds()),base_left,request_deadline);
    search.stats.exact_nodes+=extra.nodes;search.stats.elapsed=ob::seconds()-begin;
    LateExact::clear_external_deadline();return move;
}

#ifndef OB_LIBRARY
#ifndef OB_DEBUG_DEFAULT
#define OB_DEBUG_DEFAULT 1
#endif
#ifndef OB_ROLLOUT_CONTROL_DEFAULT
#define OB_ROLLOUT_CONTROL_DEFAULT 0
#endif
int main(int argc,char**argv){
    double process_begin=ob::seconds();LongClock clock;int ttmb=64;size_t node_cap=75000;
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);init_map();
    bool use_book=true;std::string additional_book;
    std::string model_path="data/katagomo_cycle3548_swa.bin";
    std::string nn_accel_mode=OB_NN_ACCEL_DEFAULT==5?"bf16":
        OB_NN_ACCEL_DEFAULT==8?"bf16-ffn-inner":"fp32";
    int nn_min_ply=0,root_danger_floor=0;bool use_network=true,root_debug=false,nn_scalar=false;
    bool rollout_control=OB_ROLLOUT_CONTROL_DEFAULT;
    double root_prior_mix=0,root_floor_seconds=0,rollout_sacrifice=0;
    ob::U64 seed=std::chrono::steady_clock::now().time_since_epoch().count();double cap=.95;int oracle_mode=1,frontier_mode=0;bool frontier_refute=false,once=false,adaptive_exact_enabled=true,debug_output=OB_DEBUG_DEFAULT;
    for(int i=1;i<argc;i++){
        std::string a=argv[i];
        if(a=="--seconds"&&i+1<argc)cap=std::stod(argv[++i]);
        else if((a=="--game-seconds"||a=="--total")&&i+1<argc)clock.total=std::stod(argv[++i]);
        else if(a=="--long-policy"&&i+1<argc)ob_long_policy=std::stoi(argv[++i]);
        else if(a=="--one-second-profile"&&i+1<argc)ob_one_second_profile=std::stoi(argv[++i]);
        else if(a=="--first-cap"&&i+1<argc)clock.first_cap=std::stod(argv[++i]);
        else if(a=="--move-cap"&&i+1<argc)clock.step_cap=std::stod(argv[++i]);
        else if(a=="--mcts-extra"&&i+1<argc){int v=std::stoi(argv[++i]);if(v<0||v>1)return 2;clock.mcts_extra=v!=0;}
        else if(a=="--ttmb"&&i+1<argc)ttmb=std::stoi(argv[++i]);
        else if(a=="--max-nodes"&&i+1<argc)node_cap=std::stoull(argv[++i]);
        else if(a=="--seed"&&i+1<argc)seed=std::stoull(argv[++i]);
        else if(a=="--once")once=true;
        else if(a=="--nn-min-ply"&&i+1<argc)nn_min_ply=std::stoi(argv[++i]);
        else if(a=="--no-nn")use_network=false;
        else if(a=="--nn-scalar")nn_scalar=true;
        else if(a=="--nn-mode"&&i+1<argc){
            nn_accel_mode=argv[++i];
            if(nn_accel_mode!="fp32"&&nn_accel_mode!="native"){
                std::cerr<<"This FP32-only build accepts --nn-mode fp32/native, not "<<nn_accel_mode<<"\n";
                return 2;
            }
        }
        else if(a=="--model"&&i+1<argc)model_path=argv[++i];
        else if(a=="--root-prior-mix"&&i+1<argc)root_prior_mix=std::stod(argv[++i]);
        else if(a=="--root-danger-floor"&&i+1<argc)root_danger_floor=std::stoi(argv[++i]);
        else if(a=="--root-floor-seconds"&&i+1<argc)root_floor_seconds=std::stod(argv[++i]);
        else if(a=="--rollout-sacrifice"&&i+1<argc)rollout_sacrifice=std::stod(argv[++i]);
        else if(a=="--rollout-control"&&i+1<argc){int v=std::stoi(argv[++i]);if(v<0||v>1)return 2;rollout_control=v!=0;}
        else if(a=="--root-debug")root_debug=true;
        else if(a=="--no-book")use_book=false;
        else if(a=="--book"&&i+1<argc)additional_book=argv[++i];
        else if(a=="--no-adaptive-exact"||a=="--no-safe6")adaptive_exact_enabled=false;
        else if(a=="--debug")debug_output=true;
        else if(a=="--mcts-oracle"&&i+1<argc){oracle_mode=std::stoi(argv[++i]);if(oracle_mode<0||oracle_mode>2)return 2;}
        else if(a=="--variant"&&i+1<argc){ob_combo_variant=std::stoi(argv[++i]);if(ob_combo_variant<0||ob_combo_variant>5)return 2;}
        else if(a=="--pilot-commit"&&i+1<argc){ob_pilot_commit=std::stoi(argv[++i])!=0;}
        else if(a=="--frontier"&&i+1<argc){frontier_mode=std::stoi(argv[++i]);if(frontier_mode<0||frontier_mode>2)return 2;}
        else if(a=="--frontier-refute"&&i+1<argc){frontier_refute=std::stoi(argv[++i])!=0;}
        else return 2;
    }
    if(nn_min_ply<0||nn_min_ply>60||root_prior_mix<0||root_prior_mix>1||root_danger_floor<0||root_floor_seconds<0||rollout_sacrifice<0||rollout_sacrifice>1)return 2;
    if(!std::isfinite(clock.total)||clock.total<=0||clock.total>86400||cap<0||!std::isfinite(cap)||!std::isfinite(clock.first_cap)||clock.first_cap<=0||clock.first_cap>90||ob_long_policy<0||ob_long_policy>2||ob_one_second_profile<0||ob_one_second_profile>2||(ttmb!=64&&ttmb!=128)||node_cap<128||node_cap>2000000)return 2;
    if(!std::isfinite(clock.step_cap)||clock.step_cap<=0||clock.step_cap>900||(clock.mcts_extra&&ob_long_policy==0&&cap<=0))return 2;
    clock.override_step=cap;
    rng.seed((unsigned)seed);ob::Board geometry;ob::Network network;
    if(nn_accel_mode=="fp32")network.acceleration.select(accel::OPT_FP32);
    else if(nn_accel_mode=="native")network.acceleration.select(accel::NATIVE);
    else return 2;
    if(nn_scalar){network.simd_enabled=false;network.acceleration.select(accel::NATIVE);}
    bool nn_loaded=use_network&&network.load(model_path);
    if(use_network&&!nn_loaded){
        std::cerr<<"KataGomo cycle3548 SWA model missing, wrong identity, or invalid KGCKPT03 at: "<<model_path<<"\n";
        return 5; // Fail closed: never silently downgrade from the requested NN.
    }
    ob::Search search(geometry,ttmb,seed);search.max_nodes=node_cap;search.net=&network;search.neural_min_ply=nn_min_ply;search.use_network=use_network;
    search.root_prior_mix=root_prior_mix;search.root_danger_floor=root_danger_floor;
    search.root_floor_seconds=root_floor_seconds;search.rollout_sacrifice=rollout_sacrifice;search.collapse_forced=true;search.mcts_oracle_mode=oracle_mode;search.frontier_mode=frontier_mode;search.frontier_refute=frontier_refute;
    search.rollout_control=rollout_control;
    // One measured forward calibrates the first request; its cost is charged to
    // initialization_s, alongside weight loading, packing and the exact TT.
    double nn_warmup_s=0;
    if(nn_loaded){
        float policy[122],value[3],score;
        network.raw_logits(geometry,0,0,0,policy,value,&score);
        nn_warmup_s=network.inference_last_s;
    }
    ob::ProofBook proof_book(geometry);
    if(use_book){
        proof_book.load_inline(ob_proof_book_entries,sizeof(ob_proof_book_entries)/sizeof(ob_proof_book_entries[0]));
        if(!additional_book.empty())proof_book.load_tsv(additional_book);
    }
    const double initialization_s=ob::seconds()-process_begin;
    ::Board board;int me=-1;bool initialized=false,has_replied=false;std::string line;
    while(std::getline(std::cin,line))try{
        if(line.empty())continue;
        double begin=ob::seconds();BZMove current;
        if(line.find("\"requests\"")!=std::string::npos){
            std::vector<BZMove>req,res;
            if(!json_extract_array_objects(line,"requests",req)||!json_extract_array_objects(line,"responses",res)||req.size()!=res.size()+1)
                throw std::runtime_error("invalid full-history envelope");
            me=(req[0].x==-1&&req[0].y==-1)?0:1;board=::Board();
            reset_chain_plans();tree_reuse_hard_reset_all();
            search.tree.clear();search.index.clear();search.root=-1;search.root_sym=0;
            for(size_t i=0;i<req.size();i++){
                ob_bz_check(req[i]);ob_bz_apply(board,me^1,req[i]);
                if(i<res.size()){ob_bz_check(res[i]);ob_bz_apply(board,me,res[i]);}
            }
            current=req.back();initialized=true;
        }else{
            if(!initialized||!json_parse_single_request(line,current))throw std::runtime_error("missing initial history");
            ob_bz_check(current);ob_bz_apply(board,me^1,current);
        }
        int move=-1,book_outcome=0;ob::SearchStats stats;AdaptiveExactStats extra;
        int used_before=__builtin_popcountll(board.used);ob::U64 raw=0;
        for(int e=0;e<60;e++)if(board.used>>e&1)raw|=1ULL<<geometry.id(::ex[e],::ey[e]);
        bool has_capture=false;for(int e=0;e<geometry.E;e++)if(!(raw>>e&1)&&geometry.gain(raw,e)){has_capture=true;break;}
        double base_target=clock.base_allocation(used_before,!has_replied);
        double target=clock.allocation(used_before,!has_replied,!has_capture);
        double initialization_charge=has_replied?0:initialization_s;
        if(current.pass==1)stats.method="pass";
        else if(__builtin_popcountll(board.used)==60)stats.method="game_over";
        else{
            // 首次扣除初始化；每次扣除本请求解析/复盘耗时，不计回合之间等待stdin。
            double finish_guard=std::min(.020,target*.02);
            double budget=std::max(.0001,target-initialization_charge-finish_guard);
            int outcome=0;move=proof_book.lookup(raw,board.score[me]-board.score[me^1],outcome);
            if(move>=0){
                book_outcome=outcome;extra.winning=outcome>0;
                search.root=-1;stats.method="proof_book";stats.proven=true;
                stats.value=ob::utility(outcome,geometry.B);stats.elapsed=ob::seconds()-begin;
            }else{
                if(clock.left()<.050||budget-(ob::seconds()-begin)<.002){
                    int best_rank=-1;for(int z=0;z<geometry.E;z++)if(!(raw>>z&1)){
                        int rank=geometry.gain(raw,z)>0?2:geometry.safe(raw,z)?1:0;
                        if(rank>best_rank){best_rank=rank;move=z;}
                    }
                    search.root=-1;stats.method="clock_emergency";
                }else{
                    double elapsed=ob::seconds()-begin;
                    double base_budget=std::max(.0001,base_target-initialization_charge-elapsed-finish_guard);
                    move=choose_long(board,me,search,std::max(.0001,budget-elapsed),adaptive_exact_enabled,extra,clock.total,base_budget);stats=search.stats;
                }
            }
            if(move<0||move>=60)throw std::runtime_error("invalid selected move");
            int e=botzone_xy_to_edge(geometry.x[move],geometry.y[move]);
            if(e<0||board.edge_used(e)){
                throw std::runtime_error("repeated selected move");
            }
            board.do_action(me,e);
        }
        double request_s=ob::seconds()-begin;
        std::cout<<"{\"response\":{\"x\":"<<(move<0?-1:geometry.x[move])<<",\"y\":"<<(move<0?-1:geometry.y[move])<<"}";
        if(debug_output){
            std::cout<<",\"debug\":{\"build\":\"OracleBox-B0-C3548-SWA-Top6x4-095s\",\"method\":\""<<stats.method
                <<"\",\"simulations\":"<<stats.simulations<<",\"exact_nodes\":"<<stats.exact_nodes
                <<",\"tree_nodes\":"<<stats.nodes<<",\"tree_recycles\":"<<stats.recycles<<",\"tree_peak_nodes\":"<<stats.peak_nodes<<",\"tree_created\":"<<stats.created_nodes<<",\"max_nodes\":"<<search.max_nodes<<",\"neural_evals\":"<<stats.neural_evals
                <<",\"proven\":"<<(stats.proven?"true":"false")<<",\"search_s\":"<<std::setprecision(9)<<stats.elapsed
                <<",\"base_step_target_s\":"<<base_target<<",\"mcts_extra_enabled\":"<<(clock.mcts_extra?"true":"false")
                <<",\"root_exact_budget_s\":"<<stats.root_exact_budget_s<<",\"root_exact_s\":"<<stats.root_exact_s
                <<",\"root_exact_total_budget_s\":"<<extra.planned+stats.root_exact_budget_s<<",\"root_exact_total_s\":"<<extra.elapsed+stats.root_exact_s
                <<",\"mcts_budget_s\":"<<stats.mcts_budget_s<<",\"mcts_s\":"<<stats.mcts_s<<",\"move_cap_s\":"<<clock.step_cap
                <<",\"adaptive_enabled\":"<<(adaptive_exact_enabled?"true":"false")
                <<",\"adaptive_eligible\":"<<(extra.eligible?"true":"false")
                <<",\"adaptive_attempted\":"<<(extra.attempted?"true":"false")
                <<",\"adaptive_solved\":"<<(extra.solved?"true":"false")
                <<",\"adaptive_budget_s\":"<<extra.planned<<",\"adaptive_s\":"<<extra.elapsed
                <<",\"adaptive_nodes\":"<<extra.nodes<<",\"safe_edges\":"<<extra.safe
                <<",\"left_edges\":"<<extra.left<<",\"branching_excess\":"<<extra.branching
                <<",\"root_exact_gate_pass\":"<<((extra.used+extra.left==geometry.E&&ob_root_exact_gate(extra.left,extra.safe))?"true":"false")
                <<",\"root_exact_max_left\":"<<OB_ROOT_EXACT_MAX_LEFT<<",\"root_exact_max_safe\":"<<OB_ROOT_EXACT_MAX_SAFE
                <<",\"adaptive_total_margin\":"<<(extra.solved&&extra.margin_exact?std::to_string(extra.margin):"null")
                <<",\"winning_move_proved\":"<<(extra.winning?"true":"false")
                <<",\"exact_margin_proved\":"<<(extra.solved&&extra.margin_exact?"true":"false")
                <<",\"exact_move_proved\":"<<(extra.solved&&extra.exact_move_proven?"true":"false")
                <<",\"move_guaranteed_margin\":"<<(extra.solved?std::to_string(extra.move_guaranteed_margin):"null")
                <<",\"loss_outcome_proved\":"<<(extra.outcome_refuted?"true":"false")
                <<",\"pilot_commit\":"<<(ob_pilot_commit?"true":"false")
                <<",\"pilot_used\":"<<(extra.pilot?"true":"false")<<",\"pilot_committed\":"<<(extra.committed?"true":"false")
                <<",\"pilot_s\":"<<extra.pilot_s<<",\"commit_s\":"<<extra.commit_s
                <<",\"pilot_root_lo\":"<<extra.root_lo<<",\"pilot_root_hi\":"<<extra.root_hi
                <<",\"frontier_mode\":"<<search.frontier_mode<<",\"frontier_refute\":"<<(search.frontier_refute?"true":"false")<<",\"frontier_candidates\":"<<stats.frontier_candidates
                <<",\"frontier_probes\":"<<stats.frontier_probes<<",\"frontier_solved\":"<<stats.frontier_solved
                <<",\"frontier_refuted\":"<<stats.frontier_refuted<<",\"frontier_nodes\":"<<stats.frontier_exact_nodes
                <<",\"frontier_tt_hits\":"<<stats.frontier_tt_hits<<",\"frontier_s\":"<<stats.frontier_s
                <<",\"mcts_oracle_mode\":"<<search.mcts_oracle_mode
                <<",\"oracle_checks\":"<<stats.oracle_checks<<",\"oracle_gate_rejects\":"<<stats.oracle_gate_rejects
                <<",\"oracle_calls\":"<<stats.oracle_calls<<",\"oracle_cache_hits\":"<<stats.oracle_cache_hits
                <<",\"oracle_expand_hits\":"<<stats.oracle_expand_hits<<",\"oracle_rollout_hits\":"<<stats.oracle_rollout_hits
                <<",\"oracle_s\":"<<stats.oracle_s<<",\"rollouts\":"<<stats.rollouts
                <<",\"combo_variant\":"<<ob_combo_variant
                <<",\"step_target_s\":"<<target<<",\"initialization_s\":"<<initialization_s
                <<",\"request_s\":"<<request_s<<",\"accounted_s\":"<<request_s+initialization_charge
                <<",\"used_s\":"<<clock.used+request_s+initialization_charge+.002<<",\"game_seconds\":"<<clock.total<<",\"clock_remaining_s\":"<<std::max(0.0,clock.left()-request_s-initialization_charge-.002)<<",\"long_policy\":"<<ob_long_policy<<",\"ttmb\":"<<ttmb<<",\"me\":"<<me<<",\"scores\":["<<board.score[0]<<','<<board.score[1]
                <<"],\"edges_used\":"<<__builtin_popcountll(board.used)
                <<",\"model_cycle\":3548,\"model_id\":\"cycle3548_swa\",\"model_loaded\":"<<(nn_loaded?"true":"false")<<",\"expected_checkpoint_id_hex\":\""<<OB_NN_CHECKPOINT_ID_HEX<<"\",\"weights_format\":\"KGCKPT03\""<<",\"nn_seconds\":"<<stats.nn_s<<",\"nn_guard_stops\":"<<stats.nn_guard_stops<<",\"nn_backend\":\""<<network.backend_name()<<"\",\"nn_warmup_s\":"<<nn_warmup_s<<",\"nn_inference_max_s\":"<<network.inference_max_s<<",\"nn_call_max_s\":"<<search.nn_call_max_s<<",\"nn_reserve_s\":"<<search.neural_reserve_s()<<",\"nn_min_ply\":"<<nn_min_ply<<",\"use_network\":"<<(use_network?"true":"false")
                <<",\"root_prior_mix\":"<<root_prior_mix<<",\"root_danger_floor\":"<<root_danger_floor
                <<",\"rollout_sacrifice\":"<<rollout_sacrifice
                <<",\"rollout_control_enabled\":"<<(rollout_control?"true":"false")
                <<",\"rollout_control_checks\":"<<stats.rollout_control.checks
                <<",\"rollout_control_degree_pass\":"<<stats.rollout_control.degree_pass
                <<",\"rollout_control_chain2_hits\":"<<stats.rollout_control.chain2_hits
                <<",\"rollout_control_tail4_hits\":"<<stats.rollout_control.tail4_hits
                <<",\"rollout_control_handout_preferred\":"<<stats.rollout_control.handout_preferred
                <<",\"rollout_control_take_preferred\":"<<stats.rollout_control.take_preferred
                <<",\"rollout_control_ties\":"<<stats.rollout_control.ties
                <<",\"rollout_control_dp_transitions\":"<<stats.rollout_control.dp_transitions
                <<",\"root_cover_k\":"<<ob::Search::ROOT_COVER_K
                <<",\"root_cover_min_visits\":"<<ob::Search::ROOT_COVER_MIN_VISITS
                <<",\"root_cover_fraction\":"<<ob::Search::ROOT_COVER_FRACTION
                <<",\"root_cover_candidates\":"<<stats.root_cover_candidates
                <<",\"root_cover_calls\":"<<stats.root_cover_calls<<",\"root_cover_s\":"<<stats.root_cover_s
                <<",\"root_cover_underfilled\":"<<stats.root_cover_underfilled
                <<",\"request_cap_s\":"<<cap
                <<",\"quota_calls\":"<<stats.quota_calls<<",\"quota_s\":"<<stats.quota_s
                <<",\"danger_zero_before\":"<<stats.danger_zero_before<<",\"danger_zero_after\":"<<stats.danger_zero_after
                <<",\"proof_book_size\":"<<proof_book.size()<<",\"proof_book_hits\":"<<proof_book.hits()
                <<",\"proof_book_outcome\":"<<book_outcome;
            if(root_debug&&search.root>=0){
                std::cout<<",\"root_edges\":[";bool first_edge=true;
                for(auto &a:search.tree[search.root].edges){
                    if(!first_edge){
                        std::cout<<',';
                    }
                    first_edge=false;
                    int e=search.actual_move(a.move);
                    std::cout<<"{\"x\":"<<geometry.x[e]<<",\"y\":"<<geometry.y[e]<<",\"n\":"<<a.n
                        <<",\"prior\":"<<a.prior<<",\"q\":"<<(a.n?a.sum/a.n:0)<<"}";
                }
                std::cout<<']';
            }
            std::cout<<'}';
        }
        std::cout<<"}\n";
        // Botzone long-running protocol: emit the marker after EVERY response.
        // Otherwise the judge waits for the end-of-turn delimiter and reports TLE.
        std::cout<<">>>BOTZONE_REQUEST_KEEP_RUNNING<<<\n";
        std::cout<<std::flush;clock.charge(ob::seconds()-begin+initialization_charge);has_replied=true;
        if(once)break;
    }catch(const std::exception&e){std::cerr<<"Botzone input/search error: "<<e.what()<<'\n';return 4;}
    return 0;
}

#endif // OB_LIBRARY

#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
using namespace std;
struct Job {unsigned long long id=0,epoch=0;string text;};
static mutex queue_mutex;
static condition_variable queue_cv;
static deque<Job> jobs;
static bool input_ended=false;
static void reader_loop(){
    string line;
    while(getline(cin,line)){
        istringstream in(line);Job j;if(!(in>>j.id))continue;
        getline(in,j.text);j.epoch=++national_epoch;
        {lock_guard<mutex> guard(queue_mutex);jobs.push_back(j);}queue_cv.notify_one();
        istringstream command_in(j.text);string command;command_in>>command;if(command=="quit")break;
    }
    ++national_epoch;{lock_guard<mutex> guard(queue_mutex);input_ended=true;}queue_cv.notify_one();
}
static string jq(const string&s){
    string t="\"";for(unsigned char c:s){if(c=='\\'||c=='\"'){t+='\\';t+=char(c);}else if(c=='\n')t+="\\n";else if(c=='\r')t+="\\r";else if(c=='\t')t+="\\t";else if(c>=32)t+=char(c);}return t+'\"';
}
struct Position {
    ob::U64 state=0;int side=0,me=0,score[2]{0,0},count=0,own_moves=0;
    unsigned long long game=0,version=0;double bank=900,total=900;
    int diff()const{return score[side]-score[side^1];}
};
struct TimePlan {
    double total=0,recommended=0,nn=0,exact=0,pilot=0,guard=0,emergency=0;
    double horizon=0,base=0,planned_used=0,debt=0,catchup=0;
    int forecast_left=39,failed_trials=0;bool eligible=false;
};
struct ExactObservation {ob::U64 state=0;int diff=0,left=60;double spent=0;};
struct RootSignal {int best=-1,first=0,second=0;double gap=2;};

struct RunStats {
    TimePlan budget;double nn_target=0,exact_target=0,donated=0;int exact_trials=0,soft_best=-1;bool pilot_progress=false,extended=false;
    unsigned long long simulations=0,nn=0,exact_nodes=0,tt_hits=0,nn_hits=0,nn_misses=0;
    unsigned long long twin_seeds=0,twin_checks=0,twin_classes=0,twin_class_hits=0;
    double twin_s=0;bool exact_move_proven=false;
    int inherited=0,reused_nodes=0,recycles=0,root_lo=-25,root_hi=25;
    double target=0,elapsed=0,nn_s=0,mcts_s=0,exact_s=0,pilot_s=0;
    bool reused_nodes_cached=false;
    bool proven=false,margin_exact=false,cancelled=false;int move=-1;string method="fallback";
};
struct NationalEngine {
    ob::Board b;ob::Network net;ob::Search search;
    Position pos;bool initialized=false;double initialization_s=0,ponder_s=0;
    unsigned long long ponder_sims=0;size_t node_limit;
    map<pair<ob::U64,int>,ob::ExactResult> proofs;
    vector<ExactObservation> failed_probes;
    vector<pair<ob::U64,int>> current_path;
    ob::U64 reuse_state=~0ULL,reuse_generation=~0ULL;
    int reuse_diff=0,reuse_count=0;double reuse_count_time=-1e30;
    NationalEngine(int ttmb,size_t nodes,size_t cache):search(b,ttmb,3548),node_limit(nodes){
        search.max_nodes=nodes;search.net=&net;search.use_network=true;search.neural_min_ply=0;
        search.collapse_forced=true;search.mcts_oracle_mode=1;search.frontier_mode=0;
        search.retain_game_tree=true;search.eager_sweep_each_move=false;search.adaptive_sweep=false;
        search.eager_preserve_unreachable_on_miss=true;
        search.init_nn_cache(cache);search.tree.reserve(nodes+64);search.index.reserve(nodes);
    }
    bool load(const string&path){
        double t=ob::seconds();net.acceleration.select(accel::OPT_FP32);
        if(!net.load(path))return false;
        float p[122],v[3],score;net.raw_logits(b,0,0,0,p,v,&score);
        search.nn_call_max_s=net.inference_max_s;initialization_s=ob::seconds()-t;return true;
    }
    // 预测的是首次可靠求解前的昂贵决策，非固定的求解门限。门限仍为44/24。
    static double weight(int ply){
        int r=60-ply;if(r>=53)return 1.0;if(r>=47)return 1.6;
        if(r>=43)return 2.4;if(r>=39)return 3.2;
        if(r>=33)return 2.4;if(r>=25)return 1.4;return .7;
    }
    static void phase_range(int left,double&lo,double&hi){
        if(left>=53){lo=40;hi=50;}else if(left>=47){lo=60;hi=80;}
        else if(left>=45){lo=90;hi=110;}else if(left>=43){lo=100;hi=120;}
        else if(left>=41){lo=130;hi=170;}else if(left>=38){lo=150;hi=180;}
        else{lo=0;hi=180;}
    }
    bool observation_on_path(const ExactObservation&o)const{
        if(current_path.size()==size_t(pos.count+1)&&current_path.back()==make_pair(pos.state,pos.diff()))
            return find(current_path.begin(),current_path.end(),make_pair(o.state,o.diff))!=current_path.end();
        return o.state==pos.state&&o.diff==pos.diff();
    }
    TimePlan plan(double override_seconds=0)const{
        TimePlan t;const int left=60-pos.count;
        const double bank=max(0.0,pos.bank),scale=min(4.0,max(.01,pos.total/900.0));
        t.guard=max(.08,search.neural_reserve_s());
        if(left<=0||bank<=t.guard)return t;
        t.eligible=left<=44&&(safe_count()<=24||left<=32);
        t.forecast_left=39;
        // 仅使用当前路径上已经完成的实质性失败试探；Ponder、低于10秒的Exact试探和取消不改变预测。
        for(const auto&o:failed_probes)if(observation_on_path(o)&&o.left>=left&&o.left-left<=8){
            ++t.failed_trials;t.forecast_left=min(t.forecast_left,max(0,o.left-2));
        }
        if(left<t.forecast_left||(t.failed_trials&&left<=t.forecast_left+2))t.forecast_left=max(0,left-4);
        if(left<=12)t.forecast_left=0;
        t.forecast_left=min(left,t.forecast_left);
        int end_ply=60-t.forecast_left;
        t.horizon=weight(pos.count);
        for(int p=pos.count+1;p<=end_ply&&p<60;p++)t.horizon+=.5*weight(p);
        double desired=left>=43?80:left>=40?65:left>=37?45:left>=32?25:left>=24?12:3;
        t.emergency=min(desired*scale,bank*.25);
        double usable=max(0.0,bank-t.guard-t.emergency);
        double all=0,done=0;
        for(int p=0;p<=end_ply&&p<60;p++){
            double w=.5*weight(p);all+=w;if(p<pos.count)done+=w;
        }
        t.planned_used=max(0.0,pos.total-80*scale)*min(1.0,done/max(.01,all));
        t.debt=max(0.0,t.planned_used-max(0.0,pos.total-bank));
        t.base=usable*weight(pos.count)/max(weight(pos.count),t.horizon);
        t.catchup=min(t.base*.25,t.debt*.20);
        double lo,hi;phase_range(left,lo,hi);lo*=scale;hi*=scale;
        double expected_bank=max(1.0,pos.total-t.planned_used);
        double funding=min(1.4,bank/expected_bank);
        double soft=t.base+t.catchup;
        // 可解预测已经落空时取消阶段下限，给后续未解决策保留退路。
        if(left>=39&&!t.failed_trials)soft=max(soft,lo*min(1.0,funding));
        soft=min(soft,hi*min(1.4,funding));
        double max_spend=min(180.0,usable);
        if(pos.own_moves<4)max_spend=min(max_spend,10*scale);
        if(override_seconds>0)max_spend=min(max_spend,override_seconds);
        t.recommended=max(0.0,min(soft,max_spend));
        t.total=max(0.0,min(max_spend,max(t.recommended,min(hi*min(1.4,funding),t.recommended*1.25))));
        double fraction=left>=43?1.0/6:left>=41?.65:left>=38?.78:.84;
        double exact_cap=(left>=43?20:left>=41?110:left>=38?140:180)*scale;
        t.exact=t.eligible?min(exact_cap,t.total*fraction):0;
        t.nn=max(0.0,t.total-t.exact);
        t.pilot=min(t.exact*.25,max(2*scale,min(5*scale,t.total*.035)));
        return t;
    }
    double allocation(double override_seconds)const{return plan(override_seconds).total;}
    void sync(istringstream&in){
        Position p;int n;vector<pair<ob::U64,int>> path{{0,0}};
        if(!(in>>p.game>>p.version>>p.me>>p.bank>>p.total>>n)||p.me<0||p.me>1||n<0||n>60||!isfinite(p.bank)||!isfinite(p.total)||p.bank<0||p.total<=0||p.bank>p.total||p.total>10800)throw runtime_error("invalid sync header");
        for(int i=0;i<n;i++){
            int x,y,actor;if(!(in>>x>>y>>actor)||x<0||x>10||y<0||y>10||((x+y)&1)==0||actor!=p.side)throw runtime_error("invalid history turn/coordinate");
            int e=b.id(x,y);if(e<0||e>=b.E||(p.state>>e&1))throw runtime_error("repeated history edge");
            if(actor==p.me)++p.own_moves;
            int g=b.gain(p.state,e);p.state|=1ULL<<e;p.score[p.side]+=g;if(!g)p.side^=1;path.push_back({p.state,p.diff()});
        }
        p.count=n;const bool new_game=!initialized||p.game!=pos.game;
        bool extends=!new_game&&current_path.size()<=path.size();
        if(extends)for(size_t i=0;i<current_path.size();i++)
            if(current_path[i]!=path[i]){extends=false;break;}
        if(new_game){
            search.reset_observed_history();search.lifecycle=ob::Search::RootLifecycleStats{};
            proofs.clear();failed_probes.clear();ponder_s=0;ponder_sims=0;
        }else if(!extends){
            // 撤回或改走分支时丢弃未来 MCTS 统计；NN 预测与 Exact TT 仍按完整状态独立复用。
            search.reset_observed_history();
        }else if(p.count>pos.count){
            // 候选展示不代表落子。只在完整自然历史已经确认后，登记实际走过的第一条边。
            // 此处也适用于对方在后台思考后落子，不假设双方必然轮流各走一步。
            ob::U64 edge=path[pos.count+1].first^pos.state;
            search.note_own_action(pos.state,pos.diff(),ob::first(edge));
        }
        search.root_sym=0;search.synchronize_real_root(p.state,p.diff());
        // 同一局面的重复 sync 直接保留 Ponder 树；未命中只新建当前真实根。
        int r=search.strict_tree_lookup(p.state,p.diff());
        if(r<0)r=search.create(p.state,p.diff());search.root=r;
        pos=p;current_path=std::move(path);initialized=true;
    }
    int safe_count()const{int n=0;ob::U64 f=b.full^pos.state;while(f){int e=ob::first(f);f&=f-1;n+=b.safe(pos.state,e);}return n;}
    void inherited(RunStats&st){
        int r=search.strict_tree_lookup(pos.state,pos.diff());if(r<0)return;
        st.inherited=search.tree[r].visits;double now=ob::seconds();
        bool refresh=reuse_state!=pos.state||reuse_diff!=pos.diff()||reuse_generation!=search.memory_tree_generation||now-reuse_count_time>=5.0;
        st.reused_nodes_cached=!refresh;
        if(refresh){
            vector<int> ids{r};vector<unsigned char> seen(search.tree.size(),0);seen[r]=1;
            for(size_t j=0;j<ids.size();j++)for(const auto&a:search.tree[ids[j]].edges)
                if(a.child>=0&&a.child<int(seen.size())&&!seen[a.child]){seen[a.child]=1;ids.push_back(a.child);}
            reuse_count=int(ids.size());reuse_state=pos.state;reuse_diff=pos.diff();
            reuse_generation=search.memory_tree_generation;reuse_count_time=now;
        }
        st.reused_nodes=reuse_count;
    }
    int mcts(double seconds,double hard,RunStats&st){
        if(seconds<=.0001||national_cancelled())return -1;
        int move=search.choose(pos.state,pos.diff(),seconds,0,hard);
        const auto&s=search.stats;st.simulations+=s.simulations;st.nn+=s.neural_evals;
        st.nn_s+=s.nn_s;st.mcts_s+=s.elapsed;st.exact_nodes+=s.exact_nodes;st.recycles+=s.recycles;
        st.twin_seeds+=s.twin_proof_seeds;st.twin_checks+=s.twin_proof_checks;
        st.twin_classes+=s.twin_class_builds;st.twin_class_hits+=s.twin_class_hits;st.twin_s+=s.twin_proof_s;
        if(move>=0&&((s.method!="clock_fallback"&&s.method!="nn_budget_fallback")||st.method=="fallback")){st.move=move;st.method=s.method;st.proven=s.proven;st.margin_exact=s.margin_exact&&s.exact_move_proven;st.exact_move_proven=s.exact_move_proven;}
        return move;
    }
    bool apply_proof(const ob::ExactResult&r,RunStats&st){
        st.root_lo=r.root_lo;st.root_hi=r.root_hi;
        if(!r.complete||r.move<0||r.move>=60||(pos.state>>r.move&1))return false;
        st.move=r.move;st.proven=true;st.margin_exact=r.margin_exact&&r.exact_move_proven;st.exact_move_proven=r.exact_move_proven;
        st.method=r.winning?"exact_win_witness":"exact_optimal";
        proofs[{pos.state,pos.diff()}]=r;return true;
    }
    void exact_probe(double sec,RunStats&st,bool pilot=false){
        if(sec<=.0001||national_cancelled())return;
        double begin=ob::seconds();auto r=search.exact.decide(pos.state,pos.diff(),sec);double wall=ob::seconds()-begin;++st.exact_trials;
        st.exact_nodes+=r.nodes;st.tt_hits+=r.hits;st.exact_s+=wall;if(pilot)st.pilot_s+=wall;
        apply_proof(r,st);
    }
    RootSignal root_signal()const{
        RootSignal z;int r=search.root;
        if(r<0||r>=int(search.tree.size()))return z;
        const auto&n=search.tree[r];if(n.state!=pos.state||n.diff!=pos.diff())return z;
        const ob::TreeEdge *a=nullptr,*c=nullptr;
        for(const auto&e:n.edges){if(!a||e.n>a->n){c=a;a=&e;}else if(!c||e.n>c->n)c=&e;}
        if(a){z.best=a->move;z.first=a->n;}
        if(c){z.second=c->n;if(a->n&&c->n)z.gap=fabs(a->sum/a->n-c->sum/c->n);}
        return z;
    }
    static bool unresolved(const RunStats&st){return !st.proven&&st.method!="forced_capture"&&!national_cancelled();}
    void mcts_until(double cumulative,double hard,RunStats&st){
        while(unresolved(st)){
            double remain=min(cumulative-st.mcts_s,hard-ob::seconds());
            if(remain<=max(.003,search.neural_reserve_s()*1.05))break;
            double before=ob::seconds();mcts(min(10.0,remain),hard,st);
            if(ob::seconds()-before<.001)break;
        }
    }
    void exact_until(double cumulative,double nn_left,double hard,RunStats&st){
        while(unresolved(st)){
            double remain=min(cumulative-st.exact_s,hard-ob::seconds()-max(0.0,nn_left));
            if(remain<=.003)break;
            double before=ob::seconds();exact_probe(min(20.0,remain),st);
            if(ob::seconds()-before<.001)break;
        }
    }
    RunStats run(double override_seconds,bool pondering){
        if(!initialized)throw runtime_error("sync required");
        if(!pondering&&pos.side!=pos.me)throw runtime_error("not engine turn");
        RunStats st;double begin=ob::seconds();st.budget=plan(override_seconds);
        if(pondering){bool can_probe=st.budget.eligible&&60-pos.count<=42;st.budget=TimePlan{};st.budget.total=max(.05,min(2.0,override_seconds));st.budget.recommended=st.budget.total;st.budget.eligible=can_probe;st.budget.exact=can_probe?min(.25,st.budget.total*.25):0;st.budget.pilot=st.budget.exact;st.budget.nn=st.budget.total-st.budget.exact;}
        st.target=st.budget.total;st.nn_target=st.budget.nn;st.exact_target=st.budget.exact;
        st.root_lo=-(b.B-pos.score[0]-pos.score[1]);st.root_hi=-st.root_lo;
        inherited(st);st.move=search.legal_fallback(pos.state);
        auto hit0=search.nn_cache_hits,miss0=search.nn_cache_misses;
        double hard=begin+st.target;
        if(pos.state==b.full){st.method="game_over";st.proven=true;st.margin_exact=true;st.move=-1;}
        else if(st.target<=.002)st.method="clock_fallback";
        else{
            auto proof=proofs.find({pos.state,pos.diff()});
            if(proof!=proofs.end())apply_proof(proof->second,st);
            if(unresolved(st)){
                int left=60-pos.count;bool eligible=left<=44&&(safe_count()<=24||left<=32);
                if(pondering){
                    // 后台算力保持免费，绝不伪造为我方900秒内已消耗时间。
                    if(st.budget.exact>0)exact_probe(st.budget.exact,st,true);
                    if(unresolved(st))mcts_until(st.mcts_s+max(0.0,hard-ob::seconds()),hard,st);
                }else if(!eligible){
                    // 至少搜索到建议预算，仅在候选仍竞争/此前明显省时的情况下用硬上限追加。
                    mcts_until(st.budget.recommended,hard,st);
                    RootSignal a=root_signal();st.soft_best=a.best;
                    bool close=a.first>0&&a.second>=a.first*.65&&a.gap<.06;
                    bool extend=close||st.budget.debt>max(10.0,st.budget.recommended*.20);
                    if(unresolved(st)&&extend){st.extended=true;mcts_until(st.mcts_s+max(0.0,hard-ob::seconds()),hard,st);}
                }else{
                    // 双预算：先备好合法NN候选，再短试探，后续Exact必须给NN保留余额。
                    double warm=min(5.0,st.budget.nn*.18);
                    mcts_until(warm,hard,st);
                    if(unresolved(st)){
                        int width=st.root_hi-st.root_lo;
                        exact_probe(min(st.budget.pilot,max(0.0,hard-ob::seconds())),st,true);
                        st.pilot_progress=st.proven||st.root_hi-st.root_lo<width;
                        double allow=st.budget.exact;
                        // 短试探没有严格界进展不是“不可解”证明，仅温和回收一部分预算。
                        if(!st.pilot_progress){double factor=left>=43?.60:left>=41?.75:.90;allow=max(st.exact_s,allow*factor);}
                        st.exact_target=allow;st.donated=max(0.0,st.budget.exact-allow);
                        st.nn_target=st.target-allow;
                        if(unresolved(st))mcts_until(st.nn_target*.65,hard,st);
                        if(unresolved(st))exact_until(allow,max(0.0,st.nn_target-st.mcts_s),hard,st);
                    }
                    if(unresolved(st))mcts_until(st.mcts_s+max(0.0,hard-ob::seconds()),hard,st);
                }
            }
        }
        st.cancelled=national_cancelled();st.elapsed=ob::seconds()-begin;
        st.nn_hits=search.nn_cache_hits-hit0;st.nn_misses=search.nn_cache_misses-miss0;
        if(pondering){ponder_s+=st.elapsed;ponder_sims+=st.simulations;}
        // 按完整根记录，不把重复请求、Ponder或被取消的工作当成新的正式用时。
        if(!pondering&&!st.cancelled&&!st.proven&&st.method!="forced_capture"&&st.budget.eligible&&st.exact_s>=10){
            bool found=false;for(auto&o:failed_probes)if(o.state==pos.state&&o.diff==pos.diff()){o.spent=max(o.spent,st.exact_s);found=true;break;}
            if(!found)failed_probes.push_back({pos.state,pos.diff(),60-pos.count,st.exact_s});
        }
        if(proofs.size()>65536)proofs.erase(proofs.begin());
        return st;
    }
    void show_plan(const Job&j,double cap)const{
        TimePlan t=plan(cap);cout<<"{\"id\":"<<j.id<<",\"ok\":true,\"planned_s\":"<<t.total
            <<",\"recommended_s\":"<<t.recommended<<",\"nn_mcts_budget_s\":"<<t.nn<<",\"root_exact_budget_s\":"<<t.exact
            <<",\"pilot_budget_s\":"<<t.pilot<<",\"emergency_reserve_s\":"<<t.emergency<<",\"output_guard_s\":"<<t.guard
            <<",\"forecast_solve_remaining\":"<<t.forecast_left<<",\"effective_weighted_horizon\":"<<t.horizon
            <<",\"planned_used_s\":"<<t.planned_used<<",\"progress_debt_s\":"<<t.debt<<",\"catchup_bonus_s\":"<<t.catchup
            <<",\"eligible\":"<<(t.eligible?"true":"false")<<"}"<<endl;
    }
    void result(const Job&j,const RunStats&st,bool pondering){
        int e=st.move;
        cout<<"{\"id\":"<<j.id<<",\"ok\":true,\"position_id\":"<<pos.version
            <<",\"cancelled\":"<<(st.cancelled?"true":"false")<<",\"ponder\":"<<(pondering?"true":"false")
            <<",\"response\":{\"x\":"<<(e>=0?b.x[e]:-1)<<",\"y\":"<<(e>=0?b.y[e]:-1)<<"},\"debug\":{"
            <<"\"build\":\"National15-v6-4GiB-KeepTree-FP32\",\"model_loaded\":true,\"method\":"<<jq(st.method)
            <<",\"recommended_s\":"<<st.budget.recommended<<",\"nn_mcts_budget_s\":"<<st.budget.nn<<",\"root_exact_budget_s\":"<<st.budget.exact
            <<",\"nn_mcts_target_after_pilot_s\":"<<st.nn_target<<",\"root_exact_target_after_pilot_s\":"<<st.exact_target
            <<",\"nn_mcts_elapsed_s\":"<<st.mcts_s<<",\"exact_budget_donated_s\":"<<st.donated<<",\"exact_trials\":"<<st.exact_trials
            <<",\"pilot_progress\":"<<(st.pilot_progress?"true":"false")<<",\"extended_to_hard_limit\":"<<(st.extended?"true":"false")
            <<",\"forecast_solve_remaining\":"<<st.budget.forecast_left<<",\"effective_weighted_horizon\":"<<st.budget.horizon
            <<",\"emergency_reserve_s\":"<<st.budget.emergency<<",\"output_guard_s\":"<<st.budget.guard
            <<",\"planned_used_s\":"<<st.budget.planned_used<<",\"progress_debt_s\":"<<st.budget.debt<<",\"catchup_bonus_s\":"<<st.budget.catchup
            <<",\"proven\":"<<(st.proven?"true":"false")<<",\"margin_exact\":"<<(st.margin_exact?"true":"false")
            <<",\"proof_kind\":"<<jq(!st.proven?"unproven":st.margin_exact?"exact_margin":"outcome_only")
            <<",\"exact_move_proven\":"<<(st.exact_move_proven?"true":"false")
            <<",\"tree_reuse_enabled\":true,\"twin_proof_enabled\":true,\"nn_cache_ways\":2"
            <<",\"nn_cache_entries\":"<<search.nn_predictions.slots.size()<<",\"nn_cache_bytes\":"<<search.nn_predictions.bytes()
            <<",\"model_source_id\":\""<<OB_NN_CHECKPOINT_ID_HEX<<"\""
            <<",\"max_nodes\":"<<search.max_nodes<<",\"retain_game_tree\":true"
            <<",\"exact_tt_entries\":"<<search.exact.tt.size()<<",\"exact_tt_bytes\":"<<search.exact.tt.size()*sizeof(ob::Entry)
            <<",\"memory_budget_bytes\":"<<search.memory_budget_bytes<<",\"memory_soft_bytes\":"<<search.memory_soft_bytes<<",\"memory_hard_bytes\":"<<search.memory_hard_bytes
            <<",\"memory_accounted_bytes\":"<<search.accounted_memory_bytes()<<",\"memory_process_sample_bytes\":"<<search.memory_process_bytes
            <<",\"memory_measurement\":"<<jq(national_memory::measurement())<<",\"memory_peak_observed_bytes\":"<<search.memory_peak_bytes
            <<",\"tree_edge_capacity_bytes\":"<<search.edge_capacity_bytes<<",\"tree_memory_generation\":"<<search.memory_tree_generation
            <<",\"memory_samples\":"<<search.memory_samples<<",\"memory_reclaims\":"<<search.memory_reclaims<<",\"memory_pruned_nodes\":"<<search.memory_pruned_nodes
            <<",\"memory_frontier_reclaims\":"<<search.memory_frontier_reclaims<<",\"memory_oom_events\":"<<search.memory_oom_events
            <<",\"reused_nodes_cached\":"<<(st.reused_nodes_cached?"true":"false")
            <<",\"twin_proof_seeds\":"<<st.twin_seeds<<",\"twin_proof_checks\":"<<st.twin_checks
            <<",\"twin_class_builds\":"<<st.twin_classes<<",\"twin_class_hits\":"<<st.twin_class_hits<<",\"twin_proof_s\":"<<st.twin_s
            <<",\"tree_syncs\":"<<search.lifecycle.switches<<",\"tree_direct_hits\":"<<search.lifecycle.direct_hits
            <<",\"tree_transposition_hits\":"<<search.lifecycle.transposition_hits<<",\"tree_misses\":"<<search.lifecycle.misses
            <<",\"tree_first_step_hits\":"<<search.lifecycle.first_step_hits<<",\"tree_second_step_hits\":"<<search.lifecycle.second_step_hits
            <<",\"tree_two_ply_verified\":"<<search.lifecycle.two_ply_verified<<",\"tree_path_fallbacks\":"<<search.lifecycle.path_fallbacks
            <<",\"tree_sweeps\":"<<search.lifecycle.sweeps<<",\"tree_swept_nodes\":"<<search.lifecycle.swept_nodes
            <<",\"planned_s\":"<<st.target<<",\"elapsed_s\":"<<st.elapsed<<",\"bank_before_s\":"<<pos.bank
            <<",\"bank_after_search_s\":"<<max(0.0,pos.bank-st.elapsed)<<",\"safe\":"<<safe_count()<<",\"remaining_edges\":"<<60-pos.count
            <<",\"root_visits_inherited\":"<<st.inherited<<",\"reused_nodes\":"<<st.reused_nodes<<",\"simulations_new\":"<<st.simulations
            <<",\"neural_evals\":"<<st.nn<<",\"nn_cache_hits\":"<<st.nn_hits<<",\"nn_cache_misses\":"<<st.nn_misses
            <<",\"nn_cache_hits_total\":"<<search.nn_cache_hits<<",\"nn_cache_evictions\":"<<search.nn_cache_evictions
            <<",\"nn_seconds\":"<<st.nn_s<<",\"nn_backend\":"<<jq(net.backend_name())
            <<",\"root_exact_s\":"<<st.exact_s<<",\"pilot_s\":"<<st.pilot_s<<",\"exact_nodes\":"<<st.exact_nodes<<",\"tt_hits\":"<<st.tt_hits
            <<",\"root_lo\":"<<st.root_lo<<",\"root_hi\":"<<st.root_hi<<",\"tree_nodes\":"<<search.tree.size()<<",\"tree_recycles\":"<<st.recycles
            <<",\"ponder_wall_s_total\":"<<ponder_s<<",\"ponder_simulations_total\":"<<ponder_sims<<",\"initialization_s\":"<<initialization_s;
        int r=search.root;if(r>=0&&r<int(search.tree.size())&&search.tree[r].state==pos.state&&search.tree[r].diff==pos.diff()){
            cout<<",\"root_visits_total\":"<<search.tree[r].visits<<",\"root_candidates\":[";
            bool first=true;for(auto&a:search.tree[r].edges){if(!first)cout<<',';first=false;cout<<"{\"x\":"<<b.x[a.move]<<",\"y\":"<<b.y[a.move]<<",\"n\":"<<a.n<<",\"q\":"<<(a.n?a.sum/a.n:0)<<",\"prior\":"<<a.prior<<'}';}cout<<']';
        }
        cout<<"}}"<<endl;
    }
};
// The existing launcher passes the old triple explicitly; upgrade exactly that preset.
// Custom resource combinations stay explicit. --respect-resource-args disables migration.
static bool national_upgrade_legacy_resources(int&ttmb,size_t&nodes,size_t&cache,bool respect){
    if(!respect&&ttmb==128&&nodes==300000&&cache==262144){ttmb=1024;nodes=1000000;cache=1048576;return true;}
    return false;
}
#ifndef NATIONAL15_NO_MAIN
int main(int argc,char**argv){
    ios::sync_with_stdio(false);cin.tie(nullptr);cout<<fixed<<setprecision(6);
    string model="data/weights.bin";int ttmb=1024;size_t nodes=1000000,cache=1048576;bool respect_resource_args=false;
    for(int i=1;i<argc;i++){string a=argv[i];if(a=="--model"&&i+1<argc)model=argv[++i];else if(a=="--ttmb"&&i+1<argc)ttmb=stoi(argv[++i]);else if(a=="--nodes"&&i+1<argc)nodes=stoull(argv[++i]);else if(a=="--cache-entries"&&i+1<argc)cache=stoull(argv[++i]);else if(a=="--respect-resource-args")respect_resource_args=true;else return 2;}
    if(ttmb<8||ttmb>2048||nodes<1000||nodes>4000000||cache<1024||cache>4194304)return 2;
    bool upgraded_legacy_resources=national_upgrade_legacy_resources(ttmb,nodes,cache,respect_resource_args);
    try{
        init_map();LateExact::ensure_init();
        NationalEngine engine(ttmb,nodes,cache);
        if(!engine.load(model)){cerr<<"Missing or invalid KGCKPT03 weights: "<<model<<endl;return 5;}
        cout<<"{\"id\":0,\"ok\":true,\"ready\":true,\"model_loaded\":true,\"build\":\"National15-v6-4GiB-KeepTree-FP32\",\"initialization_s\":"<<engine.initialization_s
            <<",\"model_source_id\":\""<<OB_NN_CHECKPOINT_ID_HEX<<"\""
            <<",\"max_nodes\":"<<nodes<<",\"nn_cache_entries\":"<<engine.search.nn_predictions.slots.size()
            <<",\"exact_tt_bytes\":"<<engine.search.exact.tt.size()*sizeof(ob::Entry)
            <<",\"memory_budget_bytes\":"<<engine.search.memory_budget_bytes
            <<",\"legacy_capacity_promoted\":"<<(upgraded_legacy_resources?"true":"false")<<"}"<<endl;
        thread reader(reader_loop);
        while(true){
            Job j;{unique_lock<mutex> guard(queue_mutex);while(jobs.empty()&&!input_ended)queue_cv.wait(guard);if(jobs.empty())break;j=jobs.front();jobs.pop_front();}
            national_active_epoch=j.epoch;
            try{
                istringstream in(j.text);string cmd;in>>cmd;
                if(cmd=="quit"){cout<<"{\"id\":"<<j.id<<",\"ok\":true}"<<endl;break;}
                if(cmd=="sync"){engine.sync(in);cout<<"{\"id\":"<<j.id<<",\"ok\":true,\"position_id\":"<<engine.pos.version<<",\"turn\":"<<engine.pos.side<<",\"scores\":["<<engine.pos.score[0]<<','<<engine.pos.score[1]<<"]}"<<endl;}
                else if(cmd=="plan"){double cap=0;in>>cap;if(!engine.initialized||!isfinite(cap)||cap<0||cap>180)throw runtime_error("invalid plan request");engine.show_plan(j,cap);}
                else if(cmd=="go"||cmd=="ponder"){
                    double sec=0;in>>sec;if(!isfinite(sec)||sec<0||sec>900)throw runtime_error("invalid time override");
                    if(cmd=="go")cout<<"{\"id\":"<<j.id<<",\"event\":\"started\",\"planned_s\":"<<engine.allocation(sec)<<",\"position_id\":"<<engine.pos.version<<"}"<<endl;
                    auto st=engine.run(sec,cmd=="ponder");engine.result(j,st,cmd=="ponder");
                }else if(cmd=="stop")cout<<"{\"id\":"<<j.id<<",\"ok\":true,\"stopped\":true}"<<endl;
                else throw runtime_error("unknown command");
            }catch(const exception&e){cout<<"{\"id\":"<<j.id<<",\"ok\":false,\"error\":"<<jq(e.what())<<"}"<<endl;}
        }
        if(reader.joinable())reader.join();
    }catch(const exception&e){cerr<<e.what()<<endl;return 4;}
    return 0;
}

#endif
