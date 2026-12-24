// SPDX-License-Identifier: Apache-2.0
// kernel id -> instance; GO(kernel, Args) starts it with the includer's launch mechanism
#define GO_DENSE(K, A)  switch (type) { case VT_Q6_K: GO((K<VT_Q6_K, true>), A); break; case VT_Q8_0: GO((K<VT_Q8_0, true>), A); break; \
                                        case VT_BF16: GO((K<VT_BF16, true>), A); break; case VT_F16: GO((K<VT_F16, true>), A); break; \
                                        case VT_F32: GO((K<VT_F32, true>), A); break; default: bad = true; }
#define GO_EXPERT(K, A) switch (type) { case VT_IQ2_XXS: GO((K<VT_IQ2_XXS, false>), A); break; case VT_IQ2_XS: GO((K<VT_IQ2_XS, false>), A); break; \
                                        case VT_IQ2_S: GO((K<VT_IQ2_S, false>), A); break; case VT_IQ3_XXS: GO((K<VT_IQ3_XXS, false>), A); break; \
                                        case VT_IQ3_S: GO((K<VT_IQ3_S, false>), A); break; case VT_MXFP4: GO((K<VT_MXFP4, false>), A); break; \
                                        default: bad = true; }
#define GO_ANY(K, A) if (il) { GO_DENSE(K, A) } else { GO_EXPERT(K, A) }
bool bad = false;
switch (k) {
    case KN_MATVEC:   GO_ANY(k_matvec, MatvecArgs) break;
    case KN_GATEUP:   GO_ANY(k_gateup, GateUpArgs) break;
    case KN_DOWN:     GO_ANY(k_down, DownArgs) break;
    case KN_DEQ:      GO_ANY(k_deq, DeqArgs) break;
    case KN_ACT:      GO((k_act), ActArgs); break;
    case KN_HCPOST:   GO((k_hcpost), HcPostArgs); break;
    case KN_HCFIN:    GO((k_hcfin), HcFinArgs); break;
    case KN_ENGRAM:   GO((k_engram), EngramArgs); break;
    case KN_PREP:     GO((k_prep), PrepArgs); break;
    case KN_COMP1:    GO((k_comp1), CompressArgs); break;
    case KN_COMP2:    GO((k_comp2), CompressArgs); break;
    case KN_SCORE:    GO((k_score), ScoreArgs); break;
    case KN_TOPK:     GO((k_topk), TopkArgs); break;
    case KN_ATTN_P:   GO((k_attn_p), AttnArgs); break;
    case KN_ATTN_V:   GO((k_attn_v), AttnArgs); break;
    case KN_GATHER:   GO((k_gather), GatherArgs); break;
    case KN_GEMM:     switch (type) { case 1: GO((k_gemm<1, 2>), GemmArgs); break; case 2: GO((k_gemm<2, 2>), GemmArgs); break;
                                      case 4: GO((k_gemm<4, 1>), GemmArgs); break; default: bad = true; } break;
    case KN_ROPE:     GO((k_rope), RopeArgs); break;
    case KN_FILL:     GO((k_fill), FillArgs); break;
    case KN_ADD:      GO((k_add), AddArgs); break;
    case KN_ROWS:     GO((k_rows), RowsArgs); break;
    case KN_EMBED:    GO((k_embed), EmbedArgs); break;
    case KN_VNORM:    GO((k_vnorm), VNormArgs); break;
    case KN_VQKV:     GO((k_vqkv), VQkvArgs); break;
    case KN_VATTN:    GO((k_vattn), VAttnArgs); break;
    default: bad = true;
}
KIRA_CHECK(!bad, "no GPU kernel %d for type %d", (int) k, type);
#undef GO_ANY
#undef GO_EXPERT
#undef GO_DENSE
