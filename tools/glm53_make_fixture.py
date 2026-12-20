#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Create a small synthetic GLM-5.3 checkpoint fixture for tests/test_glm53_gpu.cpp.

Pure stdlib: writes one safetensors shard plus config.json. The tensor values are deterministic,
finite, and deliberately small; the fixture exercises the real engine paths, not model quality.
"""
import json
import math
import os
import struct
import sys
from pathlib import Path

H = 512
VOCAB = 512
LAYERS = 4
DI = 1024
MI = 256
E = 16
ETOP = 4
AH = 4
QK = 256
VV = 256
QL = 256
KL = 512
LH = 4
LD = 128
QD = LH * LD
IH = 32
ID = 128

class Lcg:
    def __init__(self, seed=123456789):
        self.x = seed
    def f(self, lo=-0.025, hi=0.025):
        self.x = (1103515245 * self.x + 12345) & 0x7fffffff
        u = self.x / 0x80000000
        return lo + (hi - lo) * u

def bf16(x):
    return struct.pack('<I', struct.pack('<f', x))[2:4]  # low bytes of big-endian word ordering

def bf16_bytes(vals):
    return b''.join(struct.pack('<H', struct.unpack('<I', struct.pack('<f', v))[0] >> 16) for v in vals)

def f16_bytes(vals):
    return b''.join(struct.pack('<e', v) for v in vals)

def f32_bytes(vals):
    return b''.join(struct.pack('<f', v) for v in vals)

def randn(rng, n, scale=0.018):
    return [rng.f(-scale, scale) for _ in range(n)]

def write_safetensors(path, tensors):
    blobs = {}
    off = 0
    for name, (dtype, shape, data) in sorted(tensors.items()):
        blobs[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    header = json.dumps(blobs, separators=(',', ':')).encode()
    pad = (8 - (len(header) % 8)) % 8
    header += b' ' * pad
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(header)))
        f.write(header)
        for name, (_, _, data) in sorted(tensors.items()):
            f.write(data)

def add_bf(t, rng, name, shape, scale=0.018, ones=False):
    n = math.prod(shape)
    vals = [1.0] * n if ones else randn(rng, n, scale)
    t[name] = ('BF16', shape, bf16_bytes(vals))

def add_f16(t, rng, name, shape, scale=0.018, ones=False):
    n = math.prod(shape)
    vals = [1.0] * n if ones else randn(rng, n, scale)
    t[name] = ('F16', shape, f16_bytes(vals))

def add_f32(t, rng, name, shape, scale=0.018, ones=False, zeros=False):
    n = math.prod(shape)
    vals = [0.0] * n if zeros else ([1.0] * n if ones else randn(rng, n, scale))
    t[name] = ('F32', shape, f32_bytes(vals))

def add_fp8_linear(t, name, N, K):
    # e4m3 1.0 is 0x38. Unit block scales make this a deterministic finite matrix.
    t[name + '.weight'] = ('F8_E4M3', [N, K], bytes([0x38]) * (N * K))
    t[name + '.weight_scale_inv'] = ('F32', [(N + 127)//128, (K + 127)//128],
                                     f32_bytes([1.0] * (((N + 127)//128) * ((K + 127)//128))))

def add_exl3_linear(t, name, N, K):
    z = 32  # bits2=4; every bit pattern is a syntactically valid trellis stream
    t[name + '.suh'] = ('F16', [K], f16_bytes([1.0] * K))
    t[name + '.svh'] = ('F16', [N], f16_bytes([1.0] * N))
    t[name + '.mul1'] = ('I32', [], struct.pack('<i', 1))
    t[name + '.trellis'] = ('I16', [K//16, N//16, z], b'\0\0' * ((K//16) * (N//16) * z))

def add_linear(t, rng, name, N, K, exl3, fp8=True):
    if exl3:
        add_exl3_linear(t, name, N, K)
    elif fp8:
        add_fp8_linear(t, name, N, K)
    else:
        add_bf(t, rng, name + '.weight', [N, K])

def config(exl3):
    kda=[0,1,2]; full=[3]
    q = ({'quant_method':'exl3','version':'1.7.1','head_bits':6,'codebook':'mul1','avg_bits':4.0} if exl3 else
         {'fmt':'e4m3','activation_scheme':'dynamic','weight_block_size':[128,128],'modules_to_not_convert':[]})
    return {
      'architectures':['Glm5NextForConditionalGeneration'], 'model_type':'glm5_next', 'quantization_config':q,
      'text_config':{
        'model_type':'glm5_next_text','vocab_size':VOCAB,'hidden_size':H,'intermediate_size':DI,
        'moe_intermediate_size':MI,'num_hidden_layers':LAYERS,'num_attention_heads':AH,'num_key_value_heads':AH,
        'q_lora_rank':QL,'kv_lora_rank':KL,'qk_head_dim':QK,'qk_nope_head_dim':QK,'qk_rope_head_dim':0,
        'v_head_dim':VV,'mla_use_nope':True,'max_position_embeddings':4096,'rms_norm_eps':1e-5,
        'num_nextn_predict_layers':0 if exl3 else 1,'eos_token_id':[500,501],
        'layer_types':['linear_attention','linear_attention','linear_attention','deepseek_sparse_attention'],
        'mlp_layer_types':['dense','dense','dense','sparse'],
        'indexer_types':['full','full','full','full'],
        'linear_attn_config':{'num_heads':LH,'head_dim':LD,'short_conv_kernel_size':4,'gate_lower_bound':-5.0,
                              'kda_layers':kda,'full_attn_layers':full},
        'index_n_heads':IH,'index_head_dim':ID,'index_topk':2048,'index_kpool':4,
        'index_kpool_compress':True,'index_kpool_always_select_tail':True,'index_share_for_mtp_iteration':True,
        'indexer_rope_interleave':True,'first_k_dense_replace':3,'n_shared_experts':1,'n_routed_experts':E,
        'num_experts_per_tok':ETOP,'n_group':1,'topk_group':1,'norm_topk_prob':True,'routed_scaling_factor':2.5,
        'swiglu_limit':10.0,'scoring_func':'sigmoid','topk_method':'noaux_tc','hidden_act':'silu',
        'mhc':True,'hc_mult':4,'hc_sinkhorn_iters':20,'hc_eps':1e-6}}

def build(out, exl3):
    rng = Lcg(991 if exl3 else 77)
    t = {}
    root = 'model.language_model.'
    add_bf(t, rng, root+'embed_tokens.weight', [VOCAB,H], 0.04)
    add_bf(t, rng, root+'norm.weight', [H], ones=True)
    if exl3: add_exl3_linear(t, 'lm_head', VOCAB, H)
    else: add_bf(t, rng, 'lm_head.weight', [VOCAB,H], 0.025)
    aux = f16_bytes if exl3 else bf16_bytes
    auxdtype = 'F16' if exl3 else 'BF16'
    def add_aux(name, shape, scale=0.018, ones=False):
        n=math.prod(shape); vals=[1.0]*n if ones else randn(rng,n,scale)
        t[name]=(auxdtype,shape,aux(vals))
    for l in range(LAYERS):
        lp = root + f'layers.{l}.'
        add_bf(t,rng,lp+'input_layernorm.weight',[H],ones=True)
        add_bf(t,rng,lp+'post_attention_layernorm.weight',[H],ones=True)
        rows=(2+4)*4
        for hc in ['attn','ffn']:
            add_f32(t,rng,lp+f'hc_{hc}_base',[rows],zeros=True)
            add_f32(t,rng,lp+f'hc_{hc}_scale',[3],ones=True)
            # The FP8 checkpoint stores hc fn BF16 while the EXL3 export keeps it F32 (both verified
            # against the live safetensors headers); base/scale are F32 in both.
            if exl3: add_f32(t,rng,lp+f'hc_{hc}_fn',[rows,4*H],0.004)
            else: add_bf(t,rng,lp+f'hc_{hc}_fn',[rows,4*H],0.004)
        ap=lp+'self_attn.'
        if l < 3:
            if exl3:
                add_exl3_linear(t,ap+'qkv_proj',3*QD,H)
                add_bf(t,rng,ap+'conv1d.weight',[3*QD,1,4],0.05)
            else:
                for x in 'qkv':
                    add_bf(t,rng,ap+x+'_proj.weight',[QD,H],0.025)
                    add_bf(t,rng,ap+x+'_conv1d.weight',[QD,1,4],0.05)
            add_aux(ap+'f_a_proj.weight',[LD,H])
            add_aux(ap+'f_b_proj.weight',[QD,LD])
            add_aux(ap+'g_a_proj.weight',[LD,H])
            add_aux(ap+'g_b_proj.weight',[QD,LD])
            add_aux(ap+'b_proj.weight',[LH,H])
            add_f32(t,rng,ap+'dt_bias',[QD],0.01)
            add_f32(t,rng,ap+'A_log',[LH],0.01)
            add_bf(t,rng,ap+'o_norm.weight',[LD],ones=True)
            add_linear(t,rng,ap+'o_proj',H,QD,exl3,fp8=False)
        else:
            add_linear(t,rng,ap+'q_a_proj',QL,H,exl3,fp8=True)
            add_linear(t,rng,ap+'q_b_proj',AH*QK,QL,exl3,fp8=True)
            add_linear(t,rng,ap+'kv_a_proj_with_mqa',KL,H,exl3,fp8=True)
            add_linear(t,rng,ap+'o_proj',H,AH*VV,exl3,fp8=True)
            add_bf(t,rng,ap+'q_a_layernorm.weight',[QL],ones=True)
            add_bf(t,rng,ap+'kv_a_layernorm.weight',[KL],ones=True)
            add_aux(ap+'kv_b_proj.weight',[AH*(QK+VV),KL],0.012)
            ip=ap+'indexer.'
            if exl3: add_exl3_linear(t,ip+'wq_b',IH*ID,QL)
            else: add_bf(t,rng,ip+'wq_b.weight',[IH*ID,QL],0.02)
            add_aux(ip+'wk.weight',[ID,H],0.02)
            add_aux(ip+'k_norm.weight',[ID],ones=True)
            # LayerNorm bias is zero in the fixture.
            n=ID; vals=[0.0]*n; t[ip+'k_norm.bias']=(auxdtype,[ID],aux(vals))
            add_aux(ip+'weights_proj.weight',[IH,H],0.02)
            # APE is BF16 in the FP8 checkpoint and F32 in the EXL3 export (verified in the live headers).
            if exl3: add_f32(t,rng,ip+'index_kpool_compress_ape',[4,ID],0.01)
            else: add_bf(t,rng,ip+'index_kpool_compress_ape',[4,ID],0.01)
            add_aux(ip+'index_kpool_compress_gate',[ID,H],0.015)
        mp=lp+'mlp.'
        if l < 3:
            add_linear(t,rng,mp+'gate_proj',DI,H,exl3,fp8=True)
            add_linear(t,rng,mp+'up_proj',DI,H,exl3,fp8=True)
            add_linear(t,rng,mp+'down_proj',H,DI,exl3,fp8=True)
        else:
            add_aux(mp+'gate.weight',[E,H],0.02)
            add_f32(t,rng,mp+'gate.e_score_correction_bias',[E],zeros=True)
            sp=mp+'shared_experts.'
            add_linear(t,rng,sp+'gate_proj',MI,H,exl3,fp8=True)
            add_linear(t,rng,sp+'up_proj',MI,H,exl3,fp8=True)
            add_linear(t,rng,sp+'down_proj',H,MI,exl3,fp8=True)
            for e in range(E):
                ep=mp+f'experts.{e}.'
                add_linear(t,rng,ep+'gate_proj',MI,H,exl3,fp8=True)
                add_linear(t,rng,ep+'up_proj',MI,H,exl3,fp8=True)
                add_linear(t,rng,ep+'down_proj',H,MI,exl3,fp8=True)
    if not exl3:
        # MTP block tensors are part of the official FP8 checkpoint contract. The current engine validates them;
        # the GPU test checks schema discovery even while drafting remains gated off.
        lp=root+f'layers.{LAYERS}.'
        add_bf(t,rng,lp+'eh_proj.weight',[H,2*H],0.02)
        add_bf(t,rng,lp+'enorm.weight',[H],ones=True)
        add_bf(t,rng,lp+'hnorm.weight',[H],ones=True)
        add_bf(t,rng,lp+'shared_head.norm.weight',[H],ones=True)
        add_bf(t,rng,lp+'input_layernorm.weight',[H],ones=True)
        add_bf(t,rng,lp+'post_attention_layernorm.weight',[H],ones=True)
        ap=lp+'self_attn.'
        for name,N,K in [('q_a_proj',QL,H),('q_b_proj',AH*QK,QL),('kv_a_proj_with_mqa',KL,H),('o_proj',H,AH*VV)]:
            add_fp8_linear(t,ap+name,N,K)
        add_bf(t,rng,ap+'q_a_layernorm.weight',[QL],ones=True)
        add_bf(t,rng,ap+'kv_a_layernorm.weight',[KL],ones=True)
        add_bf(t,rng,ap+'kv_b_proj.weight',[AH*(QK+VV),KL],0.012)
        ip=ap+'indexer.'
        add_bf(t,rng,ip+'wq_b.weight',[IH*ID,QL],0.02)
        add_bf(t,rng,ip+'wk.weight',[ID,H],0.02)
        add_bf(t,rng,ip+'k_norm.weight',[ID],ones=True)
        n=ID; vals=[0.0]*n; t[ip+'k_norm.bias']=('BF16',[ID],bf16_bytes(vals))
        add_bf(t,rng,ip+'weights_proj.weight',[IH,H],0.02)
        add_bf(t,rng,ip+'index_kpool_compress_ape',[4,ID],0.01)
        add_bf(t,rng,ip+'index_kpool_compress_gate',[ID,H],0.015)
        mp=lp+'mlp.'
        add_bf(t,rng,mp+'gate.weight',[E,H],0.02)
        add_f32(t,rng,mp+'gate.e_score_correction_bias',[E],zeros=True)
        sp=mp+'shared_experts.'
        for name,N,K in [('gate_proj',MI,H),('up_proj',MI,H),('down_proj',H,MI)]: add_fp8_linear(t,sp+name,N,K)
        for e in range(E):
            ep=mp+f'experts.{e}.'
            for name,N,K in [('gate_proj',MI,H),('up_proj',MI,H),('down_proj',H,MI)]: add_fp8_linear(t,ep+name,N,K)
    os.makedirs(out,exist_ok=True)
    Path(out,'config.json').write_text(json.dumps(config(exl3),indent=2))
    write_safetensors(Path(out,'model.safetensors'),t)
    print(f'wrote {out}: {len(t)} tensors, {Path(out,"model.safetensors").stat().st_size/2**20:.2f} MiB')

if __name__ == '__main__':
    if len(sys.argv) not in (2,3) or (len(sys.argv)==3 and sys.argv[2] not in ('fp8','exl3')):
        print('usage: glm53_make_fixture.py OUT_DIR [fp8|exl3]', file=sys.stderr); sys.exit(2)
    build(sys.argv[1], len(sys.argv)==3 and sys.argv[2]=='exl3')
