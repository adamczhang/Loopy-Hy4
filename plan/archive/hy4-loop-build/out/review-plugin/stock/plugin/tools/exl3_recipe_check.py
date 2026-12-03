#!/usr/bin/env python3
"""exl3_recipe_check.py -- check an exl3 recipe against a level directory and a checkpoint.

Reads the level's and the checkpoint's model.safetensors.index.json, expands each recipe rule to
the source tensor names the code reads, prints how many tensors each rule takes, and lists every
tensor nothing takes. CPU only, standard library only; run with `python3 -B -I`.

Supports all four layouts:
- qwen35 (Ornith / Qwen3.5): model.language_model.layers.<L>, mtp.layers.0, draft.*, and
  model.visual.* (including deepstack_merger_list.*).
- ling (Ling-3.0 / LingSante): model.layers.<L>, model.word_embeddings.weight,
  model.layers.<n_layers>.* MTP weights, model.visual.*, and linear_proj.*.
- nemotronh (Nemotron-H / Bolt 74B-A9B): language_model.backbone.layers.<L>.mixer.*
  (or backbone.layers.<L>.mixer.*), language_model.lm_head / lm_head,
  vision_model.radio_model.* + mlp1.*, and draft.lilicorr.*.
- ricursive (Ripple-65B-Preview): model.layers.<L>.self_attn.*, model.embed_tokens.weight,
  model.norm.weight, lm_head.weight, and optional draft.*.
"""
import json
import os
import re
import sys

PRE = "model.language_model.layers"
LING_PRE = "model.layers"
NH_PRES = ("language_model.backbone.layers", "backbone.layers")
NH_BASE_PRES = ("language_model.backbone", "backbone")
NH_HEADS = ("language_model.lm_head", "lm_head")
RICURSIVE_PRE = "model.layers"

# exl3i stems -> level projection names (plugins/exl3quant/exl3_quant.cpp).
EXL3_STEMS = {
    "attn_qg":           ["self_attn.q_proj"],
    "attn_k":            ["self_attn.k_proj"],
    "attn_v":            ["self_attn.v_proj"],
    "attn_output":       ["self_attn.o_proj"],
    "ffn_gate_up_shexp": ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
    "ffn_down_shexp":    ["mlp.shared_expert.down_proj"],
    "ssm_qkv":           ["linear_attn.in_proj_qkv"],
    "ssm_z":             ["linear_attn.in_proj_z"],
    "ssm_out":           ["linear_attn.out_proj"],
    "ssm_ab":            ["linear_attn.in_proj_ab"],
}
EXL3_STEMS_MTP = ("attn_qg", "attn_k", "attn_v", "attn_output",
                  "ffn_gate_up_shexp", "ffn_down_shexp")

EXL3_STEMS_LING = {
    "attn_qkvfg":        ["attention.qkvfg_proj", "attention.qkv_proj",
                          "attention.f_proj", "attention.g_proj"],
    "attn_qkv":          ["attention.qkv_proj"],
    "attn_fg":           ["attention.f_proj", "attention.g_proj"],
    "attn_q":            ["attention.q_proj"],
    "attn_q_a":          ["attention.q_a_proj"],
    "attn_q_b":          ["attention.q_b_proj"],
    "attn_forget":       ["attention.f_proj"],
    "attn_gate":         ["attention.g_proj"],
    "attn_output":       ["attention.o_proj", "attention.dense"],
    "ffn_gate_up":       ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_down":          ["mlp.down_proj"],
    "ffn_gate_up_shexp": ["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj",
                          "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"],
    "ffn_down_shexp":    ["mlp.shared_experts.down_proj", "mlp.shared_expert.down_proj"],
}

EXL3_STEMS_NEMOTRONH = {
    "ssm_in_z":       ["mixer.in_proj_z", "mixer.in_proj"],
    "ssm_in_xbc":     ["mixer.in_proj_xbc", "mixer.in_proj"],
    "ssm_dt":         ["mixer.in_proj_dt", "mixer.in_proj"],
    "ssm_out":        ["mixer.out_proj"],
    "attn_q":         ["mixer.q_proj"],
    "attn_k":         ["mixer.k_proj"],
    "attn_v":         ["mixer.v_proj"],
    "attn_output":    ["mixer.o_proj"],
    "attn_o":         ["mixer.o_proj"],
    "attn_out":       ["mixer.o_proj"],
    "ffn_latent_in":  ["mixer.fc1_latent_proj"],
    "ffn_latent_out": ["mixer.fc2_latent_proj"],
    "ffn_up_shexp":   ["mixer.shared_experts.up_proj"],
    "ffn_down_shexp": ["mixer.shared_experts.down_proj"],
}

EXL3_STEMS_RICURSIVE = {
    "attn_q":      ["self_attn.q_proj"],
    "attn_k":      ["self_attn.k_proj"],
    "attn_v":      ["self_attn.v_proj"],
    "attn_gate":   ["self_attn.g_proj"],
    "attn_g":      ["self_attn.g_proj"],
    "attn_output": ["self_attn.o_proj"],
    "attn_o":      ["self_attn.o_proj"],
    "ffn_gate_up": ["mlp.gate_proj", "mlp.up_proj"],
    "ffn_gate":    ["mlp.gate_proj"],
    "ffn_up":      ["mlp.up_proj"],
    "ffn_down":    ["mlp.down_proj"],
}

EXL3_EXPERTS = {
    "ffn_gate_up_exps": ["mlp.experts.*.gate_proj", "mlp.experts.*.up_proj"],
    "ffn_down_exps":    ["mlp.experts.*.down_proj"],
}

EXL3_EXPERTS_NEMOTRONH = {
    "ffn_up_exps":   ["mixer.experts.*.up_proj"],
    "ffn_down_exps": ["mixer.experts.*.down_proj"],
}

# rtn / cast mappings -> checkpoint tensor names (qwen35_exl3, bailing_exl3, nemotronh_exl3).
CKPT_MAP = {
    "token_embd.weight":         ["model.language_model.embed_tokens.weight"],
    "output_norm.weight":        ["model.language_model.norm.weight"],
    "attn_norm.weight":          [PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":           [PRE + ".*.post_attention_layernorm.weight"],
    "ssm_norm.weight":           [PRE + ".*.linear_attn.norm.weight"],
    "attn_q_norm.weight":        [PRE + ".*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        [PRE + ".*.self_attn.k_norm.weight"],
    "ssm_conv1d.weight":         [PRE + ".*.linear_attn.conv1d.weight"],
    "ssm_a_log":                 [PRE + ".*.linear_attn.A_log"],
    "ssm_dt.bias":               [PRE + ".*.linear_attn.dt_bias"],
    "ssm_a.weight":              [PRE + ".*.linear_attn.in_proj_a.weight"],
    "ssm_b.weight":              [PRE + ".*.linear_attn.in_proj_b.weight"],
    "ffn_gate_inp.weight":       [PRE + ".*.mlp.gate.weight"],
    "ffn_gate_up_shexp.weight":  [PRE + ".*.mlp.shared_expert.gate_proj.weight",
                                  PRE + ".*.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     [PRE + ".*.mlp.shared_expert.down_proj.weight"],
    "ffn_gate_shexp.weight":     [PRE + ".*.mlp.shared_expert_gate.weight"],
}

CKPT_MAP_LING = {
    "token_embd.weight":         ["model.word_embeddings.weight"],
    "output_norm.weight":        ["model.norm.weight"],
    "attn_norm.weight":          [LING_PRE + ".*.input_layernorm.weight"],
    "ffn_norm.weight":           [LING_PRE + ".*.post_attention_layernorm.weight"],
    "attn_beta.weight":          [LING_PRE + ".*.attention.b_proj.weight"],
    "ssm_conv.weight":           [LING_PRE + ".*.attention.q_conv1d.weight",
                                  LING_PRE + ".*.attention.k_conv1d.weight",
                                  LING_PRE + ".*.attention.v_conv1d.weight"],
    "ssm_a":                     [LING_PRE + ".*.attention.A_log"],
    "ssm_dt_bias":               [LING_PRE + ".*.attention.dt_bias"],
    "ssm_norm.weight":           [LING_PRE + ".*.attention.o_norm.weight"],
    "attn_q_a_norm.weight":      [LING_PRE + ".*.attention.q_a_layernorm.weight"],
    "attn_kv_a.weight":          [LING_PRE + ".*.attention.kv_a_proj_with_mqa.weight"],
    "attn_kv_a_norm.weight":     [LING_PRE + ".*.attention.kv_a_layernorm.weight"],
    "attn_kv_b.weight":          [LING_PRE + ".*.attention.kv_b_proj.weight"],
    "attn_head_gate.weight":     [LING_PRE + ".*.attention.g_proj.weight"],
    "glm_router.weight":         [LING_PRE + ".*.mlp.gate.weight"],
    "glm_router.correction":     [LING_PRE + ".*.mlp.gate.expert_bias"],
    "ffn_gate_up_shexp.weight":  [LING_PRE + ".*.mlp.shared_experts.gate_proj.weight",
                                  LING_PRE + ".*.mlp.shared_experts.up_proj.weight",
                                  LING_PRE + ".*.mlp.shared_expert.gate_proj.weight",
                                  LING_PRE + ".*.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     [LING_PRE + ".*.mlp.shared_experts.down_proj.weight",
                                  LING_PRE + ".*.mlp.shared_expert.down_proj.weight"],
}


def _nh_layer(tail):
    return ["%s.*.%s" % (p, tail) for p in NH_PRES]


CKPT_MAP_NEMOTRONH = {
    "token_embd.weight":     ["%s.embeddings.weight" % p for p in NH_BASE_PRES],
    "output_norm.weight":    ["%s.norm_f.weight" % p for p in NH_BASE_PRES],
    "output.weight":         ["%s.weight" % h for h in NH_HEADS],
    "attn_norm.weight":      _nh_layer("norm.weight"),
    "ffn_norm.weight":       _nh_layer("norm.weight"),
    "ssm_dt.weight":         [g for tail in ("mixer.in_proj.weight", "mixer.in_proj_dt.weight")
                              for g in _nh_layer(tail)],
    "ssm_conv1d.weight":     _nh_layer("mixer.conv1d.weight"),
    "ssm_conv1d.bias":       _nh_layer("mixer.conv1d.bias"),
    "ssm_a_log":             _nh_layer("mixer.A_log"),
    "ssm_dt.bias":           _nh_layer("mixer.dt_bias"),
    "ssm_d":                 _nh_layer("mixer.D"),
    "ssm_norm.weight":       _nh_layer("mixer.norm.weight"),
    "glm_router.weight":     _nh_layer("mixer.gate.weight"),
    "glm_router.correction": _nh_layer("mixer.gate.e_score_correction_bias"),
    "ffn_up_shexp.weight":   _nh_layer("mixer.shared_experts.up_proj.weight"),
    "ffn_down_shexp.weight": _nh_layer("mixer.shared_experts.down_proj.weight"),
}

CKPT_MAP_RICURSIVE = {
    "token_embd.weight":         ["model.embed_tokens.weight"],
    "output_norm.weight":        ["model.norm.weight"],
    "attn_norm.weight":          [RICURSIVE_PRE + ".*.input_layernorm.weight"],
    "attn_post_norm.weight":     [RICURSIVE_PRE + ".*.post_attention_layernorm.weight"],
    "ffn_norm.weight":           [RICURSIVE_PRE + ".*.pre_feedforward_layernorm.weight"],
    "ffn_post_norm.weight":      [RICURSIVE_PRE + ".*.post_feedforward_layernorm.weight"],
    "attn_q_norm.weight":        [RICURSIVE_PRE + ".*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        [RICURSIVE_PRE + ".*.self_attn.k_norm.weight"],
    "attn_valres_lambda":        [RICURSIVE_PRE + ".*.self_attn.value_res_lambda"],
}

CKPT_MAP_MTP = {
    "attn_norm.weight":          ["mtp.layers.0.input_layernorm.weight"],
    "ffn_norm.weight":           ["mtp.layers.0.post_attention_layernorm.weight"],
    "attn_q_norm.weight":        ["mtp.layers.0.self_attn.q_norm.weight"],
    "attn_k_norm.weight":        ["mtp.layers.0.self_attn.k_norm.weight"],
    "ffn_gate_inp.weight":       ["mtp.layers.0.mlp.gate.weight"],
    "ffn_gate_up_shexp.weight":  ["mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                                  "mtp.layers.0.mlp.shared_expert.up_proj.weight"],
    "ffn_down_shexp.weight":     ["mtp.layers.0.mlp.shared_expert.down_proj.weight"],
    "ffn_gate_shexp.weight":     ["mtp.layers.0.mlp.shared_expert_gate.weight"],
    "mtp.norm.weight":           ["mtp.norm.weight"],
    "mtp.pre_fc_norm_hidden.weight":    ["mtp.pre_fc_norm_hidden.weight"],
    "mtp.pre_fc_norm_embedding.weight": ["mtp.pre_fc_norm_embedding.weight"],
}

# DFlash / DFlash2 drafter weights (rad_block_dflash2.h, rad_block_dflash1_exl3.h).
CKPT_MAP_DFLASH = {
    "dflash.fc.weight":          ["draft.fc.weight"],
    "dflash.hidden_norm.weight": ["draft.hidden_norm.weight"],
    "dflash.norm.weight":        ["draft.norm.weight"],
    "dflash.sel_proj.weight":    ["draft.candidate_selector.hidden_projection.weight"],
    "dflash.sel_pred":           ["draft.candidate_selector.predecessor_codebook"],
    "dflash.sel_succ":           ["draft.candidate_selector.successor_codebook"],
    "dflash.draft_head.weight":  ["lm_head.weight"],
    "dflash.rerank_head.weight": ["lm_head.weight"],
}
CKPT_MAP_DFLASH_BLK = {
    "attn_norm.weight":      ["draft.layers.*.input_layernorm.weight"],
    "ffn_norm.weight":       ["draft.layers.*.post_attention_layernorm.weight"],
    "attn_q_norm.weight":    ["draft.layers.*.self_attn.q_norm.weight"],
    "attn_k_norm.weight":    ["draft.layers.*.self_attn.k_norm.weight"],
    "attn_q.weight":         ["draft.layers.*.self_attn.q_proj.weight"],
    "attn_k.weight":         ["draft.layers.*.self_attn.k_proj.weight"],
    "attn_v.weight":         ["draft.layers.*.self_attn.v_proj.weight"],
    "attn_output.weight":    ["draft.layers.*.self_attn.o_proj.weight"],
    "ffn_gate_up.weight":    ["draft.layers.*.mlp.gate_proj.weight",
                              "draft.layers.*.mlp.up_proj.weight"],
    "ffn_down.weight":       ["draft.layers.*.mlp.down_proj.weight"],
    "attn_conv_proj.weight": ["draft.layers.*.attention_conv.kernel_projection.weight"],
    "attn_conv_base":        ["draft.layers.*.attention_conv.base_kernel"],
    "ffn_conv_proj.weight":  ["draft.layers.*.mlp_conv.kernel_projection.weight"],
    "ffn_conv_base":         ["draft.layers.*.mlp_conv.base_kernel"],
    "attn_sinks":            ["draft.layers.*.self_attn.attention_sink_bias"],
}

# Vision tower weights (rad_block_vit.h).
CKPT_MAP_VIT = {
    "v.patch.weight":       ["model.visual.patch_embed.proj.weight"],
    "v.patch.bias":         ["model.visual.patch_embed.proj.bias"],
    "v.pos.weight":         ["model.visual.pos_embed.weight"],
    "v.merger.norm.weight": ["model.visual.merger.norm.weight"],
    "v.merger.norm.bias":   ["model.visual.merger.norm.bias"],
    "v.merger.fc1.weight":  ["model.visual.merger.linear_fc1.weight"],
    "v.merger.fc1.bias":    ["model.visual.merger.linear_fc1.bias"],
    "v.merger.fc2.weight":    ["model.visual.merger.linear_fc2.weight"],
    "v.merger.fc2.bias":      ["model.visual.merger.linear_fc2.bias"],
    "v.linear_proj.0.weight": ["linear_proj.0.weight"],
    "v.linear_proj.0.bias":   ["linear_proj.0.bias"],
    "v.linear_proj.2.weight": ["linear_proj.2.weight"],
    "v.linear_proj.2.bias":   ["linear_proj.2.bias"],
}
CKPT_MAP_VIT_BLK = {
    "norm1.weight": ["model.visual.blocks.*.norm1.weight"],
    "norm1.bias":   ["model.visual.blocks.*.norm1.bias"],
    "qkv.weight":   ["model.visual.blocks.*.attn.qkv.weight"],
    "qkv.bias":     ["model.visual.blocks.*.attn.qkv.bias"],
    "proj.weight":  ["model.visual.blocks.*.attn.proj.weight"],
    "proj.bias":    ["model.visual.blocks.*.attn.proj.bias"],
    "norm2.weight": ["model.visual.blocks.*.norm2.weight"],
    "norm2.bias":   ["model.visual.blocks.*.norm2.bias"],
    "fc1.weight":   ["model.visual.blocks.*.mlp.linear_fc1.weight"],
    "fc1.bias":     ["model.visual.blocks.*.mlp.linear_fc1.bias"],
    "fc2.weight":   ["model.visual.blocks.*.mlp.linear_fc2.weight"],
    "fc2.bias":     ["model.visual.blocks.*.mlp.linear_fc2.bias"],
}
CKPT_MAP_VIT_DS = {
    "norm.weight": ["model.visual.deepstack_merger_list.*.norm.weight"],
    "norm.bias":   ["model.visual.deepstack_merger_list.*.norm.bias"],
    "fc1.weight":  ["model.visual.deepstack_merger_list.*.linear_fc1.weight"],
    "fc1.bias":    ["model.visual.deepstack_merger_list.*.linear_fc1.bias"],
    "fc2.weight":  ["model.visual.deepstack_merger_list.*.linear_fc2.weight"],
    "fc2.bias":    ["model.visual.deepstack_merger_list.*.linear_fc2.bias"],
}

# C-RADIO vision/video tower weights (plugins/nemotronh_exl3/radio.h).
CKPT_MAP_RADIO = {
    "v.patch.weight": [
        "vision_model.radio_model.model.patch_generator.video_embedder.weight",
        "vision_model.radio_model.model.patch_generator.embedder.weight",
    ],
    "v.pos.weight":       ["vision_model.radio_model.model.patch_generator.pos_embed"],
    "v.prefix.weight":    ["vision_model.radio_model.model.patch_generator.cls_token.token"],
    "v.proj.norm.weight": ["mlp1.0.weight"],
    "v.proj.fc1.weight":  ["mlp1.1.weight"],
    "v.proj.fc2.weight":  ["mlp1.3.weight"],
}
CKPT_MAP_RADIO_BLK = {
    "norm1.weight": ["vision_model.radio_model.model.blocks.*.norm1.weight"],
    "norm1.bias":   ["vision_model.radio_model.model.blocks.*.norm1.bias"],
    "qkv.weight":   ["vision_model.radio_model.model.blocks.*.attn.qkv.weight"],
    "qkv.bias":     ["vision_model.radio_model.model.blocks.*.attn.qkv.bias"],
    "proj.weight":  ["vision_model.radio_model.model.blocks.*.attn.proj.weight"],
    "proj.bias":    ["vision_model.radio_model.model.blocks.*.attn.proj.bias"],
    "norm2.weight": ["vision_model.radio_model.model.blocks.*.norm2.weight"],
    "norm2.bias":   ["vision_model.radio_model.model.blocks.*.norm2.bias"],
    "fc1.weight":   ["vision_model.radio_model.model.blocks.*.mlp.fc1.weight"],
    "fc1.bias":     ["vision_model.radio_model.model.blocks.*.mlp.fc1.bias"],
    "fc2.weight":   ["vision_model.radio_model.model.blocks.*.mlp.fc2.weight"],
    "fc2.bias":     ["vision_model.radio_model.model.blocks.*.mlp.fc2.bias"],
}

# LiLiCorr correlator weights (plugins/nemotronh_exl3/rad_block_lilicorr_exl3.h).
CKPT_MAP_LILICORR = {
    "dflash.lili.token_proj.weight":   ["draft.lilicorr.token_proj.weight"],
    "dflash.lili.token_proj.bias":     ["draft.lilicorr.token_proj.bias"],
    "dflash.lili.pass_proj.weight":    ["draft.lilicorr.pass_hidden_proj.weight"],
    "dflash.lili.pass_proj.bias":      ["draft.lilicorr.pass_hidden_proj.bias"],
    "dflash.lili.context_proj.weight": ["draft.lilicorr.context_proj.weight"],
    "dflash.lili.context_proj.bias":   ["draft.lilicorr.context_proj.bias"],
    "dflash.lili.feature_norm.weight": ["draft.lilicorr.feature_norm.weight"],
    "dflash.lili.feature_norm.bias":   ["draft.lilicorr.feature_norm.bias"],
    "dflash.lili.feature_up.weight":   ["draft.lilicorr.feature_mlp.up_proj.weight"],
    "dflash.lili.feature_up.bias":     ["draft.lilicorr.feature_mlp.up_proj.bias"],
    "dflash.lili.feature_down.weight": ["draft.lilicorr.feature_mlp.down_proj.weight"],
    "dflash.lili.feature_down.bias":   ["draft.lilicorr.feature_mlp.down_proj.bias"],
    "dflash.lili.slot_embedding":      ["draft.lilicorr.slot_embedding"],
    "dflash.lili.rank_embedding":      ["draft.lilicorr.rank_embedding"],
    "dflash.lili.relative_slot_bias":  ["draft.lilicorr.relative_slot_bias"],
    "dflash.lili.same_slot_bias":      ["draft.lilicorr.same_slot_bias"],
    "dflash.lili.output_norm.weight":  ["draft.lilicorr.output_norm.weight"],
    "dflash.lili.anchor_norm.weight":  ["draft.lilicorr.anchor_norm.weight"],
    "dflash.lili.factor_proj.weight":  ["draft.lilicorr.factor_input_proj.weight"],
    "dflash.lili.factor_proj.bias":    ["draft.lilicorr.factor_input_proj.bias"],
    "dflash.lili.edge.weight":         ["draft.lilicorr.out_head.weight",
                                        "draft.lilicorr.in_head.weight"],
    "dflash.lili.edge.bias":           ["draft.lilicorr.out_head.bias",
                                        "draft.lilicorr.in_head.bias"],
    "dflash.lili.anchor_out.weight":   ["draft.lilicorr.anchor_out_head.weight"],
    "dflash.lili.anchor_out.bias":     ["draft.lilicorr.anchor_out_head.bias"],
}
CKPT_MAP_LILICORR_BLK = {
    "attn_norm.weight": ["draft.lilicorr.layers.*.attn_norm.weight"],
    "attn_in.weight":   ["draft.lilicorr.layers.*.attn.in_proj_weight"],
    "attn_in.bias":     ["draft.lilicorr.layers.*.attn.in_proj_bias"],
    "attn_out.weight":  ["draft.lilicorr.layers.*.attn.out_proj.weight"],
    "attn_out.bias":    ["draft.lilicorr.layers.*.attn.out_proj.bias"],
    "mlp_norm.weight":  ["draft.lilicorr.layers.*.mlp_norm.weight"],
    "mlp_up.weight":    ["draft.lilicorr.layers.*.mlp.up_proj.weight"],
    "mlp_up.bias":      ["draft.lilicorr.layers.*.mlp.up_proj.bias"],
    "mlp_down.weight":  ["draft.lilicorr.layers.*.mlp.down_proj.weight"],
    "mlp_down.bias":    ["draft.lilicorr.layers.*.mlp.down_proj.bias"],
}

ROLES = (".trellis", ".suh", ".svh")


def detect_layout(level_names, ckpt_names, arch="auto"):
    all_names = list(ckpt_names) + list(level_names)
    if arch in ("ling", "qwen35", "nemotronh", "ricursive"):
        layout = arch
    else:
        has_nh = any(
            n.startswith(p + ".") for n in all_names for p in NH_BASE_PRES
        ) or any(n.startswith("language_model.lm_head.") for n in all_names)
        has_lm_layers = any(n.startswith(PRE + ".") for n in all_names)
        has_model_layers = any(n.startswith(RICURSIVE_PRE + ".") for n in all_names)
        has_ricursive_marker = (
            any(".self_attn." in n for n in all_names)
            or "model.embed_tokens.weight" in all_names
            or any(".value_res_lambda" in n for n in all_names)
        )
        has_ling_attn = any(".attention." in n for n in all_names)
        if has_nh:
            layout = "nemotronh"
        elif has_lm_layers:
            layout = "qwen35"
        elif has_model_layers and has_ricursive_marker and not has_ling_attn:
            layout = "ricursive"
        elif has_model_layers:
            layout = "ling"
        else:
            layout = "qwen35"
    mtp_layer = None
    if layout == "ling":
        for n in all_names:
            m = re.fullmatch(r"model\.layers\.(\d+)\.enorm\.weight", n)
            if m:
                mtp_layer = int(m.group(1))
                break
        if mtp_layer is None:
            for n in all_names:
                m = re.fullmatch(r"model\.layers\.(\d+)\.eh_proj\.(?:weight|trellis)", n)
                if m:
                    mtp_layer = int(m.group(1))
                    break
    return layout, mtp_layer


def read_names(directory, why):
    path = os.path.join(directory, "model.safetensors.index.json")
    try:
        with open(path, encoding="utf-8") as f:
            index = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit("cannot read %s (%s): %s" % (path, why, e))
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        sys.exit("%s: no weight_map (%s)" % (path, why))
    return sorted(index["weight_map"])


def parse_recipe(path):
    lines = []
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        sys.exit("cannot read the recipe: %s" % e)
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 2:
            sys.exit("%s:%d: not a rule (pattern quantizer [key=value ...]): %r" % (path, no, raw))
        opts = {}
        for o in fields[2:]:
            if "=" not in o:
                sys.exit("%s:%d: the option %r has no =" % (path, no, o))
            key, value = o.split("=", 1)
            opts[key] = value
        lines.append((no, fields[0], fields[1], opts))
    if not lines:
        sys.exit("%s: no rules" % path)
    return lines


def exl3_globs(pattern, layout="qwen35", mtp_layer=None):
    """Return the level tensor-name globs that an exl3i rule reads."""
    def roles(base):
        return [base + r for r in ROLES]

    experts_map = EXL3_EXPERTS_NEMOTRONH if layout == "nemotronh" else EXL3_EXPERTS
    if layout == "nemotronh":
        pres = NH_PRES
        stems = EXL3_STEMS_NEMOTRONH
    elif layout == "ricursive":
        pres = (RICURSIVE_PRE,)
        stems = EXL3_STEMS_RICURSIVE
    elif layout == "ling":
        pres = (LING_PRE,)
        stems = EXL3_STEMS_LING
    else:
        pres = (PRE,)
        stems = EXL3_STEMS

    m = re.fullmatch(r"blk\.\*\.ffn_(gate_up|up|down)_exps\.\*\.weight", pattern)
    if m and ("ffn_%s_exps" % m.group(1)) in experts_map:
        projs = experts_map["ffn_%s_exps" % m.group(1)]
        globs = [g for pr in pres for p in projs for g in roles(pr + ".*." + p)]
        if layout == "qwen35":
            globs += [g for p in projs for g in roles("mtp.layers.0." + p)]
        return globs
    m = re.fullmatch(r"blk\.\*\.([a-z_0-9]+)\.weight", pattern)
    if m and m.group(1) in stems:
        stem = m.group(1)
        globs = [g for pr in pres for p in stems[stem] for g in roles(pr + ".*." + p)]
        if layout == "qwen35" and stem in EXL3_STEMS_MTP:
            globs += [g for p in stems[stem] for g in roles("mtp.layers.0." + p)]
        return globs
    if pattern == "mtp.fc.weight" and layout == "qwen35":
        return roles("mtp.fc")
    if pattern == "mtp.eh_proj.weight" and layout == "ling":
        return roles("%s.%d.eh_proj" % (LING_PRE, mtp_layer)) if mtp_layer is not None else []
    if pattern == "token_embd.weight":
        if layout == "nemotronh":
            return [g for base in NH_BASE_PRES for g in roles(base + ".embeddings")]
        if layout == "ricursive":
            return roles("model.embed_tokens")
        return roles("model.word_embeddings" if layout == "ling" else "model.language_model.embed_tokens")
    if pattern == "output.weight":
        if layout == "nemotronh":
            return [g for h in NH_HEADS for g in roles(h)]
        return roles("lm_head")
    sys.exit("the exl3i pattern %r is not one the mapping knows" % pattern)


def ckpt_globs(pattern, layout="qwen35", mtp_layer=None):
    """Return the checkpoint tensor-name globs that a rtn / cast rule reads."""
    if pattern in CKPT_MAP_LILICORR:
        return list(CKPT_MAP_LILICORR[pattern])
    m = re.fullmatch(r"dflash\.lili\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_LILICORR_BLK:
        return list(CKPT_MAP_LILICORR_BLK[m.group(1)])

    if layout == "nemotronh" and pattern in ("dflash.draft_head.weight", "dflash.rerank_head.weight"):
        return ["language_model.lm_head.weight", "lm_head.weight"]
    if pattern in CKPT_MAP_DFLASH:
        return list(CKPT_MAP_DFLASH[pattern])
    m = re.fullmatch(r"dflash\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_DFLASH_BLK:
        return list(CKPT_MAP_DFLASH_BLK[m.group(1)])

    if layout == "nemotronh":
        if pattern in CKPT_MAP_RADIO:
            return list(CKPT_MAP_RADIO[pattern])
        m = re.fullmatch(r"v\.blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_RADIO_BLK:
            return list(CKPT_MAP_RADIO_BLK[m.group(1)])
        if pattern in CKPT_MAP_NEMOTRONH:
            return list(CKPT_MAP_NEMOTRONH[pattern])
        m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_NEMOTRONH:
            return list(CKPT_MAP_NEMOTRONH[m.group(1)])
        sys.exit("the pattern %r is not one the Nemotron-H mapping knows (rtn / cast read the checkpoint)" % pattern)

    if pattern in CKPT_MAP_VIT:
        return list(CKPT_MAP_VIT[pattern])
    m = re.fullmatch(r"v\.blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_VIT_BLK:
        return list(CKPT_MAP_VIT_BLK[m.group(1)])
    m = re.fullmatch(r"v\.ds\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP_VIT_DS:
        return list(CKPT_MAP_VIT_DS[m.group(1)])

    if layout == "ricursive":
        if pattern in CKPT_MAP_RICURSIVE:
            return list(CKPT_MAP_RICURSIVE[pattern])
        m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_RICURSIVE:
            return list(CKPT_MAP_RICURSIVE[m.group(1)])
        sys.exit("the pattern %r is not one the Ricursive mapping knows (rtn / cast read the checkpoint)" % pattern)
    if layout == "ling":
        if mtp_layer is not None:
            ling_mtp = {
                "mtp.enorm.weight": ["%s.%d.enorm.weight" % (LING_PRE, mtp_layer)],
                "mtp.hnorm.weight": ["%s.%d.hnorm.weight" % (LING_PRE, mtp_layer)],
                "mtp.output_norm.weight": ["%s.%d.final_layernorm.weight" % (LING_PRE, mtp_layer)],
            }
            if pattern in ling_mtp:
                return ling_mtp[pattern]
        elif pattern in ("mtp.enorm.weight", "mtp.hnorm.weight", "mtp.output_norm.weight"):
            return []
        if pattern in CKPT_MAP_LING:
            return list(CKPT_MAP_LING[pattern])
        m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
        if m and m.group(1) in CKPT_MAP_LING:
            return list(CKPT_MAP_LING[m.group(1)])
        sys.exit("the pattern %r is not one the Ling mapping knows (rtn / cast read the checkpoint)" % pattern)

    def both(stem):
        globs = list(CKPT_MAP[stem])
        if stem in CKPT_MAP_MTP:
            globs += CKPT_MAP_MTP[stem]
        return globs

    if pattern in CKPT_MAP:
        return both(pattern)
    if pattern in CKPT_MAP_MTP:
        return list(CKPT_MAP_MTP[pattern])
    m = re.fullmatch(r"blk\.\*\.([a-z_0-9.]+)", pattern)
    if m and m.group(1) in CKPT_MAP:
        return both(m.group(1))
    sys.exit("the pattern %r is not one the mapping knows (rtn / cast read the checkpoint)" % pattern)


def parse_args(argv):
    recipe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "exl3quant",
                          "recipes", "ornith-15-35b-a3b-exl3-k4.recipe")
    arch = "auto"
    pos = []
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg == "--recipe":
            if i + 1 >= len(argv):
                sys.exit("--recipe needs a path")
            recipe = argv[i + 1]
            i += 2
        elif arg.startswith("--recipe="):
            recipe = arg.split("=", 1)[1]
            i += 1
        elif arg == "--arch":
            if i + 1 >= len(argv):
                sys.exit("--arch needs auto, qwen35, ling, nemotronh, or ricursive")
            arch = argv[i + 1]
            i += 2
        elif arg.startswith("--arch="):
            arch = arg.split("=", 1)[1]
            i += 1
        elif arg in ("-h", "--help"):
            sys.exit("usage: exl3_recipe_check.py [--recipe <recipe>] "
                     "[--arch auto|qwen35|ling|nemotronh|ricursive] "
                     "<level directory> <checkpoint directory>")
        elif arg.startswith("-"):
            sys.exit("unknown option: %s" % arg)
        else:
            pos.append(arg)
            i += 1
    if arch not in ("auto", "qwen35", "ling", "nemotronh", "ricursive"):
        sys.exit("invalid --arch %r (expected auto, qwen35, ling, nemotronh, or ricursive)" % arch)
    if len(pos) != 2:
        sys.exit("usage: exl3_recipe_check.py [--recipe <recipe>] "
                 "[--arch auto|qwen35|ling|nemotronh|ricursive] "
                 "<level directory> <checkpoint directory>")
    return recipe, arch, pos[0], pos[1]


def main(argv):
    recipe, arch, level, ckpt = parse_args(argv)
    level_names = read_names(level, "the level")
    ckpt_names = read_names(ckpt, "the checkpoint")
    layout, mtp_layer = detect_layout(level_names, ckpt_names, arch=arch)
    rules = parse_recipe(recipe)
    taken_level, taken_ckpt = {}, {}
    print("recipe:     %s" % recipe)
    print("layout:     %s%s" % (layout,
                                 " (mtp layer %d)" % mtp_layer if mtp_layer is not None else ""))
    print("level:      %s (%d tensors)" % (level, len(level_names)))
    print("checkpoint: %s (%d tensors)" % (ckpt, len(ckpt_names)))
    for no, pattern, quant, opts in rules:
        if quant == "exl3i":
            if "src" not in opts:
                sys.exit("%s:%d: an exl3i rule needs src=" % (recipe, no))
            globs, names, taken, which = exl3_globs(pattern, layout, mtp_layer), level_names, taken_level, "level"
        elif quant in ("rtn", "cast"):
            globs, names, taken, which = ckpt_globs(pattern, layout, mtp_layer), ckpt_names, taken_ckpt, "checkpoint"
        else:
            print("%s:%d: SKIP %s: quantiser %s is not mapped here" % (recipe, no, pattern, quant))
            continue
        count = 0
        # In Ling mode, KDA layers store attention.g_proj as an EXL3 level tensor (blk.*.attn_gate)
        # while MLA layers keep BF16 attention.g_proj (blk.*.attn_head_gate); exclude KDA layers
        # from the BF16 attn_head_gate checkpoint match so they are not double-counted.
        skip_head_gate = set()
        if layout == "ling" and quant in ("rtn", "cast") and pattern.endswith("attn_head_gate.weight"):
            for ln in level_names:
                if ln.endswith(".attention.g_proj.trellis"):
                    skip_head_gate.add(ln[:-len(".trellis")] + ".weight")
                elif ln.endswith(".attention.qkvfg_proj.trellis"):
                    skip_head_gate.add(
                        ln[:-len("attention.qkvfg_proj.trellis")] + "attention.g_proj.weight"
                    )
        for g in globs:
            # Each * in a tensor glob stands for one dotted segment (layer or expert index),
            # never crossing '.' (so layers.*.norm.weight does not match layers.*.mixer.norm.weight).
            rx = re.compile("^" + r"[^.]+".join(re.escape(part) for part in g.split("*")) + "$")
            for n in names:
                if n not in taken and n not in skip_head_gate and rx.match(n):
                    taken[n] = no
                    count += 1
        print("%d: %-33s %-6s -> %3d tensor(s) from the %s" % (no, pattern, quant, count, which))
    for label, names, taken in (("the level", level_names, taken_level),
                                ("the checkpoint", ckpt_names, taken_ckpt)):
        rest_n = [n for n in names if n not in taken]
        print("\nnothing takes %d of %s's tensors:" % (len(rest_n), label))
        for n in rest_n:
            print("  %s" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
