#!/usr/bin/env python3
"""Host unit tests for tools/exl3_recipe_check.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
CHECKER = TOOLS_DIR / "exl3_recipe_check.py"
RECIPES_DIR = REPO_ROOT / "plugins" / "exl3quant" / "recipes"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import exl3_recipe_check  # noqa: E402


def _roles(base):
    return [base + r for r in (".trellis", ".suh", ".svh")]


def _write_pair(root, level_tensors, ckpt_tensors):
    level_dir = Path(root) / "level"
    ckpt_dir = Path(root) / "ckpt"
    level_dir.mkdir()
    ckpt_dir.mkdir()
    (level_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in level_tensors}}),
        encoding="utf-8",
    )
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors" for name in ckpt_tensors}}),
        encoding="utf-8",
    )
    return str(level_dir), str(ckpt_dir)


def _run_cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, "-B", "-I", str(CHECKER), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _nemotronh_radio_ckpt():
    pg = "vision_model.radio_model.model.patch_generator."
    blk = "vision_model.radio_model.model.blocks.0."
    return [
        pg + "video_embedder.weight",
        pg + "embedder.weight",
        pg + "pos_embed",
        pg + "cls_token.token",
        blk + "norm1.weight",
        blk + "norm1.bias",
        blk + "attn.qkv.weight",
        blk + "attn.qkv.bias",
        blk + "attn.proj.weight",
        blk + "attn.proj.bias",
        blk + "norm2.weight",
        blk + "norm2.bias",
        blk + "mlp.fc1.weight",
        blk + "mlp.fc1.bias",
        blk + "mlp.fc2.weight",
        blk + "mlp.fc2.bias",
        "mlp1.0.weight",
        "mlp1.1.weight",
        "mlp1.3.weight",
    ]


def _nemotronh_trunk_ckpt(prefix="language_model.backbone", head="language_model.lm_head.weight",
                          split_dt=False):
    layers = prefix + ".layers"
    tensors = [
        prefix + ".embeddings.weight",
        prefix + ".norm_f.weight",
        # Layer 0: Mamba-2
        layers + ".0.norm.weight",
        layers + ".0.mixer." + ("in_proj_dt.weight" if split_dt else "in_proj.weight"),
        layers + ".0.mixer.conv1d.weight",
        layers + ".0.mixer.conv1d.bias",
        layers + ".0.mixer.A_log",
        layers + ".0.mixer.dt_bias",
        layers + ".0.mixer.D",
        layers + ".0.mixer.norm.weight",
        # Layer 1: Attention
        layers + ".1.norm.weight",
        # Layer 2: Latent MoE
        layers + ".2.norm.weight",
        layers + ".2.mixer.gate.weight",
        layers + ".2.mixer.gate.e_score_correction_bias",
    ]
    if head:
        tensors.append(head)
    return tensors


def _nemotronh_level(prefix="language_model.backbone.layers", head="language_model.lm_head",
                     fused_in_proj=False):
    bases = [
        # Layer 0: Mamba-2
        prefix + ".0.mixer.out_proj",
        # Layer 1: Attention
        prefix + ".1.mixer.q_proj",
        prefix + ".1.mixer.k_proj",
        prefix + ".1.mixer.v_proj",
        prefix + ".1.mixer.o_proj",
        # Layer 2: Latent MoE + shared expert + routed experts
        prefix + ".2.mixer.fc1_latent_proj",
        prefix + ".2.mixer.fc2_latent_proj",
        prefix + ".2.mixer.shared_experts.up_proj",
        prefix + ".2.mixer.shared_experts.down_proj",
        prefix + ".2.mixer.experts.0.up_proj",
        prefix + ".2.mixer.experts.0.down_proj",
        prefix + ".2.mixer.experts.1.up_proj",
        prefix + ".2.mixer.experts.1.down_proj",
    ]
    if fused_in_proj:
        bases.append(prefix + ".0.mixer.in_proj")
    else:
        bases.extend([
            prefix + ".0.mixer.in_proj_z",
            prefix + ".0.mixer.in_proj_xbc",
        ])
    if head:
        bases.append(head)
    return [t for b in bases for t in _roles(b)]


def _nemotronh_recipe_draft_ckpt():
    return [
        "draft.fc.weight",
        "draft.layers.0.self_attn.q_proj.weight",
        "draft.layers.0.self_attn.k_proj.weight",
        "draft.layers.0.self_attn.v_proj.weight",
        "draft.layers.0.self_attn.o_proj.weight",
        "draft.layers.0.mlp.gate_proj.weight",
        "draft.layers.0.mlp.up_proj.weight",
        "draft.layers.0.mlp.down_proj.weight",
        "draft.lilicorr.token_proj.weight",
        "draft.lilicorr.pass_hidden_proj.weight",
        "draft.lilicorr.context_proj.weight",
        "draft.lilicorr.layers.0.attn.out_proj.weight",
        "draft.lilicorr.layers.0.mlp.up_proj.weight",
        "draft.lilicorr.layers.0.mlp.down_proj.weight",
    ]


class Exl3RecipeCheckTest(unittest.TestCase):
    def test_default_recipe_path_exists(self):
        recipe, arch, lvl, ckpt = exl3_recipe_check.parse_args(
            ["exl3_recipe_check.py", "lvl_dir", "ckpt_dir"]
        )
        self.assertEqual(arch, "auto")
        self.assertEqual(lvl, "lvl_dir")
        self.assertEqual(ckpt, "ckpt_dir")
        resolved = Path(recipe).resolve()
        self.assertEqual(
            resolved,
            (RECIPES_DIR / "ornith-15-35b-a3b-exl3-k4.recipe").resolve(),
        )
        self.assertTrue(resolved.is_file(), f"missing default recipe: {resolved}")

    def test_detect_layout_and_arch_cli(self):
        self.assertEqual(
            exl3_recipe_check.detect_layout(
                [], ["language_model.backbone.layers.0.norm.weight"]
            ),
            ("nemotronh", None),
        )
        self.assertEqual(
            exl3_recipe_check.detect_layout(
                ["backbone.layers.0.mixer.q_proj.trellis"], []
            ),
            ("nemotronh", None),
        )
        self.assertEqual(
            exl3_recipe_check.detect_layout([], ["language_model.lm_head.weight"]),
            ("nemotronh", None),
        )
        self.assertEqual(
            exl3_recipe_check.detect_layout(
                ["model.layers.47.eh_proj.trellis"],
                ["model.layers.0.input_layernorm.weight"],
            ),
            ("ling", 47),
        )
        self.assertEqual(
            exl3_recipe_check.detect_layout(
                [],
                ["model.layers.0.input_layernorm.weight", "model.layers.40.enorm.weight"],
            ),
            ("ling", 40),
        )
        self.assertEqual(
            exl3_recipe_check.detect_layout(
                [], ["model.language_model.layers.0.input_layernorm.weight"]
            ),
            ("qwen35", None),
        )
        self.assertEqual(
            exl3_recipe_check.detect_layout([], [], arch="nemotronh"),
            ("nemotronh", None),
        )

        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(
                tmp,
                ["custom.layers.0.trellis"],
                ["custom.layers.0.weight"],
            )
            recipe = Path(tmp) / "min.recipe"
            recipe.write_text("token_embd.weight cast dtype=bf16\n", encoding="utf-8")

            res = _run_cli("--arch=nemotronh", "--recipe", str(recipe), lvl, ckpt, cwd=tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("layout:     nemotronh", res.stdout)

            bad = _run_cli("--arch", "bogus", "--recipe", str(recipe), lvl, ckpt)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("invalid --arch", bad.stderr)

        help_res = _run_cli("--help")
        self.assertNotEqual(help_res.returncode, 0)
        self.assertIn("auto|qwen35|ling|nemotronh", help_res.stderr)

    def test_nemotronh_omni_full_recipe_split_mamba(self):
        recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-exl3.recipe"
        level_tensors = _nemotronh_level()
        ckpt_tensors = (
            _nemotronh_trunk_ckpt(head=None)
            + _nemotronh_radio_ckpt()
            + _nemotronh_recipe_draft_ckpt()
        )
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            res = _run_cli("--recipe", str(recipe), lvl, ckpt, cwd=tmp)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("layout:     nemotronh\n", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)
        self.assertIn("v.patch.weight                    cast   ->   2 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.attn_norm.weight            cast   ->   3 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ffn_norm.weight             cast   ->   0 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ssm_norm.weight             cast   ->   1 tensor(s) from the checkpoint", res.stdout)

    def test_nemotronh_fused_in_proj_level_and_split_dt_ckpt(self):
        recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-exl3.recipe"
        level_tensors = _nemotronh_level(fused_in_proj=True)
        ckpt_tensors = _nemotronh_trunk_ckpt(head=None, split_dt=True)
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            res = _run_cli("--recipe", str(recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("blk.*.ssm_in_z.weight             exl3i  ->   3 tensor(s) from the level", res.stdout)
        self.assertIn("blk.*.ssm_in_xbc.weight           exl3i  ->   0 tensor(s) from the level", res.stdout)
        self.assertIn("blk.*.ssm_dt.weight               cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

        dt_globs = exl3_recipe_check.exl3_globs("blk.*.ssm_dt.weight", layout="nemotronh")
        self.assertIn("language_model.backbone.layers.*.mixer.in_proj_dt.trellis", dt_globs)
        self.assertIn("backbone.layers.*.mixer.in_proj.trellis", dt_globs)

    def test_nemotronh_text_only_puzzle_layout(self):
        full_recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-exl3.recipe"
        level_tensors = _nemotronh_level(prefix="backbone.layers", head="lm_head")
        ckpt_tensors = _nemotronh_trunk_ckpt(prefix="backbone", head=None)
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            # With optional v.* rules present, text-only checkpoint still has 0 untaken tensors.
            res_with_v = _run_cli("--recipe", str(full_recipe), lvl, ckpt)
            self.assertEqual(res_with_v.returncode, 0, res_with_v.stderr + res_with_v.stdout)
            self.assertIn("layout:     nemotronh\n", res_with_v.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res_with_v.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_with_v.stdout)

            # With v.* and dflash.* omitted, text-only puzzle check also succeeds cleanly.
            text_lines = [
                line
                for line in full_recipe.read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith(("v.", "dflash."))
            ]
            text_recipe = Path(tmp) / "text-only.recipe"
            text_recipe.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
            res_text = _run_cli("--recipe", str(text_recipe), lvl, ckpt)
            self.assertEqual(res_text.returncode, 0, res_text.stderr + res_text.stdout)
            self.assertIn("nothing takes 0 of the level's tensors:", res_text.stdout)
            self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_text.stdout)

    def test_nemotronh_bf16_head_and_shared_experts(self):
        base_recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-exl3.recipe"
        replaced = []
        for line in base_recipe.read_text(encoding="utf-8").splitlines():
            if line.startswith("output.weight "):
                replaced.append("output.weight                     cast   dtype=bf16")
            elif line.startswith("blk.*.ffn_up_shexp.weight "):
                replaced.append("blk.*.ffn_up_shexp.weight         cast   dtype=bf16")
            elif line.startswith("blk.*.ffn_down_shexp.weight "):
                replaced.append("blk.*.ffn_down_shexp.weight       cast   dtype=bf16")
            else:
                replaced.append(line)

        level_tensors = [
            t for t in _nemotronh_level(head=None)
            if ".shared_experts." not in t
        ]
        ckpt_tensors = _nemotronh_trunk_ckpt() + [
            "language_model.backbone.layers.2.mixer.shared_experts.up_proj.weight",
            "language_model.backbone.layers.2.mixer.shared_experts.down_proj.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            bf16_recipe = Path(tmp) / "bf16-head-shexp.recipe"
            bf16_recipe.write_text("\n".join(replaced) + "\n", encoding="utf-8")
            lvl, ckpt = _write_pair(tmp, level_tensors, ckpt_tensors)
            res = _run_cli("--recipe", str(bf16_recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("output.weight                     cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ffn_up_shexp.weight         cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       cast   ->   1 tensor(s) from the checkpoint", res.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

        for pat in ("dflash.draft_head.weight", "dflash.rerank_head.weight"):
            globs = exl3_recipe_check.ckpt_globs(pat, layout="nemotronh")
            self.assertEqual(globs, ["language_model.lm_head.weight", "lm_head.weight"])

    def test_lilicorr_complete_tensor_map(self):
        # All 24 top-level keys + 10 per-layer keys from rad_block_lilicorr_exl3.h.
        self.assertEqual(len(exl3_recipe_check.CKPT_MAP_LILICORR), 24)
        self.assertEqual(len(exl3_recipe_check.CKPT_MAP_LILICORR_BLK), 10)
        self.assertEqual(len(exl3_recipe_check.CKPT_MAP_RADIO), 6)
        self.assertEqual(len(exl3_recipe_check.CKPT_MAP_RADIO_BLK), 12)

        rule_patterns = list(exl3_recipe_check.CKPT_MAP_LILICORR.keys()) + [
            "dflash.lili.blk.*." + k for k in exl3_recipe_check.CKPT_MAP_LILICORR_BLK
        ]
        ckpt_tensors = []
        for pat in rule_patterns:
            for g in exl3_recipe_check.ckpt_globs(pat, layout="nemotronh"):
                ckpt_tensors.append(g.replace("*", "0"))

        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "lili.recipe"
            recipe.write_text(
                "\n".join(f"{p} cast dtype=bf16" for p in rule_patterns) + "\n",
                encoding="utf-8",
            )
            lvl, ckpt = _write_pair(tmp, [], ckpt_tensors)
            res = _run_cli("--arch", "nemotronh", "--recipe", str(recipe), lvl, ckpt)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res.stdout)

    def test_cross_arch_expert_refusals_and_missing_radio(self):
        with self.assertRaises(SystemExit):
            exl3_recipe_check.exl3_globs("blk.*.ffn_gate_up_exps.*.weight", layout="nemotronh")
        with self.assertRaises(SystemExit):
            exl3_recipe_check.exl3_globs("blk.*.ffn_up_exps.*.weight", layout="qwen35")
        with self.assertRaises(SystemExit):
            exl3_recipe_check.exl3_globs("blk.*.ffn_up_exps.*.weight", layout="ling")
        with self.assertRaises(SystemExit):
            exl3_recipe_check.ckpt_globs("v.prefix.weight", layout="qwen35")

        self.assertEqual(
            exl3_recipe_check.ckpt_globs("v.blk.*.fc1.weight", layout="qwen35"),
            ["model.visual.blocks.*.mlp.linear_fc1.weight"],
        )
        self.assertEqual(
            exl3_recipe_check.ckpt_globs("v.blk.*.fc1.weight", layout="nemotronh"),
            ["vision_model.radio_model.model.blocks.*.mlp.fc1.weight"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            bad_recipe = Path(tmp) / "bad-exp.recipe"
            bad_recipe.write_text(
                "blk.*.ffn_gate_up_exps.*.weight exl3i src=<level> codebook=mad\n",
                encoding="utf-8",
            )
            lvl, ckpt = _write_pair(
                tmp,
                _nemotronh_level(),
                _nemotronh_trunk_ckpt(),
            )
            bad = _run_cli("--recipe", str(bad_recipe), lvl, ckpt)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("ffn_gate_up_exps", bad.stderr)

            # Omitting v.* on an omni checkpoint leaves C-RADIO and mlp1 tensors untaken.
            full_recipe = RECIPES_DIR / "nemotron-3.5-bolt-74b-a9b-exl3.recipe"
            no_v_lines = [
                line
                for line in full_recipe.read_text(encoding="utf-8").splitlines()
                if not line.lstrip().startswith("v.")
            ]
            no_v_recipe = Path(tmp) / "no-v.recipe"
            no_v_recipe.write_text("\n".join(no_v_lines) + "\n", encoding="utf-8")
            omni_root = Path(tmp) / "omni"
            omni_root.mkdir()
            lvl2, ckpt2 = _write_pair(
                omni_root,
                _nemotronh_level(),
                _nemotronh_trunk_ckpt(head=None) + _nemotronh_radio_ckpt(),
            )
            res = _run_cli("--recipe", str(no_v_recipe), lvl2, ckpt2)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("nothing takes 19 of the checkpoint's tensors:", res.stdout)
            self.assertIn("vision_model.radio_model.model.blocks.0.mlp.fc1.weight", res.stdout)
            self.assertIn("mlp1.0.weight", res.stdout)

    def test_qwen35_and_ling_regressions(self):
        qwen_recipe = RECIPES_DIR / "ornith-15-35b-a3b-exl3-k4.recipe"
        qwen_level_bases = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.k_proj",
            "model.language_model.layers.0.self_attn.v_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.1.linear_attn.in_proj_qkv",
            "model.language_model.layers.1.linear_attn.in_proj_z",
            "model.language_model.layers.1.linear_attn.out_proj",
            "model.language_model.layers.1.mlp.experts.0.gate_proj",
            "model.language_model.layers.1.mlp.experts.0.up_proj",
            "model.language_model.layers.1.mlp.experts.0.down_proj",
            "mtp.layers.0.self_attn.q_proj",
            "mtp.layers.0.mlp.experts.0.gate_proj",
            "mtp.layers.0.mlp.experts.0.up_proj",
            "mtp.layers.0.mlp.experts.0.down_proj",
            "mtp.fc",
            "lm_head",
        ]
        qwen_level = [t for b in qwen_level_bases for t in _roles(b)]
        qwen_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.1.linear_attn.norm.weight",
            "model.language_model.layers.1.linear_attn.conv1d.weight",
            "model.language_model.layers.1.linear_attn.A_log",
            "model.language_model.layers.1.linear_attn.dt_bias",
            "model.language_model.layers.1.linear_attn.in_proj_a.weight",
            "model.language_model.layers.1.linear_attn.in_proj_b.weight",
            "model.language_model.layers.1.mlp.gate.weight",
            "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert.up_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert.down_proj.weight",
            "model.language_model.layers.1.mlp.shared_expert_gate.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.layers.0.input_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, qwen_level, qwen_ckpt)
            res_q = _run_cli("--recipe", str(qwen_recipe), lvl, ckpt)
        self.assertEqual(res_q.returncode, 0, res_q.stderr + res_q.stdout)
        self.assertIn("layout:     qwen35\n", res_q.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_q.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_q.stdout)

        ling_recipe = RECIPES_DIR / "ling-31-air-vl-exl3-v.recipe"
        ling_level_bases = [
            "model.layers.0.attention.qkv_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "lm_head",
        ]
        ling_level = [t for b in ling_level_bases for t in _roles(b)]
        ling_ckpt = [
            "model.word_embeddings.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.q_conv1d.weight",
            "model.layers.0.attention.k_conv1d.weight",
            "model.layers.0.attention.v_conv1d.weight",
            "model.layers.0.attention.A_log",
            "model.layers.0.attention.dt_bias",
            "model.layers.0.attention.o_norm.weight",
            "model.layers.1.attention.kv_a_proj_with_mqa.weight",
            "model.layers.1.attention.kv_a_layernorm.weight",
            "model.layers.1.attention.kv_b_proj.weight",
            "model.layers.1.attention.g_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.expert_bias",
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            "model.layers.1.mlp.shared_experts.up_proj.weight",
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            "model.visual.patch_embed.proj.weight",
            "model.visual.patch_embed.proj.bias",
            "model.visual.pos_embed.weight",
            "model.visual.blocks.0.norm1.weight",
            "model.visual.blocks.0.norm1.bias",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.visual.blocks.0.attn.qkv.bias",
            "model.visual.blocks.0.attn.proj.weight",
            "model.visual.blocks.0.attn.proj.bias",
            "model.visual.blocks.0.norm2.weight",
            "model.visual.blocks.0.norm2.bias",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "model.visual.blocks.0.mlp.linear_fc1.bias",
            "model.visual.blocks.0.mlp.linear_fc2.weight",
            "model.visual.blocks.0.mlp.linear_fc2.bias",
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "linear_proj.0.weight",
            "linear_proj.0.bias",
            "linear_proj.2.weight",
            "linear_proj.2.bias",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, ling_level, ling_ckpt)
            res_l = _run_cli("--recipe", str(ling_recipe), lvl, ckpt)
        self.assertEqual(res_l.returncode, 0, res_l.stderr + res_l.stdout)
        self.assertIn("layout:     ling\n", res_l.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_l.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_l.stdout)

    def test_ling_exl3_shared_experts_and_kda_fusion(self):
        base_recipe = RECIPES_DIR / "ling-30-flash-sante-exl3.recipe"

        # 1. Replace shared experts cast rules with exl3i and fuse KDA with attn_qkv + attn_fg.
        fg_lines = []
        for line in base_recipe.read_text(encoding="utf-8").splitlines():
            if line.startswith("blk.*.attn_forget.weight "):
                fg_lines.append("blk.*.attn_fg.weight             exl3i  src=<level> codebook=mad")
            elif line.startswith("blk.*.attn_gate.weight "):
                continue
            elif line.startswith("blk.*.ffn_gate_up_shexp.weight "):
                fg_lines.append("blk.*.ffn_gate_up_shexp.weight   exl3i  src=<level> codebook=mad")
            elif line.startswith("blk.*.ffn_down_shexp.weight "):
                fg_lines.append("blk.*.ffn_down_shexp.weight      exl3i  src=<level> codebook=mad")
            else:
                fg_lines.append(line)

        fg_level_bases = [
            "model.layers.0.attention.qkv_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.shared_experts.gate_proj",
            "model.layers.1.mlp.shared_experts.up_proj",
            "model.layers.1.mlp.shared_experts.down_proj",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.2.eh_proj",
            "lm_head",
        ]
        fg_level = [t for b in fg_level_bases for t in _roles(b)]
        ling_ckpt = [
            "model.word_embeddings.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.q_conv1d.weight",
            "model.layers.0.attention.k_conv1d.weight",
            "model.layers.0.attention.v_conv1d.weight",
            "model.layers.0.attention.A_log",
            "model.layers.0.attention.dt_bias",
            "model.layers.0.attention.o_norm.weight",
            "model.layers.1.attention.kv_a_proj_with_mqa.weight",
            "model.layers.1.attention.kv_a_layernorm.weight",
            "model.layers.1.attention.kv_b_proj.weight",
            "model.layers.1.attention.g_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.expert_bias",
            "model.layers.2.enorm.weight",
            "model.layers.2.hnorm.weight",
            "model.layers.2.final_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            fg_recipe = Path(tmp) / "ling-fg-shexp.recipe"
            fg_recipe.write_text("\n".join(fg_lines) + "\n", encoding="utf-8")
            lvl, ckpt = _write_pair(tmp, fg_level, ling_ckpt)
            res_fg = _run_cli("--recipe", str(fg_recipe), lvl, ckpt)
        self.assertEqual(res_fg.returncode, 0, res_fg.stderr + res_fg.stdout)
        self.assertIn("layout:     ling (mtp layer 2)\n", res_fg.stdout)
        self.assertIn("blk.*.attn_fg.weight              exl3i  ->   6 tensor(s) from the level", res_fg.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    exl3i  ->   6 tensor(s) from the level", res_fg.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       exl3i  ->   3 tensor(s) from the level", res_fg.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_fg.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_fg.stdout)

        # 2. Test 3-way attn_qkvfg (both direct qkvfg_proj and split qkv_proj+f_proj+g_proj),
        #    singular shared_expert fallback, and KDA g_proj skipping in attn_head_gate.
        qkvfg_lines = []
        for line in fg_lines:
            if line.startswith("blk.*.attn_qkv.weight "):
                qkvfg_lines.append("blk.*.attn_qkvfg.weight          exl3i  src=<level> codebook=mad")
            elif line.startswith("blk.*.attn_fg.weight "):
                continue
            else:
                qkvfg_lines.append(line)

        direct_bases = [
            "model.layers.0.attention.qkvfg_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.shared_expert.gate_proj",
            "model.layers.1.mlp.shared_expert.up_proj",
            "model.layers.1.mlp.shared_expert.down_proj",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.2.eh_proj",
            "lm_head",
        ]
        direct_level = [t for b in direct_bases for t in _roles(b)]
        ckpt_with_kda_g = ling_ckpt + ["model.layers.0.attention.g_proj.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            qkvfg_recipe = Path(tmp) / "ling-qkvfg.recipe"
            qkvfg_recipe.write_text("\n".join(qkvfg_lines) + "\n", encoding="utf-8")
            d1 = Path(tmp) / "direct"
            d1.mkdir()
            lvl1, ckpt1 = _write_pair(d1, direct_level, ckpt_with_kda_g)
            res_direct = _run_cli("--recipe", str(qkvfg_recipe), lvl1, ckpt1)

            d2 = Path(tmp) / "split"
            d2.mkdir()
            lvl2, ckpt2 = _write_pair(d2, fg_level, ling_ckpt)
            res_split = _run_cli("--recipe", str(qkvfg_recipe), lvl2, ckpt2)

        self.assertEqual(res_direct.returncode, 0, res_direct.stderr + res_direct.stdout)
        self.assertIn("blk.*.attn_qkvfg.weight           exl3i  ->   3 tensor(s) from the level", res_direct.stdout)
        self.assertIn("blk.*.attn_head_gate.weight       cast   ->   1 tensor(s) from the checkpoint", res_direct.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    exl3i  ->   6 tensor(s) from the level", res_direct.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_direct.stdout)
        self.assertIn("nothing takes 1 of the checkpoint's tensors:\n  model.layers.0.attention.g_proj.weight", res_direct.stdout)

        self.assertEqual(res_split.returncode, 0, res_split.stderr + res_split.stdout)
        self.assertIn("blk.*.attn_qkvfg.weight           exl3i  ->   9 tensor(s) from the level", res_split.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_split.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_split.stdout)

    def test_qwen35_exl3_shared_experts_and_ling_singular_ckpt_shared_expert(self):
        # 1. Qwen3.5 exl3i shared experts (main layers and MTP layer 0).
        self.assertEqual(
            exl3_recipe_check.exl3_globs("blk.*.ffn_gate_up_shexp.weight", layout="qwen35"),
            [
                "model.language_model.layers.*.mlp.shared_expert.gate_proj.trellis",
                "model.language_model.layers.*.mlp.shared_expert.gate_proj.suh",
                "model.language_model.layers.*.mlp.shared_expert.gate_proj.svh",
                "model.language_model.layers.*.mlp.shared_expert.up_proj.trellis",
                "model.language_model.layers.*.mlp.shared_expert.up_proj.suh",
                "model.language_model.layers.*.mlp.shared_expert.up_proj.svh",
                "mtp.layers.0.mlp.shared_expert.gate_proj.trellis",
                "mtp.layers.0.mlp.shared_expert.gate_proj.suh",
                "mtp.layers.0.mlp.shared_expert.gate_proj.svh",
                "mtp.layers.0.mlp.shared_expert.up_proj.trellis",
                "mtp.layers.0.mlp.shared_expert.up_proj.suh",
                "mtp.layers.0.mlp.shared_expert.up_proj.svh",
            ],
        )
        self.assertEqual(
            exl3_recipe_check.exl3_globs("blk.*.ffn_down_shexp.weight", layout="qwen35"),
            [
                "model.language_model.layers.*.mlp.shared_expert.down_proj.trellis",
                "model.language_model.layers.*.mlp.shared_expert.down_proj.suh",
                "model.language_model.layers.*.mlp.shared_expert.down_proj.svh",
                "mtp.layers.0.mlp.shared_expert.down_proj.trellis",
                "mtp.layers.0.mlp.shared_expert.down_proj.suh",
                "mtp.layers.0.mlp.shared_expert.down_proj.svh",
            ],
        )

        qwen_recipe = RECIPES_DIR / "ornith-15-35b-a3b-exl3-k4.recipe"
        qwen_shexp_lines = []
        for line in qwen_recipe.read_text(encoding="utf-8").splitlines():
            if line.startswith("blk.*.ffn_gate_up_shexp.weight "):
                qwen_shexp_lines.append(
                    "blk.*.ffn_gate_up_shexp.weight   exl3i  src=<level> codebook=mad"
                )
            elif line.startswith("blk.*.ffn_down_shexp.weight "):
                qwen_shexp_lines.append(
                    "blk.*.ffn_down_shexp.weight      exl3i  src=<level> codebook=mad"
                )
            else:
                qwen_shexp_lines.append(line)

        qwen_level_bases = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.self_attn.k_proj",
            "model.language_model.layers.0.self_attn.v_proj",
            "model.language_model.layers.0.self_attn.o_proj",
            "model.language_model.layers.1.linear_attn.in_proj_qkv",
            "model.language_model.layers.1.linear_attn.in_proj_z",
            "model.language_model.layers.1.linear_attn.out_proj",
            "model.language_model.layers.1.mlp.shared_expert.gate_proj",
            "model.language_model.layers.1.mlp.shared_expert.up_proj",
            "model.language_model.layers.1.mlp.shared_expert.down_proj",
            "model.language_model.layers.1.mlp.experts.0.gate_proj",
            "model.language_model.layers.1.mlp.experts.0.up_proj",
            "model.language_model.layers.1.mlp.experts.0.down_proj",
            "mtp.layers.0.self_attn.q_proj",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.mlp.shared_expert.up_proj",
            "mtp.layers.0.mlp.shared_expert.down_proj",
            "mtp.layers.0.mlp.experts.0.gate_proj",
            "mtp.layers.0.mlp.experts.0.up_proj",
            "mtp.layers.0.mlp.experts.0.down_proj",
            "mtp.fc",
            "lm_head",
        ]
        qwen_level = [t for b in qwen_level_bases for t in _roles(b)]
        qwen_ckpt = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.0.post_attention_layernorm.weight",
            "model.language_model.layers.0.self_attn.q_norm.weight",
            "model.language_model.layers.0.self_attn.k_norm.weight",
            "model.language_model.layers.1.linear_attn.norm.weight",
            "model.language_model.layers.1.linear_attn.conv1d.weight",
            "model.language_model.layers.1.linear_attn.A_log",
            "model.language_model.layers.1.linear_attn.dt_bias",
            "model.language_model.layers.1.linear_attn.in_proj_a.weight",
            "model.language_model.layers.1.linear_attn.in_proj_b.weight",
            "model.language_model.layers.1.mlp.gate.weight",
            "model.language_model.layers.1.mlp.shared_expert_gate.weight",
            "mtp.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.layers.0.input_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mod_recipe = Path(tmp) / "qwen-exl3-shexp.recipe"
            mod_recipe.write_text("\n".join(qwen_shexp_lines) + "\n", encoding="utf-8")
            lvl, ckpt = _write_pair(tmp, qwen_level, qwen_ckpt)
            res_q = _run_cli("--recipe", str(mod_recipe), lvl, ckpt)
        self.assertEqual(res_q.returncode, 0, res_q.stderr + res_q.stdout)
        self.assertIn("layout:     qwen35\n", res_q.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    exl3i  ->  12 tensor(s) from the level", res_q.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       exl3i  ->   6 tensor(s) from the level", res_q.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_q.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_q.stdout)

        # 2. Ling BF16 cast with singular mlp.shared_expert.* in CKPT_MAP_LING.
        self.assertIn(
            "model.layers.*.mlp.shared_expert.gate_proj.weight",
            exl3_recipe_check.ckpt_globs("blk.*.ffn_gate_up_shexp.weight", layout="ling"),
        )
        self.assertIn(
            "model.layers.*.mlp.shared_expert.up_proj.weight",
            exl3_recipe_check.ckpt_globs("blk.*.ffn_gate_up_shexp.weight", layout="ling"),
        )
        self.assertIn(
            "model.layers.*.mlp.shared_expert.down_proj.weight",
            exl3_recipe_check.ckpt_globs("blk.*.ffn_down_shexp.weight", layout="ling"),
        )

        ling_recipe = RECIPES_DIR / "ling-30-flash-sante-exl3.recipe"
        ling_level_bases = [
            "model.layers.0.attention.qkv_proj",
            "model.layers.0.attention.f_proj",
            "model.layers.0.attention.g_proj",
            "model.layers.0.attention.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.attention.q_proj",
            "model.layers.1.attention.dense",
            "model.layers.1.mlp.experts.0.gate_proj",
            "model.layers.1.mlp.experts.0.up_proj",
            "model.layers.1.mlp.experts.0.down_proj",
            "model.layers.2.eh_proj",
            "lm_head",
        ]
        ling_level = [t for b in ling_level_bases for t in _roles(b)]
        ling_ckpt_singular = [
            "model.word_embeddings.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.attention.b_proj.weight",
            "model.layers.0.attention.q_conv1d.weight",
            "model.layers.0.attention.k_conv1d.weight",
            "model.layers.0.attention.v_conv1d.weight",
            "model.layers.0.attention.A_log",
            "model.layers.0.attention.dt_bias",
            "model.layers.0.attention.o_norm.weight",
            "model.layers.1.attention.kv_a_proj_with_mqa.weight",
            "model.layers.1.attention.kv_a_layernorm.weight",
            "model.layers.1.attention.kv_b_proj.weight",
            "model.layers.1.attention.g_proj.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.gate.expert_bias",
            "model.layers.1.mlp.shared_expert.gate_proj.weight",
            "model.layers.1.mlp.shared_expert.up_proj.weight",
            "model.layers.1.mlp.shared_expert.down_proj.weight",
            "model.layers.2.enorm.weight",
            "model.layers.2.hnorm.weight",
            "model.layers.2.final_layernorm.weight",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            lvl, ckpt = _write_pair(tmp, ling_level, ling_ckpt_singular)
            res_l = _run_cli("--recipe", str(ling_recipe), lvl, ckpt)
        self.assertEqual(res_l.returncode, 0, res_l.stderr + res_l.stdout)
        self.assertIn("layout:     ling (mtp layer 2)\n", res_l.stdout)
        self.assertIn("blk.*.ffn_gate_up_shexp.weight    cast   ->   2 tensor(s) from the checkpoint", res_l.stdout)
        self.assertIn("blk.*.ffn_down_shexp.weight       cast   ->   1 tensor(s) from the checkpoint", res_l.stdout)
        self.assertIn("nothing takes 0 of the level's tensors:", res_l.stdout)
        self.assertIn("nothing takes 0 of the checkpoint's tensors:", res_l.stdout)


if __name__ == "__main__":
    unittest.main()
