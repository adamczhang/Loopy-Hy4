import sys
src, out, which = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
muts = {
 "M1_virtual_writes_real_cache": ("            layer.attn.layer = id;\n", "            layer.attn.layer = i;\n"),
 "M2_no_pass_input_save": ("            RAD_ISSUE_N(c, m.save_prev, T, brows(m.tr.h, T), brows(m.loop_prev, T));\n", "            ;\n"),
 "M3_no_core_target_decline": ("            m.df.refuse(\"a DFly2 target layer lies inside the Hy4 loop core\");\n", "            ;\n"),
 "M4_dfly_off_under_loop": ("    const bool dfly = s.dfly_layers > 0 && ctx->max_spec > 0 && dfly_present;\n", "    const bool dfly = !m.loop.graph_on() && s.dfly_layers > 0 && ctx->max_spec > 0 && dfly_present;\n"),
}
a, b = muts[which]
assert s.count(a) == 1, which
open(out, "w").write(s.replace(a, b))
