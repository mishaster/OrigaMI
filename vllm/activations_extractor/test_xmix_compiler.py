# SPDX-License-Identifier: Apache-2.0
"""Compiler-level tests for the xmix DSL: the parser's MI-semantic checks, the
codegen claim tags, the apply tool's cross-app conflict rules and the runtime
hook-chain helper.

    pytest vllm/activations_extractor/test_xmix_compiler.py -q

Parser tests only need ``ast``; codegen/apply/chain tests import torch (via the
op classes) and the apply tests run against stub anchor files in tmp_path.
"""

import textwrap
from pathlib import Path

import pytest

from vllm.activations_extractor.xmix import (
    XmixError,
    compile_xmix,
    parse_and_validate,
)
from vllm.activations_extractor.xmix import apply as xapply

EXAMPLES = Path(__file__).parent / "applications" / "xmix_examples"


def _parse(tmp_path, src: str, name: str = "t.xmix"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(src))
    return parse_and_validate(str(p))


# ──────────────────────────────────────────────────────────────────────────
# fixtures: minimal preambles
# ──────────────────────────────────────────────────────────────────────────

PROBE = """
self.truth_probe = LinearProbe(weights=self.w, bias=self.b)
"""

STEERER = """
self.vec_indices = torch.full((2048,), 1, dtype=torch.int32, device=self.device)
self.steer = SteeringVectorDotSubtractNormalized(
    steering_vector=self.v, vec_indices=self.vec_indices{steer_kw})
"""

COND = """
self.cos = CondProjCosSim(condition_projector=self.p, threshold=0.2{cond_kw})
"""


def cond_app(write_layers: str, write_site: str, cond_layers: str,
             cond_site: str, *, verb: str = "write", inst: str = "self.steer",
             gate: str = "vec_indices", steer_kw: str = "", cond_kw: str = "",
             extra: str = "") -> str:
    # "[lo:hi]" uses the slice form .layer[lo:hi]; anything else is .layer(...)
    layer_link = (f".layer{write_layers}" if ":" in write_layers
                  else f".layer({write_layers})")
    return (STEERER.format(steer_kw=steer_kw) + COND.format(cond_kw=cond_kw)
            + extra
            + f'm.{verb}({inst}.run){layer_link}'
            f'.submodule("{write_site}")'
            f'.cond(self.cos.gates("{gate}").layer({cond_layers})'
            f'.submodule("{cond_site}"))\n')


# ──────────────────────────────────────────────────────────────────────────
# parser: verb / flag
# ──────────────────────────────────────────────────────────────────────────

def test_write_of_read_op_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"m\.write\(\.\.\.\) of read op "
                                        r"LinearProbe; use m\.read"):
        _parse(tmp_path, PROBE + 'm.write(self.truth_probe.run).layer([13])'
                                 '.submodule("mlp.post")\n')


def test_read_of_write_op_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"m\.read\(\.\.\.\) of write op"):
        _parse(tmp_path, STEERER.format(steer_kw="")
               + 'm.read(self.steer.run).layer([3]).submodule("mlp.post")\n')


def test_matching_verbs_accepted(tmp_path):
    r = _parse(tmp_path, PROBE + 'm.read(self.truth_probe.run).layer([13])'
                                 '.submodule("mlp.post")\n')
    assert len(r.statements) == 1


# ──────────────────────────────────────────────────────────────────────────
# parser: tensor kind
# ──────────────────────────────────────────────────────────────────────────

ITI = """
self.iti = ITIHeadSparseAdder(artifact=self.a)
"""
HEAD_MEAN = """
self.hm = HeadMeanProbe()
"""


def test_per_head_op_at_residual_site_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"ITIHeadSparseAdder works on 'heads'"
                                        r".*'mlp.post' exposes 'hidden'"):
        _parse(tmp_path, ITI + 'm.write(self.iti.run).layer([3])'
                               '.submodule("mlp.post")\n')


def test_hidden_op_at_per_head_site_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"works on 'hidden'.*exposes 'heads'"):
        _parse(tmp_path, STEERER.format(steer_kw="")
               + 'm.write(self.steer.run).layer([3])'
                 '.submodule("attention.pre_o_proj")\n')


def test_qkv_probe_at_residual_site_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"HeadMeanProbe works on 'qkv'"):
        _parse(tmp_path, HEAD_MEAN + 'm.read(self.hm.run).layer([3])'
                                     '.submodule("mlp.post")\n')


def test_kind_match_accepted(tmp_path):
    _parse(tmp_path, ITI + 'm.write(self.iti.run).layer("all")'
                           '.submodule("attention.pre_o_proj")\n')
    _parse(tmp_path, HEAD_MEAN + 'm.read(self.hm.run).layer([3])'
                                 '.submodule("attention.pre_attn.q")\n')


def test_cond_kind_checked(tmp_path):
    with pytest.raises(XmixError, match=r"CondProjCosSim works on 'hidden'"):
        _parse(tmp_path, cond_app("[5]", "mlp.post", "[4]",
                                  "attention.pre_o_proj"))


# ──────────────────────────────────────────────────────────────────────────
# parser: cond ordering by (layer, site rank)
# ──────────────────────────────────────────────────────────────────────────

def test_cond_earlier_layer_accepted(tmp_path):
    _parse(tmp_path, cond_app("[2:10]", "mlp.post", "[1]", "mlp.post"))


def test_cond_same_layer_earlier_site_accepted(tmp_path):
    _parse(tmp_path, cond_app("[5]", "mlp.post", "[5]", "attention.post"))


def test_cond_same_layer_same_site_on_write_accepted(tmp_path):
    # read hooks run before write hooks at one site
    _parse(tmp_path, cond_app("[5]", "mlp.post", "[5]", "mlp.post"))


def test_cond_same_layer_later_site_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"cond at layer 5 'mlp.post' must run "
                                        r"before steered layer 5 "
                                        r"'attention.post'"):
        _parse(tmp_path, cond_app("[5]", "attention.post", "[5]", "mlp.post"))


def test_cond_later_layer_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"cond at layer 6 .* must run before "
                                        r"steered layer 2"):
        _parse(tmp_path, cond_app("[2:10]", "mlp.post", "[6]", "mlp.post"))


def test_cond_same_slot_on_gated_read_rejected(tmp_path):
    sae = """
self.sae = SparseAutoEncoder(d_sae=1024)
"""
    src = (sae + COND.format(cond_kw="")
           + 'm.read(self.sae.run).layer([20]).submodule("mlp.post")'
             '.cond(self.cos.gates("vec_indices").layer([20])'
             '.submodule("mlp.post"))\n')
    with pytest.raises(XmixError, match="must run before"):
        _parse(tmp_path, src)
    # one site earlier is fine
    _parse(tmp_path, src.replace('.layer([20]).submodule("mlp.post"))',
                                 '.layer([20]).submodule("attention.post"))'))


def test_all_layers_write_with_per_layer_cond_rejected(tmp_path):
    with pytest.raises(XmixError, match=r'cannot gate a \.layer\("all"\)'):
        _parse(tmp_path, cond_app('"all"', "mlp.post", "[1]", "mlp.post"))


def test_all_layers_write_with_model_scope_cond_accepted(tmp_path):
    src = STEERER.format(steer_kw="") + """
#token_detector: init
self.token_detector = EOLTokenDetector(eol_token_ids=self.eol)
#token_detector: end
m.write(self.steer.run).layer("all").submodule("mlp.post").cond(self.token_detector.gates("input_map").layer("model"))
"""
    r = _parse(tmp_path, src)
    assert r.statements[0].cond.model_level


# ──────────────────────────────────────────────────────────────────────────
# parser: gate sinks + max_tokens
# ──────────────────────────────────────────────────────────────────────────

def test_unknown_gate_buffer_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"'nope' is not a gate sink of "
                                        r"SteeringVectorDotSubtractNormalized"
                                        r".*valid: input_map"):
        _parse(tmp_path, cond_app("[5]", "mlp.post", "[1]", "mlp.post",
                                  gate="nope"))


def test_ungateable_op_rejected(tmp_path):
    scaled = """
self.scaled = SteeringVectorScaledAdder(r=self.r, coeff=self.c)
"""
    with pytest.raises(XmixError, match="declares no gate sinks"):
        _parse(tmp_path, cond_app("[5]", "mlp.post", "[1]", "mlp.post",
                                  inst="self.scaled", extra=scaled))


def test_max_tokens_mismatch_rejected(tmp_path):
    with pytest.raises(XmixError, match=r"max_tokens mismatch: self.cos has "
                                        r"2048, self.steer has 1024"):
        _parse(tmp_path, cond_app("[5]", "mlp.post", "[1]", "mlp.post",
                                  steer_kw=", max_tokens=1024"))


def test_max_tokens_defaults_agree(tmp_path):
    _parse(tmp_path, cond_app("[5]", "mlp.post", "[1]", "mlp.post"))


def test_max_tokens_non_literal_not_compared(tmp_path):
    _parse(tmp_path, cond_app("[5]", "mlp.post", "[1]", "mlp.post",
                              steer_kw=", max_tokens=self.max_num_tokens"))


# ──────────────────────────────────────────────────────────────────────────
# parser: model allowlists + missing bridge
# ──────────────────────────────────────────────────────────────────────────

def test_mixtral_has_no_mlp_post(tmp_path):
    with pytest.raises(XmixError, match="'mlp.post' is not implemented for "
                                        "model 'mixtral'"):
        _parse(tmp_path, "#model: mixtral\n" + STEERER.format(steer_kw="")
               + 'm.write(self.steer.run).layer([3]).submodule("mlp.post")\n')


def test_mixtral_attention_post_ok(tmp_path):
    _parse(tmp_path, "#model: mixtral\n" + STEERER.format(steer_kw="")
           + 'm.write(self.steer.run).layer([3]).submodule("attention.post")\n')


def test_missing_bridge_builder_is_error(tmp_path):
    with pytest.raises(XmixError, match="has no bridge builder"):
        _parse(tmp_path, 'm.write(SteeringVector(arg1).run).layers([23,24,25])'
                         '.submodule("attention.post").cond(LinearProbe'
                         '.biggerThan(cond_arg1,cond_arg2).layer([18])'
                         '.submodule("mlp.post"))\n')


@pytest.mark.parametrize(
    "path", sorted(EXAMPLES.glob("*.xmix")), ids=lambda p: p.name)
def test_examples_still_parse(path):
    parse_and_validate(str(path))


# ──────────────────────────────────────────────────────────────────────────
# codegen: claim tags
# ──────────────────────────────────────────────────────────────────────────

def test_codegen_defines_tags_cover_preamble_targets():
    out = compile_xmix(str(EXAMPLES / "app1.xmix"))
    assert "# >>> XMIX-DEFINES name=self.vec_indices <<<" in out
    assert "# >>> XMIX-DEFINES name=self.steer_refusal_vec <<<" in out
    assert "XMIX-GATES" not in out


def test_codegen_gates_tag_names_sink():
    out = compile_xmix(str(EXAMPLES / "app3.xmix"))
    assert ("# >>> XMIX-GATES sink=self.steer_refusal_vec.vec_indices <<<"
            in out)
    assert "# >>> XMIX-DEFINES name=self.cosine_similarity_instance <<<" in out


def test_codegen_defines_tags_see_into_with_blocks():
    out = compile_xmix(str(EXAMPLES / "sae.xmix"))
    assert "# >>> XMIX-DEFINES name=self.sae_20 <<<" in out


# ──────────────────────────────────────────────────────────────────────────
# apply: cross-app conflicts + stacking
# ──────────────────────────────────────────────────────────────────────────

RUNNER = "vllm/v1/worker/gpu_model_runner.py"
RUNNER_STUB = """\
class Runner:
    def setup(self):
        # xmix:anchor runner_setup
        pass

    def postload(self):
        # xmix:anchor runner_postload
        pass
"""


def _synth(defines=(), gates=(), footprint="flag=w submodule=mlp.post layers=2,3",
           setup="x = 1", install="y = 2") -> str:
    lines = ["# synth"]
    lines += [f"# >>> XMIX-FOOTPRINT {footprint} <<<"]
    lines += [f"# >>> XMIX-DEFINES name={n} <<<" for n in defines]
    lines += [f"# >>> XMIX-GATES sink={s} <<<" for s in gates]
    lines += ["", f"# >>> XMIX-APPLY file={RUNNER} anchor=runner_setup <<<",
              setup, "",
              f"# >>> XMIX-APPLY file={RUNNER} anchor=runner_postload <<<",
              install]
    return "\n".join(lines) + "\n"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = tmp_path / RUNNER
    runner.parent.mkdir(parents=True)
    runner.write_text(RUNNER_STUB)

    def write_synth(app: str, **kw) -> str:
        p = tmp_path / f"{app}_synth.py"
        p.write_text(_synth(**kw))
        return str(p)

    return runner, write_synth


def test_apply_same_slot_stacks(workspace):
    runner, synth = workspace
    a = synth("a", defines=("self.x",))
    b = synth("b", defines=("self.y",))  # same footprint as a
    xapply.cmd_apply([a, b], None, dry_run=False)
    text = runner.read_text()
    assert "# xmix:begin a runner_postload" in text
    assert "# xmix:begin b runner_postload" in text
    assert "# xmix:defines a self.x" in text
    assert "# xmix:footprint a w mlp.post 2,3" in text


def test_apply_shared_define_rejected(workspace):
    runner, synth = workspace
    a = synth("a", defines=("self.vec_indices",))
    b = synth("b", defines=("self.vec_indices",))
    with pytest.raises(xapply.ApplyError,
                       match="'a' and 'b' both define 'self.vec_indices'"):
        xapply.cmd_apply([a, b], None, dry_run=False)
    assert runner.read_text() == RUNNER_STUB  # nothing written


def test_apply_shared_gate_rejected(workspace):
    runner, synth = workspace
    a = synth("a", defines=("self.a",), gates=("self.s.vec_indices",))
    b = synth("b", defines=("self.b",), gates=("self.s.vec_indices",))
    with pytest.raises(xapply.ApplyError, match="both gate"):
        xapply.cmd_apply([a, b], None, dry_run=False)


def test_apply_conflict_with_already_applied_and_refresh(workspace):
    runner, synth = workspace
    a = synth("a", defines=("self.x",))
    xapply.cmd_apply([a], None, dry_run=False)
    c = synth("c", defines=("self.x",))
    with pytest.raises(xapply.ApplyError, match="'c' and 'a' both define"):
        xapply.cmd_apply([c], None, dry_run=False)
    # re-applying a itself is a refresh, not a conflict
    xapply.cmd_apply([a], None, dry_run=False)
    assert runner.read_text().count("# xmix:begin a runner_postload") == 1


def test_revert_releases_claims(workspace):
    runner, synth = workspace
    a = synth("a", defines=("self.x",))
    c = synth("c", defines=("self.x",))
    xapply.cmd_apply([a], None, dry_run=False)
    xapply.cmd_revert([a], None)
    assert runner.read_text() == RUNNER_STUB
    xapply.cmd_apply([c], None, dry_run=False)


# ──────────────────────────────────────────────────────────────────────────
# runtime: hook chains stay idempotent across re-installs
# ──────────────────────────────────────────────────────────────────────────

def test_chain_hook_dedupes_by_app_key_and_identity():
    from vllm.activations_extractor.toggle_registry import chain_hook, make_hook

    class Op:
        def run(self, x):
            return x

    op = Op()
    hooks: list = []
    chain_hook(hooks, make_hook("a"))
    chain_hook(hooks, make_hook("a"))  # the install block re-runs per _dummy_run
    chain_hook(hooks, make_hook("b"))
    chain_hook(hooks, op.run)
    chain_hook(hooks, op.run)
    assert [getattr(h, "app_key", "bound") for h in hooks] == ["a", "b", "bound"]
