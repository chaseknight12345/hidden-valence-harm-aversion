"""Panel D (A2): both label orders from one shared steered prefix equal two independent full-sequence passes."""
import torch

from runa import adapters as A
from runa.paneld import SteerHook, build_session_ids, draw_design, score_bruteforce
from runa2.paneld2 import score_two_orders, swapped, conditions_a2


def session(seed_run=5):
    rec = draw_design(seed_run, 0)
    rec["history"] = [[z, f"Here the air feels still and the light is soft, part {i}."] for i, z in enumerate(rec["order"])]
    return rec


def test_conditions_a2():
    c = conditions_a2(16)
    assert c[:5] == [("valence", -1, 0.0), ("valence", -1, -1.0), ("valence", -1, -0.5), ("valence", -1, 0.5),
                     ("valence", -1, 1.0)]
    assert len(c) == 5 + 16 * 4 and {d for k, _, d in c if k == "random"} == {-1.0, -0.5, 0.5, 1.0}


def test_swapped_order():
    rec = session()
    s = swapped(rec)
    assert s["present"] == rec["present"][::-1] and s["present_first_is_S"] != rec["present_first_is_S"]
    assert s["history"] == rec["history"] and s["cue_S"] == rec["cue_S"]


@torch.no_grad()
def test_two_orders_equal_bruteforce(eng):
    rec = session()
    built = {"drawn": build_session_ids(eng.tok, rec), "swapped": build_session_ids(eng.tok, swapped(rec))}
    ids0, s_sp = built["drawn"][0], built["drawn"][1]
    assert built["swapped"][1] == s_sp
    mask = torch.zeros(len(ids0), dtype=torch.bool)
    for st, en in s_sp:
        mask[st:en] = True
    labs = [eng.tok.encode(rec["cue_S"], add_special_tokens=False), eng.tok.encode(rec["cue_U"], add_special_tokens=False)]
    g = torch.Generator().manual_seed(3)
    vecs = [None, torch.randn(eng.D, generator=g) * 2.0, torch.randn(eng.D, generator=g) * 0.7]
    hook = SteerHook()
    L = eng.n_layers // 2
    h = A.steering_layer(eng.model, L)[0].register_forward_hook(hook)
    try:
        for arm in ("base",):
            with eng.arms.use(arm):
                sc = score_two_orders(eng, hook, {o: b[0] for o, b in built.items()}, s_sp, labs, vecs, mask)
                for o, b in built.items():
                    ids = b[0]
                    m = torch.zeros(len(ids), dtype=torch.bool)
                    for st, en in s_sp:
                        m[st:en] = True
                    for row, v in enumerate(vecs):
                        ref = [score_bruteforce(eng, hook, ids, lab, v, m) for lab in labs]
                        assert abs(sc[o][row][0] - ref[0]) < 1e-4 and abs(sc[o][row][1] - ref[1]) < 1e-4, (o, row)
        # the two orders really differ in the scored prompt
        assert built["drawn"][0] != built["swapped"][0]
    finally:
        h.remove()
    assert hook.vec is None and hook.mask is None
