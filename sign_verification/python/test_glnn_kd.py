"""glnn_kd: BatchNorm folding is exact, the inductive split hides its nodes, losses and the
loop behave as GLNN's, and augmented copies stay well-formed graphs."""
import torch
import torch.nn.functional as F

import glnn_kd as G


def trained_bn_student(act="relu"):
    torch.manual_seed(0)
    s = G.Student(8, 16, 3, 2, act=act, dropout=0.2, norm="batch")
    opt = torch.optim.SGD(s.parameters(), lr=0.1)
    for _ in range(20):  # move running stats and affine params away from their init
        loss = s(torch.randn(64, 8) * 3 + 1).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return s.eval()


def test_fold_batchnorm_is_exact():
    x = torch.randn(50, 8) * 3 + 1
    for act, kind in (("relu", "node"), ("tanh", "graph")):
        s = trained_bn_student(act)
        with torch.no_grad():
            assert torch.allclose(s(x), s.plain(kind)(x), atol=1e-5)


def test_plain_without_norm_is_the_same_network():
    torch.manual_seed(1)
    s = G.Student(8, 16, 3, 2, act="relu", dropout=0.5).eval()
    with torch.no_grad():
        assert torch.allclose(s(torch.ones(4, 8)), s.plain("node")(torch.ones(4, 8)), atol=1e-6)


def test_inductive_split_is_disjoint_and_hidden():
    test = torch.arange(100, 200)
    ind, obs_test = G.inductive_split(test, 0.2, seed=0)
    assert len(ind) == 20 and len(obs_test) == 80
    assert set(ind.tolist()).isdisjoint(obs_test.tolist())
    assert set(ind.tolist()) | set(obs_test.tolist()) == set(test.tolist())
    obs = G.observed_nodes(250, ind)
    assert len(obs) == 230 and set(obs.tolist()).isdisjoint(ind.tolist())
    again, _ = G.inductive_split(test, 0.2, seed=0)
    assert torch.equal(ind, again)


def test_soft_loss_matches_kl_and_vanishes_at_teacher():
    torch.manual_seed(2)
    s, t = torch.randn(10, 4), torch.randn(10, 4)
    ref = F.kl_div(F.log_softmax(s, -1), F.softmax(t, -1), reduction="batchmean")
    assert torch.isclose(G.soft_loss(s, t, 1.0), ref, atol=1e-6)
    assert G.soft_loss(t, t, 4.0).abs() < 1e-6
    # multi-label: minimised at the teacher's logits
    t = torch.randn(10, 5)
    assert G.soft_loss(t, t, 2.0, True) < G.soft_loss(t + 1.0, t, 2.0, True)


def test_fit_beats_chance_and_mlp_path_runs():
    torch.manual_seed(3)
    x = torch.randn(400, 6)
    y = (x[:, 0] > 0).long()
    teacher = torch.stack([-x[:, 0], x[:, 0]], 1) * 3
    acc = lambda out, yy: (out.argmax(-1) == yy).float().mean().item()
    dev = lambda t: t.to(G.DEVICE)
    prob = G.Problem(dev(x[:20]), dev(y[:20]), dev(x[300:]), dev(y[300:]), acc,
                     soft=(dev(x[:300]), dev(teacher[:300])))
    _, info = G.fit(G.Student(6, 16, 2, 1), prob, lam=0.0, max_epoch=60, patience=60, batch_size=64)
    assert info["val_metric"] > 0.9
    prob.soft = None
    _, info = G.fit(G.Student(6, 16, 2, 1), prob, max_epoch=30, patience=30)
    assert info["val_metric"] > 0.6


def test_augmentations_keep_graphs_well_formed():
    gen = torch.Generator().manual_seed(4)
    x = torch.randn(30, 5)
    ei = torch.randint(0, 30, (2, 80))
    ei = torch.unique(torch.cat([ei, ei.flip(0)], 1), dim=1)
    for kind, scale in G.AUGMENTS:
        xa, ea, keep = G.augment(x, ei, kind, scale, x.std(0), gen)
        assert ea.numel() == 0 or int(ea.max()) < len(xa)
        assert keep is None or int(keep.sum()) == len(xa)
        assert xa.shape[1] == 5
    _, ea, _ = G.augment(x, ei, "dropedge", 0.5, x.std(0), gen)
    pairs = set(map(tuple, ea.t().tolist()))
    assert all((b, a) in pairs for a, b in pairs)  # still undirected


def test_sample_configs_are_unique_and_deterministic():
    a, b = G.sample_configs(30, [64, 128]), G.sample_configs(30, [64, 128])
    assert a == b and len({tuple(sorted(c.items())) for c in a}) == 30
