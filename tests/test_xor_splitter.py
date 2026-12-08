import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from vsapy import VsaBase, VsaType, bind
from vsapy.cspvec import CSPvec
from vsapy.role_vectors import RoleVecs


def bsc(bits):
    return VsaBase(bits, vsa_type=VsaType.BSC)


def leaves(words, roles):
    return [CSPvec("leaf", [bsc(word)], roles) for word in words]


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_xor_splitter_parity_chained_votes_and_stop(count):
    rng = np.random.default_rng(81)
    words = rng.integers(0, 2, (count, 4096), dtype=np.uint8)
    roles = RoleVecs(4096, random_seed=91)
    children = leaves(words, roles)
    node = CSPvec("parent", children, roles, use_xor_splitter=True)
    stop = bind(np.roll(children[-1].myvec, 1), roles.stopvec)
    genuine_and_stop = [child.myvec for child in children] + [stop]
    votes = node.permveclist(genuine_and_stop)
    raw = np.asarray(votes[0].sum(votes))
    expected = genuine_and_stop.copy()
    if count % 2:
        role = np.asarray(roles.random_splitter).copy()
        for index, word in enumerate(words):
            role ^= np.roll(word, index)
        expected.append(bsc(role))
        tied = 2 * raw == count + 1
        np.testing.assert_array_equal(node.myvec[~tied], (2 * raw > count + 1)[~tied])
    expected_terms = node.permveclist(expected)
    np.testing.assert_array_equal(node.rawvec, expected_terms[0].sum(expected_terms))
    np.testing.assert_array_equal(node.stopvec, stop)
    assert node.chunksize == count
    assert node.vec_cnt == count + 1 + count % 2
    assert node.chunklist == children
    assert node.use_xor_splitter is True
    revealed_stop = node.recover_stop_vec_from_vec_count(node.myvec, count + 1)
    assert node.check_for_stopvec(revealed_stop)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_xor_flag_preserves_terminal_compounds(count):
    roles = RoleVecs(512, random_seed=93)
    words = [roles.symbol_dict[c] for c in "abcd"[:count]]
    baseline = CSPvec("terminal", words.copy(), roles)
    fixed = CSPvec("terminal", words.copy(), roles, use_xor_splitter=False)
    alternate = CSPvec("terminal", words.copy(), roles, use_xor_splitter=True)
    np.testing.assert_array_equal(baseline.rawvec, fixed.rawvec)
    np.testing.assert_array_equal(baseline.packed, alternate.packed)
    assert baseline.use_xor_splitter is False


def test_options_are_exclusive_and_other_backends_are_rejected():
    roles = RoleVecs(512, random_seed=95)
    with pytest.raises(ValueError, match="mutually exclusive"):
        CSPvec("conflict", [roles.symbol_dict["a"]], roles,
               use_xor_splitter=True, use_fixed_splitter=True)
    hrr_roles = RoleVecs(512, random_seed=95, vsa_type=VsaType.HRR)
    with pytest.raises(ValueError, match="BSC and Tern only"):
        CSPvec("HRR", [hrr_roles.symbol_dict["a"]], hrr_roles, use_xor_splitter=True)


@pytest.mark.parametrize("count", [2, 3, 5])
def test_tern_splitter_uses_bipolar_binding_and_is_deterministic(count):
    roles = RoleVecs(4096, random_seed=201, vsa_type=VsaType.Tern)
    children = [CSPvec(letter, [roles.symbol_dict[letter]], roles)
                for letter in "abcde"[:count]]
    np.random.seed(12)
    node = CSPvec("parent", children, roles, use_xor_splitter=True)
    np.random.seed(31)
    rebuilt = CSPvec("parent", children, roles, use_xor_splitter=True)
    np.testing.assert_array_equal(node.packed, rebuilt.packed)
    fillers = [child.myvec for child in children]
    stop = bind(np.roll(fillers[-1], 1), roles.stopvec)
    terms = node.permveclist([*fillers, stop])
    raw = np.asarray(terms[0].sum(terms))
    if count % 2:
        splitter = roles.random_splitter
        for position, child in enumerate(fillers):
            splitter = bind(splitter, np.roll(child, position))
        terms = node.permveclist([*fillers, stop, splitter])
    np.testing.assert_array_equal(node.rawvec, terms[0].sum(terms))
    np.testing.assert_array_equal(node.myvec[raw != 0], np.sign(raw[raw != 0]))
    assert node.vec_cnt == count + 1 + count % 2
    assert node.chunksize == count
    assert node.check_for_stopvec(node.recover_stop_vec_from_vec_count(node.myvec, count + 1))


def hierarchy(words, roles):
    children = leaves(words, roles)
    branches = [CSPvec("branch", children[i:i + 3], roles, use_xor_splitter=True)
                for i in range(0, len(children), 3)]
    return CSPvec("root", branches, roles, use_xor_splitter=True)


def test_unrelated_compounds_and_near_neighbours():
    rng = np.random.default_rng(312)
    roles = RoleVecs(10000, random_seed=303)
    flat_similarity = []
    nested_similarity = []
    for _ in range(32):
        a, b = rng.integers(0, 2, (2, 9, 10000), dtype=np.uint8)
        left, right = hierarchy(a, roles), hierarchy(b, roles)
        nested_similarity.append(np.mean(left.myvec == right.myvec))
        flat_similarity.append(np.mean(left.chunklist[0].myvec == right.chunklist[0].myvec))
        for index in (0, 4, 8):
            near = a.copy()
            near[index, rng.integers(10000)] ^= 1
            assert np.mean(left.myvec == hierarchy(near, roles).myvec) >= .999
    assert abs(np.mean(flat_similarity) - .5) < .008
    assert abs(np.mean(nested_similarity) - .5) < .008


def test_buildchunks_traverses_children_then_stop_at_each_level():
    rng = np.random.default_rng(401)
    roles = RoleVecs(4096, random_seed=400)
    words = rng.integers(0, 2, (9, 4096), dtype=np.uint8)
    model = CSPvec.buildchunks("root", leaves(words, roles), roles, maxvecs=3,
                               use_xor_splitter=True)
    assert model.use_xor_splitter
    assert all(child.use_xor_splitter for child in model.chunklist)
    seen = []
    for node in [model, *model.chunklist]:
        assert node.vec_cnt == 5
        bank = np.stack([child.myvec for child in node.chunklist])
        state = node.myvec
        for position in range(node.chunksize):
            state = node.unbind_one_step(state, position)
            assert np.mean(bank == state, axis=1).argmax() == position
            if node is not model:
                seen.append(bank[position])
        marker = node.unbind_one_step(state, node.chunksize)
        assert node.check_for_stopvec(marker)
    np.testing.assert_array_equal(seen, words)


def test_identical_packed_hierarchy_across_independent_processes():
    script = """
import hashlib
import sys
import numpy as np
from vsapy import CSPvec
from vsapy.role_vectors import RoleVecs

roles = RoleVecs(4096, random_seed=51)
np.random.seed(int(sys.argv[1]))
leaves = [CSPvec(letter, [roles.symbol_dict[letter]], roles) for letter in "abcdefghi"]
root = CSPvec.buildchunks("root", leaves, roles, maxvecs=3, use_xor_splitter=True)
for node in [root, *root.chunklist, *leaves]:
    print(hashlib.sha256(node.packed.tobytes()).hexdigest())
"""
    repo = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": str(repo)}
    outputs = [subprocess.check_output([sys.executable, "-c", script, str(seed)],
                                       cwd=repo, env={**environment, "PYTHONHASHSEED": str(seed)})
               for seed in (19, 901)]
    assert outputs[0] == outputs[1]
