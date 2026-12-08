import numpy as np
import pytest

from vsapy import VsaType, bind
from vsapy.cspvec import CSPvec
from vsapy.role_vectors import RoleVecs


@pytest.mark.parametrize(
    "vsa_type, child_count, expected_count",
    [(VsaType.BSC, 3, 5), (VsaType.BSC, 2, 3), (VsaType.HRR, 3, 4)],
)
def test_fixed_splitter_bundle(vsa_type, child_count, expected_count):
    roles = RoleVecs(512, random_seed=123, vsa_type=vsa_type)
    children = [CSPvec(letter, [roles.symbol_dict[letter]], roles)
                for letter in "abc"[:child_count]]

    for seed in (10, 20):
        np.random.seed(seed)
        chunk = CSPvec("parent", children, roles, use_fixed_splitter=True)
        stop = bind(np.roll(children[-1].myvec, 1), roles.stopvec)
        fillers = [child.myvec for child in children] + [stop]
        if vsa_type == VsaType.BSC and child_count == 3:
            fillers += [roles.random_splitter]
        if vsa_type == VsaType.BSC:
            terms = chunk.permveclist(fillers)
            expected_raw = terms[0].sum(terms)
            np.testing.assert_array_equal(chunk.rawvec, expected_raw)
        assert chunk.vec_cnt == expected_count
        assert chunk.chunksize == child_count
        assert chunk.chunklist == children


def test_buildchunks_propagates_fixed_splitter():
    roles = RoleVecs(512, random_seed=123)
    vectors = [roles.symbol_dict[letter] for letter in "abcdefghi"]
    chunk = CSPvec.buildchunks("root", vectors, roles, maxvecs=3,
                               use_fixed_splitter=True)
    assert chunk.vec_cnt == 5


@pytest.mark.parametrize("rebuild_names", [False, True])
def test_buildchunks_applies_option_at_each_new_nonterminal_level(rebuild_names):
    roles = RoleVecs(512, random_seed=123)
    leaves = [CSPvec(letter, [roles.symbol_dict[letter]], roles)
              for letter in "abcdefghi"]

    root = CSPvec.buildchunks("root", leaves, roles, maxvecs=3,
                              rebuild_names=rebuild_names, use_fixed_splitter=True)

    assert root.vec_cnt == 5
    assert [child.vec_cnt for child in root.chunklist] == [5, 5, 5]
    assert [leaf.vec_cnt for leaf in leaves] == [1] * 9
