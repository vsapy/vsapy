"""Encode a sentence with CSPvec and read it back in both directions.

Run from the repository root:
    python -m unittest discover -s tests -p cspvec_sequence.py
"""

import unittest

from vsapy import VsaTokenizer, VsaType, hsim
from vsapy.role_vectors import RoleVecs


class CSPvecSequenceTest(unittest.TestCase):
    def test_sequence_traversal(self):
        sentence = "the cat sat on the mat"
        words = sentence.split()

        for vsa_type in VsaType:
            with self.subTest(vsa_type=vsa_type):
                kwargs = {}
                if vsa_type in (VsaType.Laiho, VsaType.LaihoX):
                    kwargs["bits_per_slot"] = 1024
                # The tokenizer and chunks share the same symbol and role vectors.
                # At 300D this HRR example can miss a sequence position tag.
                dimension = 512 if vsa_type == VsaType.HRR else 10000
                roles = RoleVecs(dimension, random_seed=123, vsa_type=vsa_type, **kwargs)
                # Create a sentence encoded with CSPvec.
                print(f'\n{vsa_type.name} ({dimension}D): Creating a sentence: "{sentence}"')
                chunk = VsaTokenizer(roles).chunkSentenceVector(sentence)

                def assert_word(state, index):
                    self.assertEqual(chunk.get_current_permutation(state), index)
                    # Unbinding exposes a noisy word vector. Find its closest
                    # match among the word chunks by hypervector similarity.
                    matches = sorted(
                        ((hsim(state, child.myvec), child) for child in chunk.chunklist),
                        key=lambda match: match[0],
                        reverse=True,
                    )
                    score, best = matches[0]
                    print(f"{best.aname}: {score:.4f}, next_best={matches[1][0]:.4f}")
                    self.assertEqual(best.aname, words[index])

                # Add sequence control vectors. The first word is already exposed.
                print("\nAdding sequence control to the sentence")
                start = chunk.as_seq()
                state = start
                # Step through the sequence until the last word's stop marker.
                print("\nThe first step is exposed. We can now step through the sequence...")
                for index in range(len(words)):
                    assert_word(state, index)
                    state, _ = chunk.forward_unbind(state)
                self.assertTrue(chunk.chunklist[-1].check_for_stopvec(state))
                print("StopVec seen...")

                # Run the unbinding in reverse, from the stop marker back to
                # the last word, then keep going until we see the start tag.
                print("\nWe can run the unbind in reverse...")
                for index in reversed(range(len(words))):
                    state, _ = chunk.reverse_unbind(state)
                    assert_word(state, index)
                state, _ = chunk.reverse_unbind(state)
                self.assertTrue(chunk.check_for_start_tag_vec(state))
                print("Start TagVec seen...")

                # Wind forward to a zero-based position, then wind backwards.
                print("\nWe can wind forward to a zero-based position...")
                state = start
                for destination in (3, 1):
                    if destination == 1:
                        print("\nAnd wind backwards...")
                    print(f"Requesting index position: {destination}")
                    state = chunk.wind_vec_forward(state, destination)
                    assert_word(state, destination)


if __name__ == "__main__":
    unittest.main()
