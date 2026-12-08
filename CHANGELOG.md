# Changelog

## 0.10.6

- Add opt-in `CSPvec(use_xor_splitter=True)` for deterministic content-dependent
  splitting for BSC and bipolar Tern. It applies only at nonterminals with odd fanout and uses
  zero-based cyclic shifts of genuine children. The option is mutually
  exclusive with `use_fixed_splitter`.
- Propagate the XOR splitter option through `CSPvec.buildchunks` for newly
  constructed levels.
