# vsapy - Vector Symbolic Architecture (VSA) library

⚠️ **Version 0.10+ Update — Breaking Changes**

For a code-structure overview, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Python Version Requirement (Breaking Change)

As of this release, **vsapy now requires Python >=3.11 and <3.13**.

```toml
python = ">=3.11,<3.13"
```

This restriction allows us to:

- Standardise development across Poetry-managed environments  
- Leverage modern typing and performance improvements  
- Remove legacy compatibility layers  
- Align CI/CD and local development setups  

If you are currently using Python 3.9 or 3.10, you will need to upgrade.

Recommended setup:

```bash
pyenv install 3.11.x
pyenv local 3.11.x
poetry env use 3.11
poetry install
```

---

## NumberLine Refactor & Extensions

This release significantly refactors and extends the **NumberLine** implementations.

### Linear NumberLine Improvements

- Cleaner behaviour across extended ranges  
- Improved quantisation handling  
- More consistent HD similarity gradients  
- Clearer diagnostic plotting support  
- Better geometric interpretation of hyperdimensional distance  

### New Circular Variants

The following circular representations are now included:

- `CircularNumberLineFolded`
- `CircularNumberLineRotational`

These allow:

- True rotational similarity (distance depends only on angular difference)  
- Periodic encodings  
- Geometry-aware embedding behaviour  
- Exploration of circular manifolds in hyperdimensional space  

These representations are particularly useful for:

- Periodic signals  
- Angular encodings  
- Cyclic variables (e.g., time-of-day, phase)  
- Spatial or geometric modelling  
- Investigating rotational invariance in VSA  

---

## CSPvec splitter options

`CSPvec(..., use_xor_splitter=True)` enables deterministic, content-dependent
splitting for BSC and bipolar Tern. It applies to nonterminal compounds with odd fanout, where
the genuine children and native StopVec otherwise produce an even number of
votes. Starting with `roles.random_splitter`, it uses the backend’s `bind`
operation with each genuine child code rolled by its zero-based position. The result is appended after StopVec and
passes through the existing CPE chain. Neither StopVec nor the splitter is
included among the genuine children used to form the XOR.

The option defaults to `False` and is mutually exclusive with
`use_fixed_splitter=True`. Both flags enabled together, or XOR splitting
requested with a backend other than BSC or Tern, raise `ValueError`. Use the same roles and
constituent definitions on each node for deterministic reconstruction.
`CSPvec.buildchunks(..., use_xor_splitter=True)` applies the option at each
newly constructed level. The splitter adds no traversable child and no
explicit balancing.

## Additional & Updated Demos

The demo suite has been expanded and cleaned up:

- Improved hierarchical document demos  
- Expanded JSON bundling examples  
- NumberLine comparison and diagnostic plots  
- Clearer exploration of embedding geometry  

---

# Library Overview

This library implements the common methods used in hyperdimensional computing / Vector Symbolic Architectures. Namely:

- `bind`
- `unbind`
- Bundling operations:
  - `bag`
  - `ShiftedBag`
  - `NamedBag`
- Hierarchical bundling method:
  - `CSPvec`

The main objective of the library is to enable a **single API** to cater for various flavours of VSA, including:

- `Binary Spatter Codes`
- `Ternary`
- `TernaryZero`
- `Laiho`
- `LaihoX` (a simplified Laiho that is faster and supports incremental bundling without catastrophic forgetting)
- `HRR`

A set of demo test cases are supplied to demonstrate the use of the library calls.

---

# Installation

## Install from PyPI

```bash
poetry add vsapy
```

or

```bash
pip install vsapy
```

---

# Installing from Source

Clone the repository:

```bash
git clone <repo-url>
cd vsapy
```

## Installing Dependencies (Poetry Recommended)

```bash
poetry install
poetry shell
```

## Installing with pip

Create and activate a virtual environment:

```bash
conda create -n vsapy python=3.11
conda activate vsapy
pip install -r requirements.txt
```

---

# Usage

Valid values for `VsaType` are:

- `VsaType.BSC`
- `VsaType.Laiho`
- `VsaType.LaihoX` (fastest)
- `VsaType.Tern`
- `VsaType.TernZero`
- `VsaType.HRR`

See the [examples in the tests directory](tests/). Backend support varies by demo.
The CSPvec sequence example runs all six backends automatically.

---

# Demo Files

## `cspvec_sequence.py`

Encodes a sentence as a `CSPvec` sequence and prints the recovered words
and similarity scores as it steps forward, steps backward, and jumps to
specific positions. The example checks start and stop marker detection and
uses 512 dimensions for HRR.

Run from the repository root with `vsapy` and its dependencies installed:

```bash
python -m unittest discover -s tests -p cspvec_sequence.py
```

**HRR compatibility:** Forward and backward traversal use a revised HRR
positional encoding. Rebuild existing HRR `CSPvec` sequences from their
source data before using them with this implementation.

---

## `build_docs.py`

Combines large documents into a hierarchical VSA code book.

The top-level document vector is a high-level semantic representation of the entire document.

---

## `load_docs.py`

Compares document vectors built using `build_docs.py` at various levels in the document hierarchy.

Modify:

```python
levels_to_extract = [0, 1]
```

Where:

- `0` = top-level document vectors  
- `1` = Act-level vectors  
- `2` = Scene-level vectors  
- etc.

You may set to any level (e.g., `[2]` to compare Scene-level only).

Understanding output names:

- `OE_` = Old English  
- `NE_` = New English  
- `nf_` = NoFear Shakespeare  
- `tk_` = NLTK Shakespeare  
- `og_` = Alternate Shakespeare  
- `ham` = Hamlet  
- `mbeth` = Macbeth  

---

## `json2vsa.py`

Demonstrates creation of a VSA vector from an input JSON file and comparison of multiple JSON structures using VSA.
