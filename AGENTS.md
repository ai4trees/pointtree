# AGENTS.md

This file gives coding agents the minimum project context needed to work safely and effectively in this repository.

## Project Summary

- Project: `pointtree`
- Purpose: Python package for tree instance segmentation in 3D point clouds and the computation of tree attributes
  (e.g., tree height, stem diameter, crown polygon and area)
- Algorithms: `TreeXAlgorithm` and `CoarseToFineAlgorithm` (official implementations of the corresponding papers)
- Python: `>=3.11`
- Build backend: `scikit-build-core` with `pybind11` C++ extensions
- Main package: `src/pointtree`
- Related upstream dependency: `pointtorch` from `ai4trees/pointtorch`
- Tests: `test/`

## Repository Layout

- `src/pointtree/`: library code
  - `instance_segmentation/`: `TreeXAlgorithm`, `CoarseToFineAlgorithm`, TreeX presets, and instance filters
  - `tree_attributes/`: tree attribute computation; stem diameter estimation lives in `tree_attributes/stem_diameter/`
  - `operations/`: reusable geometric and point cloud operations (DTM creation, ellipse fitting, outlier removal, ...)
  - `evaluation/`: semantic and instance segmentation metrics, instance matching, performance tracking and profiling
  - `visualization/`: coloring of point clouds, plotting of fitted shapes, and tree maps
  - `config/`: package-level configuration
  - `type_aliases.py`: shared NumPy array type aliases such as `FloatArray`, `LongArray`, and `BoolArray`
- `csrc/`: C++ sources for the native extensions
  - `csrc/include/PointTree/`: header-only implementations
  - `csrc/pybind/`: pybind11 bindings
- `test/`: pytest test suite; `test/utils/` contains helpers for generating synthetic point clouds and trees
- `docs/`: Sphinx documentation
- `mypy_stubs/`: local type stubs used by mypy
- `notebooks/`: experimental Jupyter notebooks (not part of the package)

## Environment And Setup

This project depends on a PyTorch installation plus compatible `torch-cluster` and `torch-scatter` builds. Install them
first, for example (CPU-only):

```bash
python -m pip install torch==2.10.0
python -m pip install torch-scatter torch-cluster -f https://data.pyg.org/whl/torch-2.10.0+cpu.html
```

Then install the package in editable mode with development dependencies:

```bash
python -m pip install -e .[dev,docs]
```

The installation compiles the C++ extensions (`_tree_x_algorithm_cpp`, `_coarse_to_fine_algorithm_cpp`,
`_evaluation_cpp`, `_operations_cpp`). This requires a C++ compiler with OpenMP support and downloads Eigen and
nanoflann during the CMake build. After changing anything under `csrc/` or `CMakeLists.txt`, re-run the install command
so that the extensions are rebuilt; Python-only changes do not require reinstalling.

## Common Commands

Run the full test suite:

```bash
python -m pytest
```

Run a focused test file:

```bash
python -m pytest test/instance_segmentation/test_tree_x_algorithm.py
```

Run the tests with numba JIT disabled and measure coverage (as done in CI):

```bash
NUMBA_DISABLE_JIT=1 python -m pytest --cov --cov-report=xml
```

Run the code quality checks used in CI:

```bash
black src test --check --line-length 120
pylint src --rcfile=.rcfile
pylint test --rcfile=.rcfile --disable duplicate-code --disable missing-function-docstring
mypy . --warn-unused-ignores --show-error-codes --no-incremental
```

Check the formatting of the C++ code:

```bash
clang-format --dry-run --Werror <files under csrc/>
```

## Working Agreements

- Make the smallest safe change that solves the task.
- Prefer fixing the underlying behavior instead of adjusting tests around bugs.
- Add or update tests when behavior changes.
- `pointtree` is a released package on PyPI that follows semantic versioning. Avoid breaking changes to the public API
  (everything exported via `__all__` in the subpackages) unless the task explicitly calls for them. If a breaking change
  is intentional, make it explicit and update all affected tests, docs, and call sites.
- Commit messages and pull request titles follow the Conventional Commits format (e.g., `feat: ...`, `fix: ...`,
  `refactor: ...`), since releases and the changelog are generated from them with semantic release.
- Do not manually edit `CHANGELOG.md` or the version in `pyproject.toml`; both are managed by the release pipeline.
- Avoid editing notebooks, copied files, experimental scripts in the repository root, or `tmp/` unless the task is
  specifically about them.

## Coding Style

- Format Python code to the repository's Black configuration, using a maximum line length of 120 characters.
- Format C++ code according to `.clang-format`.
- Code must pass pylint (`.rcfile`) and mypy (`.mypy.ini`). Use the type aliases from `pointtree.type_aliases` for NumPy
  array type hints.
- Add a one-line module docstring to every module.
- Public functions and classes are implemented in private modules (e.g., `operations/_fit_ellipse.py`), declare
  `__all__` in that module, and are re-exported in the subpackage's `__init__.py`. Follow this pattern for new code and
  add new public objects to the corresponding Sphinx `.rst` file in `docs/source/` if necessary.
- Document all newly added or modified methods with docstrings, including private methods.
- Follow Google-style docstrings and match the tone, section order, and naming conventions already used in the package.
- Docstrings should cover arguments, return values, and the main error cases that callers need to know about.
- When a new class or function shares parameters with existing siblings (e.g., parameters of `TreeXAlgorithm` and its
  presets, or shared parameters of the evaluation metrics), copy the parameter docstrings verbatim from an existing
  sibling instead of paraphrasing them, so the wording stays consistent. Only parameters unique to the new code need
  original wording. If you spot an actual error in one of these shared docstrings while doing this, you may report it or
  fix it, but fix it consistently in every place that repeats the same wording, not just the one you're touching.
- Include a `Shape:` section whenever arguments or return values are NumPy arrays or PyTorch tensors.
- Reuse existing domain naming conventions for new variables and parameters (e.g., `xyz`, `instance_ids`,
  `classification`, `dtm`, `stem_positions`, `point_cloud_sizes`).
- When passing NumPy arrays to the C++ extensions, follow the existing pattern of converting them to column-major
  (Fortran) order and the dtype expected by the binding.

## Testing Expectations

- Run the narrowest relevant pytest target for the files you changed.
- If a change touches shared operations, the segmentation algorithms, or the C++ extensions, broaden test coverage
  accordingly.
- CI runs the tests on Python 3.11 to 3.14 and once with `NUMBA_DISABLE_JIT=1`. Keep tests compatible with both modes.
- Organize test files and test module layout to mirror the corresponding source code layout where practical.
- Prefer testing the behavior of the public class or method interface instead of implementation details.
- Only access private methods directly, or use monkeypatching, when there is no reasonable public-path test for the
  behavior.
- Use `pytest.mark.parametrize` to cover multiple related cases when it keeps tests concise and readable.
- Prefer small synthetic point clouds (see `test/utils/`) over large data files so that tests stay fast.

## Codebase Notes

- `pointtree` depends on the separate `pointtorch` package: <https://github.com/ai4trees/pointtorch>.
- Prefer reusing existing operations from `pointtorch` where possible instead of reimplementing them in `pointtree`.
  This is especially relevant for shared utilities such as voxel downsampling, KNN search, point cloud IO, and
  `make_labels_consecutive`.
- If a bug or missing capability appears to belong in shared point cloud primitives, IO, or core tensor/array
  utilities, consider whether the right fix belongs in `pointtorch` instead of this repository.
- If a task requires coordinated changes across both repositories, keep the upstream `pointtorch` change clearly
  separated from the downstream `pointtree` change.
- Performance-critical parts of the algorithms and metrics are implemented in C++ under `csrc/` and exposed via the
  `pointtree._*_cpp` modules. When changing such functionality, check whether the Python wrapper, the binding, and the
  C++ implementation all need to be updated.
- `TreeXAlgorithm` is large and parameterized through many constructor arguments. The preset classes in
  `tree_x_presets.py` derive their fields and defaults from the constructor signature, but the TLS, ULS, and original
  presets override specific parameters by name, so check them when parameters are renamed or removed.
- Some repo areas contain in-progress or copied variants of files (e.g., files with `copy` in their name). Prefer
  editing the canonical module unless explicitly instructed otherwise.

## When Unsure

- Read the nearby tests first; they usually define the intended behavior.
- Preserve existing naming and structure patterns in the surrounding module.
- Mention any assumptions, skipped validation, or environment limitations in the final handoff.
