.. highlight:: shell

============
Contributing
============

Contributions are welcome. This page describes how work moves through the project, from an issue to a release.

Bugs and feature requests go to https://github.com/baobach/mlfinpy/issues, using the issue forms.

Workflow
--------

Every change, including documentation and CI, follows the same path:

1. **Issue.** Open or pick an issue that states the goal. Module ports use the *Module / feature* form; it records
   the literature source, the public API and its mapping to the reference structure, and the test plan.
2. **Branch.** Branch from ``main`` as ``<type>/<issue>-<slug>``, for example ``feat/21-feature-importance`` or
   ``fix/14-sklearn-ensure-all-finite``. Types: ``feat``, ``fix``, ``test``, ``docs``, ``ci``, ``build``,
   ``refactor``, ``chore``, ``release``.
3. **Tests first.** The first commits add or enable the tests that describe the change, and they fail before the
   implementation exists. See *Test-first development* below.
4. **Pull request.** Open a PR that uses the template, links the issue (``Closes #<n>``) and shows the test-first
   evidence. CI must pass.
5. **Review.** At least one review pass, then approval by the project lead (see ``.github/CODEOWNERS``). Only the
   project lead merges, or asks for the merge.
6. **Merge.** PRs are merged with a merge commit; the branch is deleted on merge. ``main`` is protected and does
   not accept direct pushes.

Commit messages follow `Conventional Commits <https://www.conventionalcommits.org/>`_: ``<type>: <summary>``, with a
body that explains *why* and a reference to the issue (``Refs #<n>`` or ``Closes #<n>``).

Development setup
-----------------

The project uses `uv <https://docs.astral.sh/uv/>`_ (Poetry also works with ``pyproject.toml``)::

    $ git clone git@github.com:baobach/mlfinpy.git
    $ cd mlfinpy
    $ uv venv --python 3.11
    $ uv pip install -e ".[optionals]" "scikit-learn==1.5.2" pytest pytest-cov pre-commit
    $ pre-commit install

``.[optionals]`` installs scikit-learn, which the package currently needs at import time (#27). scikit-learn is pinned
to the version in ``poetry.lock`` until #14 is fixed; newer versions fail the ensemble tests.

Run the tests with single-threaded BLAS. Several functions run their work in parallel processes through
``mp_pandas_obj``; letting every process also start a multi-threaded BLAS pool oversubscribes the CPU and can make the
structural-break tests stall::

    $ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run pytest tests/
    $ OPENBLAS_NUM_THREADS=1 uv run pytest tests/test_labels.py::TestChapter3::test_triple_barrier_events

Build the documentation::

    $ uv pip install sphinx furo
    $ uv run make html --directory docs/

Style: ``black`` and ``flake8`` with a 120 character line length, ``isort`` with the black profile (all run by
``pre-commit``). Docstrings use the NumPy format.

Test-first development
----------------------

* Bug fixes start with a regression test that reproduces the issue.
* New modules start with their test suite. Tests for a module that does not exist yet begin with
  ``pytest.importorskip("mlfinpy.<module>")``, so CI reports them as skipped (``pytest -ra`` lists the reason) instead
  of failing. When the implementation PR adds the module, the suite runs automatically.
* Fixtures live in ``tests/test_data/``. Keep them small; seed every random generator.
* Expected values must come from the literature (book snippets, papers) or a documented independent calculation.

Implementing methods
--------------------

* The implementation follows the literature: name the book, chapter and snippet (or paper) in the module and function
  docstrings, and cite it on the documentation page.
* The mlfinlab reference fork (https://github.com/baobach/mlfinlab-refence) is used only for overall package
  structure, public API names and test cases. The logic is written for mlfinpy.
* When a public name is ported from the reference or renamed, record it in the API mapping.
* Export the public API in the subpackage ``__init__.py`` and add an ``autofunction``/``autoclass`` entry to its
  documentation page.

Definition of done
------------------

* Tests merged and passing in CI.
* Public API exported, documented with examples and the literature reference.
* Changelog entry in ``docs/Roadmap.rst`` for user-facing changes.
* API mapping updated when a reference name is involved.

Releasing
---------

1. Open a ``Release x.y.z`` issue listing the changes.
2. On ``release/x.y.z``: bump ``version`` in ``pyproject.toml`` and add the changelog entry to ``docs/Roadmap.rst``.
3. Merge the release PR after approval.
4. Tag the merge commit and push the tag::

    $ git tag -a x.y.z -m "mlfinpy x.y.z"
    $ git push origin x.y.z

The tag push runs the release workflow: tests, build, publish to PyPI and TestPyPI, and a signed GitHub Release. Read
the Docs rebuilds ``/en/stable/`` from the new tag.

Code of Conduct
---------------

This project is released with a `Contributor Code of Conduct <https://github.com/baobach/mlfinpy/blob/main/CODE_OF_CONDUCT.rst>`_.
By participating in this project you agree to abide by its terms.
