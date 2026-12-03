# Virtual Environments

One workflow for every repository: create a `.venv` with
[uv](https://docs.astral.sh/uv/), activate it, install with `uv pip install`, run
with `python`. Adapted from the Miller Brain Observatory
[Virtual Environments guide](https://millerbrainobservatory.github.io/guides/venvs.html).

```bash
uv venv --python 3.12.9
source .venv/bin/activate
uv pip install "pml_utilities[all] @ git+https://github.com/FlynnOConnell/pml_utilities.git"
python my_script.py
```

## Commands

| Action | Command |
|--------|---------|
| Create an environment | `uv venv --python 3.12.9` |
| Activate, Linux and macOS | `source .venv/bin/activate` |
| Activate, Windows PowerShell | `.venv\Scripts\activate.ps1` |
| Install a package | `uv pip install <package>` |
| Install a checkout, editable | `uv pip install -e <path to repo>` |
| Install a pushed branch | `uv pip install "git+https://github.com/<org>/<repo>.git@<branch>"` |
| Upgrade a package | `uv pip install --upgrade <package>` |
| Remove a package | `uv pip uninstall <package>` |
| List what is installed | `uv pip list` |
| Record the environment | `uv pip freeze > requirements.txt` |
| Run a script | `python script.py` |
| Run a console script | `mbo`, `pytest tests/ -v` |
| Leave the environment | `deactivate` |

`uv pip` is pip with the same arguments, and it installs into the active
environment. [uv](https://docs.astral.sh/uv/) keeps a
[cache](https://docs.astral.sh/uv/concepts/cache/#dependency-caching) of every
package it has downloaded, so deleting `.venv` and creating it again takes seconds.
That is a valid fix for a broken environment.

## Create and activate

`uv venv` writes a `.venv` folder in the current directory. One environment can
serve several repositories: create it once in a folder of its own
(`~/envs/pml/.venv`) and install each checkout into it with `uv pip install -e`.

```bash
mkdir -p ~/envs/pml && cd ~/envs/pml
uv venv --python 3.12.9
source ~/envs/pml/.venv/bin/activate
uv pip install -e ~/repos/pml_utilities
```

Without activating, call the environment's interpreter by its path:

```bash
~/envs/pml/.venv/bin/python my_script.py
uv pip install --python ~/envs/pml/.venv/bin/python <package>
```

## Check which environment is running

An `ImportError` for a package you just installed means the script runs in another
environment.

```bash
which python                                              # <env>/.venv/bin/python
python -c "import mbo_utilities; print(mbo_utilities.__file__)"
```

An editable install prints the checkout's path. An install from a git URL or PyPI
prints a path under `site-packages`.

## `uv run`, `uv sync` and `uv add`

These manage a *project* environment from a `pyproject.toml` and a `uv.lock`. They
act on the `.venv` beside that `pyproject.toml`, whichever environment is active:

- `uv sync` makes the environment match the lock file exactly. Packages installed
  by hand that the lock file does not name (masknmf, an editable checkout of
  another repository) are removed.
- `uv run <command>` runs `uv sync` first, then the command. Inside a repository
  that has a `pyproject.toml` it creates a `.venv` there when none exists and
  ignores the activated one.
- `uv add` and `uv remove` edit `pyproject.toml` and `uv.lock`.

Use them only when you know how a `pyproject.toml` declares dependencies, extras
and dependency groups, and how uv resolves them into a lock file:
[Writing your pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
and [uv projects](https://docs.astral.sh/uv/concepts/projects/). Otherwise activate
the environment and call `python`.

## conda

With no `.venv` active, `uv pip` installs into an active conda environment,
including `base`:

```
$ uv pip list | grep numpy
Using Python 3.12.6 environment at: /home/USER/miniforge3
```

Stop conda from activating `base` in every shell:

```bash
conda config --set auto_activate_base false
```
