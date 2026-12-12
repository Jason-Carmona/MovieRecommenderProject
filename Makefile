.PHONY: setup data test evaluate train serve report recommend clean

ifeq ($(OS),Windows_NT)
# cmd.exe, so make behaves the same from PowerShell, cmd or Git Bash
SHELL := cmd.exe
VPY   := .venv\Scripts\python
PY    := py
# cmd does not expand ~
override EXPORT := $(if $(EXPORT),"$(patsubst ~/%,$(USERPROFILE)/%,$(EXPORT))")
else
VPY   := .venv/bin/python
PY    := python3
endif

# lets `-m lbxd.cli` import from src without `cd src`
export PYTHONPATH := src

setup: .venv/pyvenv.cfg
	$(VPY) -m pip install -r requirements.txt

# only when missing: re-creating a venv whose python.exe is running fails on Windows
.venv/pyvenv.cfg:
	$(PY) -m venv .venv

# make data FULL=1 for ml-32m
data:
	$(VPY) scripts/fetch_movielens.py $(if $(FULL),--full)

test:
	$(VPY) -m pytest tests -q

evaluate:
	$(VPY) scripts/evaluate.py $(if $(DATA),--data $(DATA))

# default must match the API's default catalog, or serve loads a model for the wrong films
train:
	$(VPY) scripts/train.py --data $(or $(DATA),data/raw/ml-latest-small)

# make serve CATALOG=data/raw/ml-32m when the model was trained on ml-32m
serve:
	$(VPY) scripts/serve.py --reload $(if $(CATALOG),--catalog $(CATALOG))

# make report EXPORT=~/Downloads/letterboxd-export.zip
report:
	$(VPY) -m lbxd.cli $(EXPORT)

# make recommend EXPORT=~/Downloads/letterboxd-export.zip
recommend:
	$(VPY) scripts/recommend.py $(EXPORT)

clean:
	$(VPY) -c "import pathlib, shutil; [shutil.rmtree(p) for d in ('src', 'scripts', 'tests') for p in pathlib.Path(d).rglob('__pycache__')]; shutil.rmtree('.pytest_cache', ignore_errors=True)"
