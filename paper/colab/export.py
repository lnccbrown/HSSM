"""Write the Colab versions of the paper notebooks into ``paper/colab/``.

Each ``paper/NN_*.py`` marimo notebook is exported to a Jupyter notebook
without outputs, and a first cell is added that installs the releases the
paper describes. Run from the repository root after editing a notebook::

    uv run --group notebook python paper/colab/export.py
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
INSTALL = '%pip install -q "hssm==0.6.0" "ssm-simulators==0.17.1" marimo'
# Packages only some notebooks need (PyPI names).
EXTRAS = {"05": "zeus-mcmc", "07": '"lanfactory==0.11.0"', "09": '"lanfactory==0.11.0"'}

for source in sorted(HERE.parent.glob("[0-9]*.py")):
    target = HERE / f"{source.stem}.ipynb"
    subprocess.run(
        [sys.executable, "-m", "marimo", "export", "ipynb", str(source)]
        + ["-o", str(target), "--sort", "top-down", "--force"],
        check=True,
    )
    notebook = json.loads(target.read_text())
    install = " ".join(filter(None, [INSTALL, EXTRAS.get(source.stem[:2])]))
    notebook["cells"].insert(
        0,
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [install],
        },
    )
    target.write_text(json.dumps(notebook, indent=1) + "\n")
    print(f"wrote {target.relative_to(HERE.parent.parent)}")
