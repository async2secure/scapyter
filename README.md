# scapyter
[![Run Pytest](https://github.com/async2secure/scapyter/actions/workflows/pytest.yml/badge.svg)](https://github.com/async2secure/scapyter/actions/workflows/pytest.yml)

### Installation
`pip install -v git+https://github.com/async2secure/scapyter.git`

### Pull data
`git lfs pull`

### GUI

One app for both quick analyses and notebook work. Install the `gui` extra and
open a trace file:

```bash
pip install "scapyter[gui] @ git+https://github.com/async2secure/scapyter.git"
scapyter-gui data/smart-card-project/smart_card_project.sx
```

Or, from a clone of this repository, run the launcher for your system. The
first run creates a `.venv` and installs everything (Python 3.12+ needed);
later runs start at once. Arguments are passed to the GUI:

```bash
./run_gui.sh data/smart-card-project/smart_card_project.sx    # Ubuntu / macOS
run_gui.bat data\smart-card-project\smart_card_project.sx    # Windows (or double-click)
```

- **Traces**: overlay traces to check noise, or stack them to spot misalignment.
  Scroll to zoom the time axis and drag to box-zoom. Long traces are shown as a
  min/max envelope that sharpens as you zoom in.
- **TVLA**: fixed-vs-random Welch's t-test with a pass/fail summary. Set a
  **Progressive step** to also plot max |t| against the number of traces.
- **CPA**: key recovery with a rank table and per-byte correlation plots. Enter
  a known key to see the rank of the correct byte.
  **Order: second** correlates with the squared distance from the mean, for
  masked implementations that handle both shares at the same time. The
  **bivariate** second order multiplies every sample of the sample range with
  every sample of a second window, for shares handled at different times; it can
  correlate on the GPU (**Compute on**, needs PyTorch with CUDA).
- **Chosen input**: chosen-plaintext / chosen-ciphertext register attacks
  (round 1, last round, round 2 with K0, AES-256 round 13 with K14). The trace
  blocks for each key byte are detected automatically and can be edited.
  **From file** fills the known key from the file's `key` metadata.
  Traces of 100,000 samples or more are correlated on the GPU if there is an
  NVIDIA GPU and PyTorch (`pip install "scapyter[gpu]"`); **Compute on** overrides
  this.
- **Notifications**: get a message on your phone through [ntfy](https://ntfy.sh)
  when a run of at least 30 minutes (adjustable) finishes or fails. Off until you
  save a topic; **Remove** deletes the settings. Messages hold only the kind of
  analysis and its duration. On a public server anyone who knows the topic can
  read them, so use your own server for confidential work, or leave it off.

Open files with **Open file…**, from the **Recent** list, or by pasting a path
and pressing Enter. Without a desktop file dialog, an in-app browser opens (click
a folder to enter it, click a trace file to open it).

Each analysis can **Save config** (JSON, reloadable with **Load config**) and
**Open as notebook**, which downloads a `.ipynb` that runs the same analysis
with plain scapyter code, ready to modify.

The same app runs inside Jupyter, and its results are available as Python objects:

```python
import panel as pn
pn.extension()
from scapyter.gui import ScapyterApp

app = ScapyterApp("traces.h5")
app            # shows the GUI in the notebook
app.cpa.report # last CPA result (CpaReport)
```

Without the GUI, run an analysis straight from a config:

```python
from scapyter.application.analysis_runner import run_cpa
from scapyter.application.config import CpaConfig, load_config

report = run_cpa(CpaConfig(file_path="traces.h5", byte_locations=(0, 1)))
report = run_cpa(load_config("traces_cpa.json"))  # a config saved from the GUI

from scapyter.application.analysis_runner import run_chosen
from scapyter.application.config import ChosenConfig

report = run_chosen(ChosenConfig(file_path="chosen.h5", mode="chosen_ciphertext"))
print(report.groups)  # the trace blocks found for each key byte
```
