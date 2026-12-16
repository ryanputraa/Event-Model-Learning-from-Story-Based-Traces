# Event Model Learning from Story-Based Traces

An adaptation of the LOCM2 planning-domain learner that builds finite state machines of how characters and objects change over the course of a story, straight from event traces extracted from narrative text.

This was my research project at the Australian National University (COMP4560 Advanced Computing Project, 2024), supervised by Dr. Patrik Haslum. The full write-up is in [`Report_u7514375.pdf`](Report_u7514375.pdf) and the summary poster in [`Poster_u7514375.pdf`](Poster_u7514375.pdf).

## Why

Planning-based story generators can write coherent plots, but only if someone first hand-builds a formal model of the story world: who exists, what can happen, and what each event changes. LOCM2 (Cresswell and Gregory, 2011) learns such models automatically from traces of plans. Stories break its assumptions, though:

- **Nested events:** an event can be an argument of another event ("she *decided* to *leave*").
- **Partial ordering:** narratives often say only that some events come before others, not a full sequence.
- **Uncertain object types:** an object such as "a man" comes with several possible word senses, each with a probability, rather than one known type.

This project adapts LOCM2 to cope with all three.

## How it works

`AdaptedLOCM2.py` takes a list of story traces and, for each one:

1. **Flattens nested events** by recursively expanding events that appear as arguments of other events, with cycle detection so self-referencing traces cannot loop forever.
2. **Builds a precedence graph** from the trace's partial order and enumerates every event sequence consistent with it.
3. **Infers object sorts** from the most likely WordNet word sense attached to each object (falling back to its part of speech, then its text) together with its role in the event (ARG0, ARG1 and so on), and propagates behaviour through `part_of` and `poss` (possession) facts to the objects they relate.
4. **Splits independent behaviour** into separate groups with union-find, so unrelated threads of a story do not merge into one state machine.
5. **Builds a transition matrix** per object sort, checks that it is well formed, and repairs gaps ("hole filling") before turning it into a finite state machine.

The result is one FSM per object sort, written as readable transitions:

```
FSM for object obj1, sort obj1_Object 1 Text_ARG0_all:
  State_0 --[start]--> State_1
  State_1 --[process]--> State_2
  State_2 --[end]--> State_3
```

## Input format

Each trace is a JSON object with the story's objects, facts, events and precedence pairs:

```json
{
  "objects": { "obj1": ["Object 1 Text", []] },
  "facts": [],
  "events": {
    "1": [true, ["start",   ["ARG0", "obj1"]]],
    "2": [true, ["process", ["ARG0", "obj1"]]],
    "3": [true, ["end",     ["ARG0", "obj1"]]]
  },
  "prec": [[1, 2], [2, 3]]
}
```

A file can hold one trace or a list of them.

## Running it

Python 3 with the standard library only; there is nothing to install.

```bash
python AdaptedLOCM2.py
```

The script reads each file named in the `json_files` list inside `main()` from `tests/`, and writes the learned FSMs to `output/<name>.txt`. Edit that list to choose which traces to process.

If the raw `traces.json` export is a run of concatenated objects rather than valid JSON, repair it first:

```bash
python fixjson.py
```

This writes `traces_fixed.json`, which is what the default run processes once it is placed in `tests/`.

### Evaluation scripts

| Script | What it does |
| --- | --- |
| `AdaptedLOCM2_Testing.py` | Same algorithm, instrumented to record run time, peak memory and FSM statistics per test file |
| `testing_utilities.py` | Counts FSMs and states in output files |
| `compiletestresults.py` | Prints each test input next to its output, for the report's appendix |

## Tests

```bash
python -m unittest -v
```

`test_adapted_locm2.py` runs the algorithm on every trace in `tests/`, including the full dataset, and checks that the learned FSMs match the saved results in `output/` exactly, so a change that alters the results shows up at once. It also covers the FSM class and the helpers in `testing_utilities.py`. The whole run takes about five seconds, and GitHub Actions runs it on every push and pull request.

## Test cases

`tests/` holds hand-built traces that each exercise one behaviour, with the matching results in `output/`:

| Test | Covers |
| --- | --- |
| `simple1`, `single1` | A single linear sequence |
| `non_linear1` to `non_linear3` | Partially ordered events |
| `cyclic1` | Repeated behaviour that loops back to an earlier state |
| `shared_actions1` | One action involving several objects |
| `multiple_fsms1` | Several independent objects in one story |
| `hole_filling1` | Gaps in the transition matrix that need repair |
| `complex1` | `part_of` relations between objects |
| `abs`, `debug`, `mock` | Small samples of real story traces with word-sense data |
| `traces_fixed` | The full extracted story dataset (about 34 MB) |

## Repository layout

```
AdaptedLOCM2.py           The adapted algorithm
AdaptedLOCM2_Testing.py   Instrumented version for evaluation
fixjson.py                Repairs the raw traces export
testing_utilities.py      Output statistics helpers
compiletestresults.py     Collects inputs and outputs for the report
test_adapted_locm2.py     Regression and unit tests
tests/                    Input traces
output/                   Learned FSMs
Report_u7514375.pdf       Project report
Poster_u7514375.pdf       Project poster
```

## Status

Completed research project (October 2024). The report's last chapter outlines future work, including feeding the learned models into a story generator and better language processing for object types.
