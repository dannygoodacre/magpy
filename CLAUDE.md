# MagPy: instructions for Claude

MagPy is being rewritten from scratch on the `rewrite` branch. It is a PyTorch library for Pauli-operator algebra and Magnus-based solvers for the Liouville–von Neumann and Schrödinger equations.

## Read first, every session

0. `HANDOFF.md` §0 gives the current state of the rewrite: what is done, which document holds what, the open work, and the owner decisions pending. Read it before anything else.
1. `REWRITE_PLAN.md` explains the stages, decisions D1–D13, the autograd rules and the gotchas. Work on the stage you are asked to do and nothing else.
2. `DESIGN.md` holds the concrete design. Stage 1 creates it. Its "Status" section records what earlier stages did, changed or left unverified.
3. `HANDOFF.md` §1–§8 describe the maths and the **old** code's behaviour, including the bug ledger in §7.
4. `NOT_CHECKED.md` is the live list of open questions. Items marked **ATTENTION** need the owner's decision before you work on them.

If these files disagree, the order of authority is DESIGN.md, then REWRITE_PLAN.md, then HANDOFF.md, then the old code.

## Rules

- **The old code is not the specification.** It lives in the worktree at `../magpy-old`. Read it only to check how the old code behaved, and never copy it, because many of its numerical paths are wrong (HANDOFF §7).
- **Decisions D1–D13 in REWRITE_PLAN.md are settled.** If one turns out to be unworkable, stop and ask rather than working around it.
- **Expected values in tests must come from an independent source:** dense matrices built in the test, analytic results, or measured convergence orders. Never run the new code and paste its output in as the expected value.
- **Never loosen a tolerance, skip a test, or mark one xfail without a written reason** in the test. Reviews check this.
- **Integrators must be tested on the time-dependent, non-commuting H `sin(t)*X(0) + Y(0)`**, and you must report the measured order. Report measured error ratios rather than claiming an order.
- **Follow the autograd rules** in REWRITE_PLAN.md: no in-place ops on tensors that may need gradients, no `.item()` or value-based branching in numerical code, no `torch.tensor(tensor)`, and pruning only as allowed by rule 4.
- **One bit-order helper.** Masks use bit i = qubit i. Dense matrices and kets put qubit 0 at the MSB (D1). Only the helper defined in stage 2 converts between the two.
- **Formulas marked [recalled] in HANDOFF are unverified.** Check them against the PDFs in `references/`, if present, and then with a test before relying on them.
- **Keep scope tight.** Write new ideas in DESIGN.md → "Later" instead of implementing them.
- **Finish each stage** by adding an entry to DESIGN.md → "Status": what you did, how it departs from the plan, and what you did not verify.

## Commands

- Run tests with `.venv/bin/python -m pytest`.
- Python 3.14 and torch live in `.venv`. Don't install packages outside it, and say what you're installing and why.
- Don't commit, push or delete files without asking.

## Reference papers (`references/`)

The owner will collect these PDFs. Until a file is present, any formula taken from it counts as [recalled]. The titles below were written from memory; check them when you download the papers.

**Present (2026-12-01), saved under the authors' names rather than the file names below:**
- `references/S. Blanes, F. Casas, J. A. Oteo and J. Ros.pdf` (paper 1)
- `references/A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett and A. Zanna.pdf` (paper 2)
- `references/N. Hatano and M. Suzuki.pdf` (paper 3)
- `references/A. J. Baldwin and J. A. Jones.pdf` (paper 4)

Papers 5–7 are not present.

**Required before stage 7 (Magnus):**

1. S. Blanes, F. Casas, J. A. Oteo and J. Ros, "The Magnus expansion and some of its applications", *Physics Reports* **470** (2009), 151–238. Save as `references/blanes2009_magnus.pdf`. This is the main source for Magnus-4 with GL2 and GL3 quadrature and for the commutator formulas.
2. A. Iserles, H. Z. Munthe-Kaas, S. P. Nørsett and A. Zanna, "Lie-group methods", *Acta Numerica* **9** (2000), 215–365. Save as `references/iserles2000_liegroup.pdf`. Use it for the quadrature-based Magnus formulas and the GL2 commutator coefficient.

**Required before stage 8 (splitting):**

3. N. Hatano and M. Suzuki, "Finding Exponential Product Formulas of Higher Orders", in *Quantum Annealing and Related Optimization Methods*, Lecture Notes in Physics **679** (2005), 37–68. Save as `references/hatano2005_splitting.pdf`. Use it for the S2/S4 recursion and the coefficient p = 1/(4 − 4^{1/3}).

**Optional:**

4. A. J. Baldwin and J. A. Jones, "Efficiently computing the Uhlmann fidelity for density matrices", *Physical Review A* **107** (2023), 012427. Save as `references/baldwin2023_fidelity.pdf`. Only needed if stage 5 uses the faster fidelity formula.
5. M. Suzuki, "Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations", *Physics Letters A* **146** (1990), 319–323. Save as `references/suzuki1990_fractal.pdf`. This is the original source for the S4 recursion.
6. W. Magnus, "On the exponential solution of differential equations for a linear operator", *Communications on Pure and Applied Mathematics* **7** (1954), 649–673. Save as `references/magnus1954.pdf`. Cited for history only.

**Later (deferred features, not needed now):**

7. S. Blanes and P. C. Moan, "Fourth- and sixth-order commutator-free Magnus integrators for linear and non-linear dynamical systems", *Applied Numerical Mathematics* **56** (2006), 1519–1537. Covers the CF4 scheme that is on the "Later" list.
