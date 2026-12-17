# Reading a never-written PSUM tile crashes the compiler with an assertion

**Area:** compiler · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

A kernel copies a PSUM tile to SBUF without any instruction having written it. `nki.simulate` accepts it. The compiler (`walrus_driver`) aborts with `Assertion 'Val && "isa<> used on a null pointer"' failed` and `Fatal Python error: Aborted`. If a matmul writes part of the tile first, everything compiles.

## Expected

A diagnostic naming the tile and the line ("PSUM tile read before any write"), not an abort of the compiler process.

## Why it matters

The crash gives no hint of the cause; in a large kernel it takes bisection to find.

## Run

CPU only: the compiler and nki.simulate are enough, no NeuronCore needed.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
compiler on a read of a never-written PSUM tile

PSUM tile partly written by a matmul, then read
   nki.simulate : ok
   compile trn2 : ok

PSUM tile never written, then read
   nki.simulate : ok
   compile trn2 : NCCError
      walrus_driver: /usr/local/include/llvm/Support/Casting.h:109: static bool llvm::isa_impl_cl<bir::AccessPattern, const bir::Argument *>::doit(const From *) [To = bir::AccessPattern, From = const bir::Argument *]: Assertion `Val && "isa<> used on a null pointer"' failed.
      Fatal Python error: Aborted
      Extension modules: neuronxcc.driver, neuronxcc.driver.CommandDriver, neuronxcc.logging.ErrorMessages, neuronxcc.logging, neuronxcc.starfish, neuronxcc.starfish.penguin, neuronxcc.starfish.penguin.ir, neuronxcc.starfish.penguin.ir.DebugInfo, numpy._core._multiarray_umath, numpy.linalg._umath_linalg, 

VERDICT: REPRODUCED -- the compiler aborts on an internal assertion, not a user diagnostic
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
