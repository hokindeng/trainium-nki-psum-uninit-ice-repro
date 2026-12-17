#!/usr/bin/env python3
"""Reading a PSUM tile that no instruction ever wrote makes the compiler fail with an internal
assertion instead of a diagnostic. Writing part of the same tile first compiles fine.
nki.simulate accepts both kernels.

    python run.py            # CPU only: no NeuronCore needed
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
F32 = nl.float32


def make(write_first):
    @nki.jit
    def peek_psum(seed):
        out = nl.ndarray((P, 512), F32, buffer=nl.shared_hbm)
        o2 = nl.ndarray((P, 1), F32, buffer=nl.shared_hbm)
        s = nl.ndarray((P, 1), F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=s, src=seed)
        t = nl.ndarray((P, 512), F32, buffer=nl.sbuf)
        ps = nl.ndarray((P, 512), F32, buffer=nl.psum)
        if write_first:                     # write 8 of the 512 columns with a matmul first
            za = nl.ndarray((P, P), F32, buffer=nl.sbuf)
            zb = nl.ndarray((P, 8), F32, buffer=nl.sbuf)
            nisa.memset(dst=za, value=0.0)
            nisa.memset(dst=zb, value=0.0)
            nisa.nc_matmul(dst=ps[:, 0:8], stationary=za, moving=zb, accumulate=False)
        nisa.tensor_copy(dst=t, src=ps)
        nisa.dma_copy(dst=out, src=t)
        nisa.dma_copy(dst=o2, src=s)
        return out, o2
    return peek_psum


def main():
    trn.header("compiler on a read of a never-written PSUM tile")
    seed = np.zeros((P, 1), np.float32)
    res = {}
    for title, wf in (("PSUM tile partly written by a matmul, then read", True),
                      ("PSUM tile never written, then read", False)):
        k = make(wf)
        print(f"\n{title}")
        try:
            trn.simulate(k, seed)
            print("   nki.simulate : ok")
        except Exception as e:
            print(f"   nki.simulate : {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        try:
            trn.compile_trn2(k, seed, artifacts_dir=f"/tmp/psum_{int(wf)}")
            res[wf] = "ok"
            print("   compile trn2 : ok")
        except BaseException as e:
            text = str(e)
            lines = [l.strip() for l in text.splitlines() if "assert" in l.lower() or "error" in l.lower()]
            res[wf] = text
            print(f"   compile trn2 : {type(e).__name__}")
            for l in (lines or text.splitlines())[:6]:
                print("      " + l[:300])
    bad = res.get(False, "ok") != "ok"
    assertion = "assert" in str(res.get(False, "")).lower()
    return trn.verdict(bad and assertion, "the compiler aborts on an internal assertion, not a user diagnostic")


if __name__ == "__main__":
    sys.exit(main())
