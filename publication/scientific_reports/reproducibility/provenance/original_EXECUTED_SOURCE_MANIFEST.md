# Executed confirmatory source manifest

This manifest records the executed Perun files named by the frozen release
record. It is an integrity aid, not a substitute for the files themselves.
The current public release must not claim end-to-end reproducibility until the
files are restored from Perun and their SHA-256 values match this list.

| Executed path | SHA-256 |
|---|---|
| `test/llm/confirmatory_execution.py` | `a96d691ff91d22b16bdbafbaa9a336efa049d6d3eb6c1fbe9984c0a84d8ce1bc` |
| `test/llm/confirmatory_protocol.py` | `71ce39c0dfc56c25ca4c5d40b9dc4dca49aa38273c10ae53c727f60cc34bb87a` |
| `test/llm/confirmatory_statistics.py` | `af9bb0c28e7102959f89d21acd6a0e636009c696ee5823701a9220abe59aa948` |
| `test/llm/confirmatory_submit.py` | `853797fef308d61a4e88a9a753269e53a1a1d7e26059b1b0084a533bcdab41c3` |
| `test/llm/confirmatory_workflow.py` | `cadd076307fff134a5977463943590c127368477ab2d4e8353a080c495cb265a` |
| `test/llm/freeze_confirmatory_release.py` | `1b4ea96ec370681c0ee071ed33b6d43920257c3f705302dee85c09aac6f02c69` |
| `test/llm/test_confirmatory_protocol.py` | `9b931ecee6c8576417767c2f068ca78b3dece1094d86e1dcf7d8ffeff4785abf` |
| `test/llm/test_confirmatory_statistics.py` | `1445583806f8fa43edd1b39b037928a94ed75bc9221dfacf9f15d48e7d9f36ad` |
| `test/llm/test_confirmatory_workflow.py` | `776b1f6ea46aba9dc2c0a4062484d4b8a4075e57dff650d5eaaccb45e2a15f94` |
| `test/training/train_flowbench_confirmatory.py` | `5f0fafcf3f168d8f7a29d308ba29d5f0f0376d28ee2340bb62ee6a4a9f05420d` |
| `test/config/flowbench_confirmatory_20261202.json` | `85c03e61df05036063a627e9ba381476849d1545c5653c3bc1e3f342e34cc44e` |
| `test/scripts/120_confirmatory_worker.sbatch` | `47c09c76667338b8d48519270a72ba5aded4f7d3e310d0c961c0bc3fe1656c83` |

The frozen final catalog SHA-256 is
`dc2a7bc5d1d61dd821fda4b3f308f2ac531f1320ad2ea515c3623128ee37d481`.
