# Spider Solitaire UI & Architecture Roadmap

## Goals
- Replace the colored-square card placeholders with real card graphics and modernize the UI (out of the 90s).
- Keep parity between an offline local version and an online GitHub Pages version so friends and family can easily try it.

## Preferred stacks
- **p5.js** (JavaScript): natural fit for GitHub Pages and an offline browser/PWA.
- **Processing (Java)**.
- **C# / Visual Basic** (Windows desktop apps).
- Avoid heavy 3D game engines (Unity / Unreal).

## Architecture: compute feasibility
`spider_undo_search.py` and `spider_advisor.py` use only the Python standard library (`heapq`, etc.) with no native or GPU dependencies. A GitHub Pages deployment can therefore run 100% client-side in the browser, either via a JS/TS port alongside p5.js or via Pyodide/WebAssembly, with no Python backend server.

## Reference data
`deal2_saved.json` has all 44 `covered_cards` recorded; use it as a reference deal for benchmarking/testing a fast full solve when all cards are known.
