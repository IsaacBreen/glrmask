import subprocess,re
L=[l.split() for l in open('commits.txt')]
inc=''.join(f"          - {{sha: {subprocess.check_output(['git','rev-parse',c+'^{commit}'],text=True).strip()}, label: {n}}}\n" for c,n in L)
open('.github/workflows/versions.yml','w',newline='\n').write(f'''name: First mask by commit
on:
  push:
    branches: ["check/versions"]
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-24.04
    timeout-minutes: 40
    strategy:
      fail-fast: false
      matrix:
        include:
{inc}    steps:
      - uses: actions/checkout@v6
        with:
          ref: ${{{{ matrix.sha }}}}
      - run: |
          pip install -q "maturin>=1.14,<2.0"
          cd python && maturin build --release -i python3.12 --compatibility linux -o ../dist
      - uses: actions/upload-artifact@v7
        with:
          name: ${{{{ matrix.label }}}}
          path: dist/*.whl
  run:
    needs: build
    if: always()
    runs-on: ubuntu-24.04
    timeout-minutes: 60
    steps:
      - uses: actions/checkout@v6
      - uses: actions/download-artifact@v8
        with:
          path: wheels
      - run: |
          lscpu | grep "Model name"; nproc
          git clone -q --depth 1 https://github.com/guidance-ai/jsonschemabench bench
          curl -sSfL -o tokenizer.json https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/resolve/main/tokenizer.json
          mkdir out; ls wheels > probe/versions
          for v in $(cat probe/versions); do python3 -m venv v/$v; v/$v/bin/pip install -q wheels/$v/*.whl numpy tokenizers==0.22.1 || echo "NO $v"; done
          export RAYON_NUM_THREADS=4
          for r in 1 2 3; do for v in $(cat probe/versions); do v/$v/bin/python -I probe/ttfm.py out/$v-$r.json $v || echo "FAILED $v"; done; done
          v/$(tail -1 probe/versions)/bin/python probe/show.py
''')
