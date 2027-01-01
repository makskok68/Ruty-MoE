# main (idea)
Sorry, not yet. But they're on their way.

**Ruty-MoE (`Ruty T:MoE Nano Experimental:V4`)** — tiny Mixture of Experts on pure NumPy: separately trained compact experts packed into **SuperBlocks** inside a single `moe_model.ruty` binary container with mmap support, logical **Theme Blocks** with dedicated routers, confidence-based dynamic expert selection, a shared **`NeuronMap`** addressing contract, a BPE tokenizer, a context window with learned positional weights, and message-level routing.

> Модель, которая обучится даже на картошке. Ну или на вашем компьютере
> это уже как посмотреть -> он считает, что у вас слабенький ноутбук. ✌️

## Quick start

Requires Python 3 and `numpy` (`python -m pip install numpy`).

```bash
python main.py train                                         # train experts -> single moe_model.ruty
python main.py run                                           # generation demo
python main.py run --prompt 'Привет!' --top-k 1 --debug      # single expert + step-by-step debug trace
python main.py run --prompt 'калькулятор' --sample 3 --temperature 0.8 --top-k 2 --show-route

