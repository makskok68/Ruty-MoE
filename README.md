# main (idea)
Sorry, not yet. But they're on their way.

**Ruty-MoE (`Ruty T:MoE Nano Experimental:V2`)** — tiny Mixture of Experts on pure NumPy: 20 separately trained experts packed into sharded 64-expert **SuperBlocks** (`expert_block_XX.npz`), a shared **`NeuronMap`** addressing contract, a shared tokenizer with punctuation separation, a 3-token context window with learned positional weights, and message-level routing.

> Модель, которая обучится даже на картошке. Ну или на вашем компьютере
> это уже как посмотреть -> он считает, что у вас слабенький ноутбук. ✌️

## Quick start

Requires Python 3 and `numpy` (`python -m pip install numpy`).

```bash
python main.py train                                         # train 20 experts -> blocks/ + router -> moe_model.npz
python main.py run                                           # generation demo
python main.py run --prompt 'Привет!' --top-k 1 --debug      # single expert + step-by-step debug trace
python main.py run --prompt 'калькулятор' --sample 3 --temperature 0.8 --top-k 2 --show-route

