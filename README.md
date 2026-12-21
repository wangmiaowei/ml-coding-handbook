# ML Coding Handbook

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25470881.svg)](https://doi.org/10.5281/zenodo.25470881)

A hands-on textbook for **ML coding interviews**: 30 Jupyter chapters that teach you to implement machine-learning building blocks from first principles, test them, explain them out loud, and adapt them when the interviewer changes the constraints.

Each chapter explains the idea, works an example, then gives you exercises with tests. Every exercise has a reference solution, and the tests check **what your code computes, not how you wrote it**.

## Who this is for
ML engineers and researchers preparing for the live coding rounds used by research labs and ML teams: implement a familiar operation (BatchNorm, attention, a loss, a sampler, a small system), make it correct and numerically sound, and keep talking while you do it. It is not a LeetCode course.

## Contents

| Part | # | Chapter |
|---|---|---|
| | 00 | [How to use this book](notebooks/00_how_to_use_this_book.ipynb) |
| **I. Tensors & numerics** | 01 | [Tensor fundamentals](notebooks/01_tensor_fundamentals.ipynb) |
| | 02 | [Tensor puzzles](notebooks/02_tensor_puzzles.ipynb) |
| | 03 | [Numerics, softmax & losses](notebooks/03_numerics_softmax_losses.ipynb) |
| **II. Learning machinery** | 04 | [Backprop, autograd & training loops](notebooks/04_backprop_autograd_training.ipynb) |
| | 05 | [Classic ML from scratch](notebooks/05_classic_ml_from_scratch.ipynb) |
| | 06 | [ML-flavoured algorithms](notebooks/06_ml_flavored_algorithms.ipynb) |
| **III. Core layers** | 07 | [BatchNorm deep dive](notebooks/07_batchnorm_deep_dive.ipynb) |
| | 08 | [Normalization family](notebooks/08_normalization_family.ipynb) |
| | 09 | [Convolution, pooling & video tensors](notebooks/09_conv_pooling_video.ipynb) |
| **IV. Attention & language models** | 10 | [Attention & Transformer](notebooks/10_attention_transformer.ipynb) |
| | 11 | [Vision & video transformers](notebooks/11_vision_video_transformers.ipynb) |
| | 12 | [Sequence models, SSMs & retrieval](notebooks/12_sequence_models_ssm_retrieval.ipynb) |
| | 13 | [Build a GPT from scratch](notebooks/13_gpt_from_scratch.ipynb) |
| | 14 | [Autograd engine, quantization & decoding primitives](notebooks/14_autograd_engine_llm_primitives.ipynb) |
| | 15 | [LLM serving systems](notebooks/15_llm_serving_systems.ipynb) |
| **V. Vision & geometry** | 16 | [Vision ops](notebooks/16_vision_ops.ipynb) |
| | 17 | [Image rotation & geometric transforms](notebooks/17_image_rotation_transforms.ipynb) |
| | 18 | [Geometry, 3D/4D & physics](notebooks/18_geometry_3d_4d_physics.ipynb) |
| | 19 | [From histograms to differentiable losses](notebooks/19_histogram_to_differentiable_loss.ipynb) |
| **VI. Generative models** | 20 | [Diffusion, flow matching & video world models](notebooks/20_diffusion_flow_world_models.ipynb) |
| | 21 | [Generative model building blocks](notebooks/21_vision_generative_models.ipynb) |
| | 22 | [Project: diffusion training, inpainting & score distillation](notebooks/22_project_diffusion_inpainting_sds.ipynb) |
| **VII. Scale & evaluation** | 23 | [Training engineering & post-training](notebooks/23_training_engineering_posttraining.ipynb) |
| | 24 | [Evaluation & experiment code](notebooks/24_evaluation_and_experiments.ipynb) |
| **VIII. Practical engineering** | 25 | [Stateful systems with progressive specs](notebooks/25_practical_coding_stateful_systems.ipynb) |
| | 26 | [Concurrency, batching & rate limiting](notebooks/26_practical_coding_concurrency.ipynb) |
| | 27 | [Iterators, parsers & dependency graphs](notebooks/27_practical_coding_parsers_iterators_graphs.ipynb) |
| **IX. Practice** | 28 | [Debugging drills](notebooks/28_debugging_drills.ipynb) |
| | 29 | [Mock interviews](notebooks/29_mock_interviews.ipynb) |

Solutions: the same names with `_solutions` in [`solutions/`](solutions/).

Companion guides:
- [`STUDY_PLANS.md`](STUDY_PLANS.md): 3-day, 1-week and 3-week tracks.
- [`CHEATSHEET.md`](CHEATSHEET.md): one-page review of conventions and formulas.
- [`COVERAGE.md`](COVERAGE.md): common ML coding question types mapped to chapters.
- [`EXTERNAL_PRACTICE.md`](EXTERNAL_PRACTICE.md): extra browser-graded problems, mapped to chapters.

## Quick start

```bash
git clone https://github.com/wangmiaowei/ml-coding-handbook.git
cd ml-coding-handbook
pip install -r requirements.txt
jupyter lab notebooks/00_how_to_use_this_book.ipynb
```

A CPU is enough: most chapters run in seconds. Chapter 22 trains a small diffusion model once (a few minutes on CPU) and caches it.

## How the tests work
The second cell of every chapter defines `assert_close`, `is_close`, `same_values` and `assert_shape`. They compare **values only**:
- Any container works: a torch tensor, a NumPy array, a list or a Python number.
- float32 vs float64 doesn't matter: tolerances follow the least precise dtype.
- Loops vs vectorized code doesn't matter.

Tests never inspect your source code or depend on private details of your implementation. When one fails, the message says where and by how much.

## Working with the sources
The notebooks are generated from `src/nbXX_*.py`:

```bash
python build.py          # regenerate every chapter (practice + solutions)
python build.py nb07     # regenerate one chapter
python verify.py         # run every reference solution and its tests
```

`build.py` never overwrites a practice notebook you have edited. It writes `XX_name_NEW.ipynb` next to it instead.

## Acknowledgements
Chapter 02 is inspired by Sasha Rush's [Tensor Puzzles](https://github.com/srush/Tensor-Puzzles) (MIT). The book also draws on ideas popularised by Andrej Karpathy's [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) and nanoGPT, and Stanford's CS231n. Papers are cited where their methods appear.

## Citation
If this handbook helps your work or teaching, please cite it. GitHub's **Cite this repository** button (right sidebar) gives APA and BibTeX from [`CITATION.cff`](CITATION.cff); the BibTeX entry below can be pasted straight into Overleaf:

```bibtex
@software{wang2026mlcodinghandbook,
  author    = {Wang, Miaowei},
  title     = {{ML Coding Handbook}: A Hands-On Textbook for Machine Learning Coding Interviews},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.25470881},
  url       = {https://doi.org/10.5281/zenodo.25470881}
}
```

## License
[MIT](LICENSE)
