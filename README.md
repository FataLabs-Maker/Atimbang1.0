# Atimbang1.0

Atimbang1.0 is a lightweight, open-weight, multi-model decision system
released under the **Apache License 2.0**. It routes a user request to
one of ten tools or actions across 35 languages (30 natural languages
plus Go, JavaScript, Python, SQL, and TypeScript). Everything in this
release is in English: labels, code, configuration, and documentation.
Only the training examples are multilingual, because the model must
understand requests written in those languages.

## Highlights

- Tiny and fast: **12.45 MB**, median **18.2 ms** per prediction on
  CPU, no GPU needed.
- Multilingual routing across 35 languages with ten tool labels.
- Robustness augmentation during training: typos, swapped letters,
  dropped words, and stripped punctuation, so slang and misspellings
  route more reliably.
- Extra training weight on hard slices (`web_search`, Hungarian,
  Thai, Japanese, Mandarin).
- Ensemble weights and hyperparameters chosen on a validation split,
  then evaluated once on an untouched test split.

## Architecture

A soft-voting ensemble of three models:

1. Word TF-IDF (1-2 grams) + Logistic Regression, weight 0.30
2. Character TF-IDF + Logistic Regression, weight 0.60
3. Structured text features + Random Forest, weight 0.10

Low-confidence requests fall back to an LLM (`needs_llm`) below a
confidence threshold of 0.55.

## Labels

`weather`, `calculator`, `web_search`, `reminder`, `calendar`,
`email`, `translation`, `summarization`, `music`, and `no_tool`.

## Training data

Trained on a balanced 35,000-example dataset: 100 examples for every
language-label pair across 35 languages (30 natural languages plus Go,
JavaScript, Python, SQL, and TypeScript). After exact-text
deduplication, 34,108 unique examples remained. The training dataset
itself is not redistributed in this repository.

## Results

Measured with the model trained on the 70% train split; the shipped
bundle uses the same recipe on 100% of the data.

| Metric | Value |
| --- | ---: |
| Held-out test accuracy (5117 examples) | 96.03% |
| Held-out macro F1 | 96.05% |
| Fresh English slang/typo set (60 examples) | 93.33% |
| Model size | 12.45 MB |
| Median latency (CPU) | 18.2 ms |

Weakest languages on the test split:
ja 91.3%, ar 91.3%, hi 92.0%, bn 92.7%, cs 92.7%.
Weakest labels:
no_tool 90.7%, web_search 92.8%, calendar 94.5%.

## Languages

Test accuracy per language, measured on the same held-out test split:

| Language | Code | Test accuracy |
| --- | --- | ---: |
| Arabic | `ar` | 91.3% |
| Bengali | `bn` | 92.7% |
| Czech | `cs` | 92.7% |
| Danish | `da` | 98.7% |
| German | `de` | 96.0% |
| Greek | `el` | 98.0% |
| English | `en` | 98.0% |
| Spanish | `es` | 95.3% |
| Finnish | `fi` | 94.7% |
| French | `fr` | 94.7% |
| Go | `go` | 100.0% |
| Hebrew | `he` | 96.0% |
| Hindi | `hi` | 92.0% |
| Hungarian | `hu` | 93.3% |
| Indonesian | `id` | 98.0% |
| Italian | `it` | 94.7% |
| Japanese | `ja` | 91.3% |
| JavaScript | `javascript` | 100.0% |
| Korean | `ko` | 96.7% |
| Malay | `ms` | 98.7% |
| Dutch | `nl` | 96.0% |
| Norwegian | `no` | 98.7% |
| Polish | `pl` | 94.7% |
| Portuguese | `pt` | 98.0% |
| Python | `python` | 99.3% |
| Romanian | `ro` | 94.7% |
| Russian | `ru` | 96.7% |
| SQL | `sql` | 98.7% |
| Swedish | `sv` | 99.3% |
| Thai | `th` | 94.0% |
| Turkish | `tr` | 95.3% |
| TypeScript | `typescript` | 100.0% |
| Ukrainian | `uk` | 96.7% |
| Vietnamese | `vi` | 95.3% |
| Mandarin Chinese | `zh` | 94.7% |

## Usage

```bash
pip install scikit-learn numpy
python predict.py "Will it rain in London tomorrow?"
python predict.py "split 385 three ways"
```

## Limitations

- Only ten intent labels; out-of-scope requests can be forced into a
  wrong label, mitigated but not eliminated by the `needs_llm`
  fallback.
- TF-IDF models recognize wording patterns, not deep meaning;
  unusual paraphrases can still miss.
- The model file is a Python pickle. Only load it from sources you
  trust.

## License

Apache License 2.0.

## Model weights

The model file `atimbang1.0.pkl` (12.45 MB) is published with the
[GitHub release](https://github.com/FataLabs-Maker/Atimbang1.0/releases)
and on Hugging Face at
[FataLabs/Atimbang1.0](https://huggingface.co/FataLabs/Atimbang1.0).
Place `atimbang1.0.pkl` next to `predict.py`, then run:

```bash
pip install -r requirements.txt
python predict.py "Will it rain in London tomorrow?"
```

## Links

- Hugging Face: https://huggingface.co/FataLabs/Atimbang1.0
- Fata Research Labs: https://www.fatalabs.xyz
