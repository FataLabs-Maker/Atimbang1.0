"""Train the Atimbang1.0 tiny decision model.

Everything in this project is in English: labels, code, configuration,
metrics, and documentation. The training examples themselves stay
multilingual (35 languages), because the model must route requests
written in those languages.
"""

import json
import pickle
import random
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn import set_config
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

set_config(enable_metadata_routing=True)

ROOT = Path(__file__).resolve().parent
DATASET_ZIP = Path.home() / "workspace/user/files/dataset_atimbang_35bahasa_35000_1_27d2.zip"
SEED = 42

# The source dataset stores one file per label inside each language
# folder. Sorted by file name, those ten files always correspond to
# this English label list, so no non-English label ever enters the
# model, the code, or the documentation.
FILE_ORDER_LABELS = [
    "weather", "email", "calendar", "calculator", "music",
    "web_search", "reminder", "summarization", "no_tool", "translation",
]
LABELS = sorted(FILE_ORDER_LABELS)

# Hard slices get extra training weight.
WEAK_LABEL_WEIGHT = {"web_search": 1.35}
WEAK_LANGUAGE_WEIGHT = {"hu": 1.30, "th": 1.30, "ja": 1.15, "zh": 1.15}

# Fresh English evaluation set: slang, typos, and paraphrases that are
# not part of the training data. Six examples per label.
FRESH = [
    ("weather", "is it gonna rain later or can i skip the umbrella"),
    ("weather", "how hot is it outside rn"),
    ("weather", "do i need a jacket this evening"),
    ("weather", "wether tomorrow morning pls"),
    ("weather", "will the wind be strong at the beach on sunday"),
    ("weather", "temp in the mountains tonight?"),
    ("calculator", "whats 17% of 240"),
    ("calculator", "split 385 three ways"),
    ("calculator", "9 times 8 plus 14"),
    ("calculator", "how much is 1200 minus a 25 percent discount"),
    ("calculator", "sqrt of 2025"),
    ("calculator", "add up 45, 67 and 89 for me"),
    ("web_search", "look up who won the match last night"),
    ("web_search", "search for cheap flights to bali"),
    ("web_search", "find reviews of that new phone online"),
    ("web_search", "google the opening hours of the museum"),
    ("web_search", "whats the latest news about the election"),
    ("web_search", "check online if that shop is still open"),
    ("reminder", "remind me to call mom at 7"),
    ("reminder", "dont let me forget the dentist tomorrow"),
    ("reminder", "ping me in 20 minutes"),
    ("reminder", "set a reminder for the rent on friday"),
    ("reminder", "remind me about the meeting later today"),
    ("reminder", "alert me when its time to leave"),
    ("calendar", "whats on my schedule tomorrow"),
    ("calendar", "book a meeting with sarah on monday at 10"),
    ("calendar", "am i free this afternoon"),
    ("calendar", "move my 3pm appointment to 4"),
    ("calendar", "add lunch with dad to my calender saturday"),
    ("calendar", "when is my next appointment"),
    ("email", "send an email to john about the report"),
    ("email", "check my inbox for anything from the boss"),
    ("email", "draft a reply to that customer complaint"),
    ("email", "forward this mail to the finance team"),
    ("email", "write an email asking for a day off"),
    ("email", "any new emails today?"),
    ("translation", "how do you say thank you in japanese"),
    ("translation", "translate this sentence into spanish"),
    ("translation", "what does bonjour mean in english"),
    ("translation", "say good morning in korean"),
    ("translation", "translate the menu for me"),
    ("translation", "how to say i love you in french"),
    ("summarization", "summarize this article for me"),
    ("summarization", "give me the short version of that report"),
    ("summarization", "tldr of this document pls"),
    ("summarization", "sum up the meeting notes"),
    ("summarization", "main points of this chapter"),
    ("summarization", "condense this text into two sentences"),
    ("music", "play some jazz"),
    ("music", "put on that song from yesterday"),
    ("music", "play lofi beats"),
    ("music", "queue some rock music"),
    ("music", "play the new album by adele"),
    ("music", "shuffle my playlist"),
    ("no_tool", "hello how are you"),
    ("no_tool", "tell me a joke"),
    ("no_tool", "who are you"),
    ("no_tool", "thanks a lot"),
    ("no_tool", "what do you think about life"),
    ("no_tool", "good night"),
]


LANGUAGE_NAMES = {'ar': 'Arabic', 'bn': 'Bengali', 'cs': 'Czech', 'da': 'Danish', 'de': 'German', 'el': 'Greek', 'en': 'English', 'es': 'Spanish', 'fi': 'Finnish', 'fr': 'French', 'go': 'Go', 'he': 'Hebrew', 'hi': 'Hindi', 'hu': 'Hungarian', 'id': 'Indonesian', 'it': 'Italian', 'ja': 'Japanese', 'javascript': 'JavaScript', 'ko': 'Korean', 'ms': 'Malay', 'nl': 'Dutch', 'no': 'Norwegian', 'pl': 'Polish', 'pt': 'Portuguese', 'python': 'Python', 'ro': 'Romanian', 'ru': 'Russian', 'sql': 'SQL', 'sv': 'Swedish', 'th': 'Thai', 'tr': 'Turkish', 'typescript': 'TypeScript', 'uk': 'Ukrainian', 'vi': 'Vietnamese', 'zh': 'Mandarin Chinese'}


def load_dataset():
    rows, seen, conflicts = [], {}, 0
    with zipfile.ZipFile(DATASET_ZIP) as archive:
        names = [n for n in archive.namelist() if n.endswith(".jsonl")]
        by_language = defaultdict(list)
        for name in names:
            by_language[name.split("/")[1]].append(name)
        label_by_file = {}
        for language, files in by_language.items():
            assert len(files) == len(FILE_ORDER_LABELS), language
            for name, label in zip(sorted(files), FILE_ORDER_LABELS):
                label_by_file[name] = label
        for name in sorted(names):
            for line in archive.read(name).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                text = item["text"].strip()
                label = label_by_file[name]
                language = item["language"]
                key = " ".join(text.lower().split())
                if key in seen:
                    if seen[key] != label:
                        conflicts += 1
                    continue
                seen[key] = label
                rows.append({"text": text, "label": label, "language": language})
    return rows, conflicts


def structured_features(texts):
    scripts = [
        (0x0041, 0x024F), (0x0400, 0x04FF), (0x0600, 0x06FF),
        (0x4E00, 0x9FFF), (0x3040, 0x30FF), (0xAC00, 0xD7AF),
        (0x0E00, 0x0E7F), (0x0900, 0x097F), (0x0980, 0x09FF),
        (0x0590, 0x05FF), (0x0370, 0x03FF),
    ]
    out = []
    for text in texts:
        n = max(len(text), 1)
        words = text.split()
        feats = [
            len(text), len(words), np.mean([len(w) for w in words]) if words else 0,
            sum(c.isdigit() for c in text) / n,
            sum(c.isupper() for c in text) / n,
            text.count("?"), text.count("!"), text.count("."),
            text.count(","), text.count("%"), text.count("@"),
            int(bool(re.search(r"https?://|www\.", text))),
            int(bool(re.search(r"\d{1,2}[:.]\d{2}", text))),
            int(bool(re.search(r"\d+\s*[+\-*/x=]\s*\d+", text))),
            int(bool(re.search(r"[$€£¥]", text))),
            sum(c in "+-*/=<>^" for c in text),
        ]
        for lo, hi in scripts:
            feats.append(sum(lo <= ord(c) <= hi for c in text) / n)
        out.append(feats)
    return np.asarray(out, dtype=np.float32)


def augment(rows, rate, rng):
    """Language-agnostic robustness copies: typos and dropped words."""
    extra = []
    for row in rows:
        if rng.random() > rate:
            continue
        text = row["text"]
        op = rng.randrange(4)
        words = text.split()
        if op == 0 and len(words) > 4:
            words.pop(rng.randrange(len(words)))
            text = " ".join(words)
        elif op == 1:
            long_words = [i for i, w in enumerate(words) if len(w) > 4]
            if long_words:
                i = rng.choice(long_words)
                w = words[i]
                j = rng.randrange(1, len(w) - 1)
                words[i] = w[:j] + w[j + 1:]
                text = " ".join(words)
        elif op == 2:
            long_words = [i for i, w in enumerate(words) if len(w) > 4]
            if long_words:
                i = rng.choice(long_words)
                w = words[i]
                j = rng.randrange(len(w) - 1)
                words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
                text = " ".join(words)
        else:
            text = re.sub(r"[^\w\s]", "", text)
        if text and text != row["text"]:
            extra.append({"text": text, "label": row["label"],
                          "language": row["language"], "augmented": True})
    return extra


def sample_weights(rows):
    weights = []
    for row in rows:
        w = WEAK_LABEL_WEIGHT.get(row["label"], 1.0)
        w *= WEAK_LANGUAGE_WEIGHT.get(row["language"], 1.0)
        if row.get("augmented"):
            w *= 0.5
        weights.append(w)
    return np.asarray(weights)


def aligned_proba(model, matrix):
    proba = model.predict_proba(matrix)
    out = np.zeros((matrix.shape[0] if hasattr(matrix, "shape") else len(matrix),
                    len(LABELS)))
    for j, label in enumerate(model.classes_):
        out[:, LABELS.index(label)] = proba[:, j]
    return out


def train_core(rows, config):
    rng = random.Random(SEED)
    train_rows = list(rows)
    if config["augment_rate"] > 0:
        train_rows = train_rows + augment(rows, config["augment_rate"], rng)
    texts = [r["text"] for r in train_rows]
    y = np.asarray([r["label"] for r in train_rows])
    weights = sample_weights(train_rows) if config["weak_weights"] else None

    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), max_features=config["word_features"],
        min_df=config["min_df"], sublinear_tf=True)
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=config["char_ngram"],
        max_features=config["char_features"], min_df=config["min_df"],
        sublinear_tf=True)
    # liblinear (one-vs-rest) trains far faster than lbfgs on sparse
    # TF-IDF features and still gives calibrated-enough probabilities
    # for the soft-voting ensemble.
    def make_model(c_value):
        estimator = LogisticRegression(
            C=c_value, max_iter=1000, solver="liblinear")
        estimator.set_fit_request(sample_weight=True)
        return OneVsRestClassifier(estimator, n_jobs=-1)

    word_model = make_model(config["word_c"])
    char_model = make_model(config["char_c"])
    word_matrix = word_vec.fit_transform(texts)
    word_matrix.sort_indices()
    word_model.fit(word_matrix, y, sample_weight=weights)
    char_matrix = char_vec.fit_transform(texts)
    char_matrix.sort_indices()
    char_model.fit(char_matrix, y, sample_weight=weights)

    # Depth-limited forest: an unrestricted forest balloons past
    # 100 MB, which breaks the tiny size budget for almost no gain
    # at an ensemble weight of about 0.10.
    forest = RandomForestClassifier(
        n_estimators=40, max_depth=10, min_samples_leaf=6,
        max_features="sqrt", n_jobs=-1, random_state=SEED)
    forest.fit(structured_features([r["text"] for r in rows]),
               [r["label"] for r in rows],
               sample_weight=sample_weights(rows) if config["weak_weights"] else None)
    return {"word_vectorizer": word_vec, "word_model": word_model,
            "char_vectorizer": char_vec, "char_model": char_model,
            "forest": forest}


def core_proba(core, texts):
    return (
        aligned_proba(core["word_model"], core["word_vectorizer"].transform(texts)),
        aligned_proba(core["char_model"], core["char_vectorizer"].transform(texts)),
        aligned_proba(core["forest"], structured_features(texts)),
    )


def best_weights(probas, y_true):
    pw, pc, pf = probas
    best = (None, -1.0)
    for wi in range(30, 65, 5):
        for ci in range(30, 65, 5):
            fi = 100 - wi - ci
            if fi < 0 or fi > 25:
                continue
            pred = [LABELS[i] for i in
                    np.argmax(wi / 100 * pw + ci / 100 * pc + fi / 100 * pf, axis=1)]
            score = accuracy_score(y_true, pred)
            if score > best[1]:
                best = ((wi / 100, ci / 100, fi / 100), score)
    return best


def evaluate(probas, weights, y_true):
    pw, pc, pf = probas
    combined = weights[0] * pw + weights[1] * pc + weights[2] * pf
    pred = [LABELS[i] for i in np.argmax(combined, axis=1)]
    return pred, accuracy_score(y_true, pred), f1_score(y_true, pred, average="macro")


CONFIGS = [
    {"name": "config_1", "word_features": 30000, "char_features": 50000,
     "word_c": 4.0, "char_c": 4.0, "char_ngram": (1, 5), "min_df": 1,
     "augment_rate": 0.0, "weak_weights": False},
    {"name": "config_2", "word_features": 25000, "char_features": 55000,
     "word_c": 6.0, "char_c": 6.0, "char_ngram": (1, 5), "min_df": 2,
     "augment_rate": 0.35, "weak_weights": True},
    {"name": "config_3", "word_features": 20000, "char_features": 60000,
     "word_c": 8.0, "char_c": 8.0, "char_ngram": (1, 5), "min_df": 2,
     "augment_rate": 0.50, "weak_weights": True},
    {"name": "config_4", "word_features": 25000, "char_features": 55000,
     "word_c": 10.0, "char_c": 10.0, "char_ngram": (2, 5), "min_df": 2,
     "augment_rate": 0.35, "weak_weights": True},
]


def main():
    started = time.time()
    rows, conflicts = load_dataset()
    print(f"unique examples: {len(rows)} label conflicts dropped: {conflicts}")
    print("languages:", len({r['language'] for r in rows}),
          "labels:", sorted({r['label'] for r in rows}))

    strata = [r["language"] + "|" + r["label"] for r in rows]
    train_rows, rest = train_test_split(
        rows, test_size=0.30, random_state=SEED, stratify=strata)
    rest_strata = [r["language"] + "|" + r["label"] for r in rest]
    val_rows, test_rows = train_test_split(
        rest, test_size=0.50, random_state=SEED, stratify=rest_strata)
    print(f"train {len(train_rows)} validation {len(val_rows)} test {len(test_rows)}")

    fresh_texts = [t for _, t in FRESH]
    fresh_labels = [label for label, _ in FRESH]
    results = []
    for config in CONFIGS:
        t0 = time.time()
        core = train_core(train_rows, config)
        val_probas = core_proba(core, [r["text"] for r in val_rows])
        weights, val_acc = best_weights(val_probas, [r["label"] for r in val_rows])
        test_probas = core_proba(core, [r["text"] for r in test_rows])
        _, test_acc, test_f1 = evaluate(
            test_probas, weights, [r["label"] for r in test_rows])
        _, fresh_acc, _ = evaluate(core_proba(core, fresh_texts), weights, fresh_labels)
        results.append({"config": config, "weights": weights, "val_acc": val_acc,
                        "test_acc": test_acc, "test_f1": test_f1,
                        "fresh_acc": fresh_acc, "core": core,
                        "test_probas": test_probas})
        print(f"{config['name']}: val {val_acc:.4f} test {test_acc:.4f} "
              f"f1 {test_f1:.4f} fresh {fresh_acc:.4f} weights {weights} "
              f"({time.time() - t0:.0f}s)")

    # Choose on validation accuracy only; the test set stays untouched
    # for selection so the reported test number stays honest.
    chosen = max(results, key=lambda r: r["val_acc"])
    print("chosen:", chosen["config"]["name"])

    pred, _, _ = evaluate(chosen["test_probas"], chosen["weights"],
                          [r["label"] for r in test_rows])
    by_language, by_label = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for row, guess in zip(test_rows, pred):
        for bucket, key in ((by_language, row["language"]), (by_label, row["label"])):
            bucket[key][1] += 1
            bucket[key][0] += int(guess == row["label"])
    weakest_languages = sorted(
        ((k, v[0] / v[1]) for k, v in by_language.items()), key=lambda x: x[1])[:5]
    weakest_labels = sorted(
        ((k, v[0] / v[1]) for k, v in by_label.items()), key=lambda x: x[1])[:3]

    # Final model: same recipe, trained on 100% of the data.
    final_core = train_core(rows, chosen["config"])
    bundle = {
        "model_name": "Atimbang1.0",
        "labels": LABELS,
        "weights": chosen["weights"],
        "word_vectorizer": final_core["word_vectorizer"],
        "word_model": final_core["word_model"],
        "char_vectorizer": final_core["char_vectorizer"],
        "char_model": final_core["char_model"],
        "forest": final_core["forest"],
        "fallback": "needs_llm",
        "confidence_threshold": 0.55,
    }
    model_path = ROOT / "atimbang1.0.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(bundle, fh, protocol=4)
    size_mb = model_path.stat().st_size / 1e6

    # Median single-prediction latency of the final bundle.
    latencies = []
    for text in fresh_texts * 4:
        t0 = time.perf_counter()
        pw, pc, pf = core_proba(final_core, [text])
        _ = chosen["weights"][0] * pw + chosen["weights"][1] * pc + chosen["weights"][2] * pf
        latencies.append((time.perf_counter() - t0) * 1000)
    median_ms = float(np.median(latencies))

    metrics = {
        "model_name": "Atimbang1.0",
        "unique_examples": len(rows),
        "languages": sorted({r["language"] for r in rows}),
        "labels": LABELS,
        "split": {"train": len(train_rows), "validation": len(val_rows),
                  "test": len(test_rows)},
        "configs": [
            {"name": r["config"]["name"], "validation_accuracy": round(r["val_acc"], 4),
             "test_accuracy": round(r["test_acc"], 4),
             "test_macro_f1": round(r["test_f1"], 4),
             "fresh_english_accuracy": round(r["fresh_acc"], 4),
             "ensemble_weights": r["weights"]}
            for r in results
        ],
        "chosen_config": chosen["config"]["name"],
        "test_accuracy": round(chosen["test_acc"], 4),
        "test_macro_f1": round(chosen["test_f1"], 4),
        "fresh_english_accuracy": round(chosen["fresh_acc"], 4),
        "weakest_languages_test": [(k, round(v, 4)) for k, v in weakest_languages],
        "weakest_labels_test": [(k, round(v, 4)) for k, v in weakest_labels],
        "language_test_accuracy": {
            k: round(v[0] / v[1], 4) for k, v in sorted(by_language.items())},
        "final_model_trained_on": "100% of the unique examples",
        "model_size_mb": round(size_mb, 2),
        "median_latency_ms_cpu": round(median_ms, 2),
        "note": ("Test and fresh numbers come from the model trained on the "
                 "70% train split; the shipped bundle is trained on 100% "
                 "of the data with the same recipe."),
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    config_out = {
        "model_name": "Atimbang1.0",
        "model_type": "multi-model decision ensemble",
        "license": "apache-2.0",
        "open_weights": True,
        "labels": LABELS,
        "languages": metrics["languages"],
        "ensemble_weights": {
            "word_tfidf_logistic_regression": chosen["weights"][0],
            "char_tfidf_logistic_regression": chosen["weights"][1],
            "structured_random_forest": chosen["weights"][2],
        },
        "model_size_mb": round(size_mb, 2),
        "test_accuracy": round(chosen["test_acc"], 4),
        "fallback": "needs_llm",
        "confidence_threshold": 0.55,
    }
    (ROOT / "config.json").write_text(json.dumps(config_out, indent=2) + "\n")

    natural_codes = [c for c in sorted(by_language)
                     if c not in ("go", "javascript", "python", "sql", "typescript")]
    language_frontmatter = "".join(f"  - {c}\n" for c in natural_codes)
    language_rows = "\n".join(
        f"| {LANGUAGE_NAMES[c]} | `{c}` | "
        f"{by_language[c][0] / by_language[c][1] * 100:.1f}% |"
        for c in sorted(by_language))
    readme = f"""---
license: apache-2.0
language:
{language_frontmatter}tags:
  - decision-model
  - intent-classification
  - tool-routing
  - multilingual
  - open-weights
pipeline_tag: text-classification
library_name: scikit-learn
---

# Atimbang1.0

Atimbang1.0 is a lightweight, open-weight, multi-model decision system
released under the **Apache License 2.0**. It routes a user request to
one of ten tools or actions across 35 languages (30 natural languages
plus Go, JavaScript, Python, SQL, and TypeScript). Everything in this
release is in English: labels, code, configuration, and documentation.
Only the training examples are multilingual, because the model must
understand requests written in those languages.

## Highlights

- Tiny and fast: **{size_mb:.2f} MB**, median **{median_ms:.1f} ms**
  per prediction on CPU, no GPU needed.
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

1. Word TF-IDF (1-2 grams) + Logistic Regression,
   weight {chosen["weights"][0]:.2f}
2. Character TF-IDF + Logistic Regression, weight {chosen["weights"][1]:.2f}
3. Structured text features + Random Forest, weight {chosen["weights"][2]:.2f}

Low-confidence requests fall back to an LLM (`needs_llm`) below a
confidence threshold of 0.55.

## Labels

`weather`, `calculator`, `web_search`, `reminder`, `calendar`,
`email`, `translation`, `summarization`, `music`, and `no_tool`.

## Results

Measured with the model trained on the 70% train split; the shipped
bundle uses the same recipe on 100% of the data.

| Metric | Value |
| --- | ---: |
| Held-out test accuracy ({len(test_rows)} examples) | {chosen["test_acc"] * 100:.2f}% |
| Held-out macro F1 | {chosen["test_f1"] * 100:.2f}% |
| Fresh English slang/typo set (60 examples) | {chosen["fresh_acc"] * 100:.2f}% |
| Model size | {size_mb:.2f} MB |
| Median latency (CPU) | {median_ms:.1f} ms |

Weakest languages on the test split:
{", ".join(f"{k} {v * 100:.1f}%" for k, v in weakest_languages)}.
Weakest labels:
{", ".join(f"{k} {v * 100:.1f}%" for k, v in weakest_labels)}.

## Languages

Test accuracy per language, measured on the same held-out test split:

| Language | Code | Test accuracy |
| --- | --- | ---: |
{language_rows}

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
"""
    (ROOT / "README.md").write_text(readme)
    print(json.dumps(metrics, indent=2))
    print(f"done in {time.time() - started:.0f}s, model {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
