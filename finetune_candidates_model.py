"""
finetune_candidates_model.py
=============================
Fine-tunes all-MiniLM-L6-v2 (the model candidates.py uses out of the box)
on the dataset built by build_training_data.py - real internal-linking
examples harvested from public SEO/marketing blogs.

WHY FINE-TUNE AT ALL: the off-the-shelf model already understands general
English semantics well. Fine-tuning nudges it specifically toward "does
this paragraph belong linked to this page title" - the exact judgment
candidates.py needs, using real examples of that judgment already made
by professional SEO writers on public sites.

THE LOSS FUNCTION - MultipleNegativesRankingLoss: this is the standard
choice for "these two texts belong together" training when you only have
POSITIVE pairs (you don't need explicit similarity scores, just examples
of true pairs). For each (text, target_title) pair in a training batch,
it pulls their embeddings closer together, and treats every OTHER
target_title in that same batch as an implicit negative - pushing them
apart. This is why build_training_data.py's negative pairs are mostly
redundant with what this loss does automatically, but having explicit
negatives too doesn't hurt and helps the eval set be meaningful.

Run (on your own machine, after build_training_data.py has produced
training_data.jsonl):
    pip3 install sentence-transformers
    python3 finetune_candidates_model.py
"""

from __future__ import annotations
import json
import random
from pathlib import Path

from sentence_transformers import (
    SentenceTransformer,
    InputExample,
    losses,
    evaluation,
)
from torch.utils.data import DataLoader

BASE_MODEL = "all-MiniLM-L6-v2"
DATA_FILE = "training_data.jsonl"
OUTPUT_DIR = "finetuned-interlinking-model"
EPOCHS = 4
BATCH_SIZE = 16
EVAL_HOLDOUT_FRACTION = 0.15  # keep 15% of data aside, never trained on,
                               # purely to measure before/after accuracy


def load_dataset():
    rows = [json.loads(line) for line in Path(DATA_FILE).read_text().splitlines() if line.strip()]
    random.shuffle(rows)

    split_point = int(len(rows) * (1 - EVAL_HOLDOUT_FRACTION))
    train_rows = rows[:split_point]
    eval_rows = rows[split_point:]
    return train_rows, eval_rows


def to_training_examples(rows):
    """
    MultipleNegativesRankingLoss only wants POSITIVE pairs - it generates
    its own negatives from the rest of the batch. So we filter to
    label==1 rows here; the label==0 rows from build_training_data.py are
    used only in the eval set below, where explicit negatives ARE useful
    (they let us measure "does the model correctly rank the true target
    above a wrong one").
    """
    return [
        InputExample(texts=[r["text"], r["target_title"]])
        for r in rows
        if r["label"] == 1
    ]


def build_eval_examples(eval_rows):
    """
    Builds a rank-based evaluator: for each positive pair, checks whether
    the model scores the TRUE target_title higher than the paired
    negative. This is what gives us a before/after accuracy number worth
    putting in a resume bullet or a PR description.
    """
    anchors, positives, negatives = [], [], []

    positive_by_text = {r["text"]: r["target_title"] for r in eval_rows if r["label"] == 1}
    negative_by_text = {r["text"]: r["target_title"] for r in eval_rows if r["label"] == 0}

    for text, pos_title in positive_by_text.items():
        neg_title = negative_by_text.get(text)
        if neg_title:
            anchors.append(text)
            positives.append(pos_title)
            negatives.append(neg_title)

    return evaluation.TripletEvaluator(
        anchors=anchors, positives=positives, negatives=negatives,
        name="interlinking-eval",
    )


def main():
    train_rows, eval_rows = load_dataset()
    print(f"Loaded {len(train_rows)} training rows, {len(eval_rows)} eval rows.")

    train_examples = to_training_examples(train_rows)
    if not train_examples:
        print("No positive training examples found - check training_data.jsonl.")
        return

    evaluator = build_eval_examples(eval_rows)

    def _score(result):
        """
        Newer sentence-transformers versions have evaluators return a dict
        of metrics (e.g. {"interlinking-eval_cosine_accuracy": 0.83, ...})
        instead of a single float. Pull out the one number we care about
        via the evaluator's own primary_metric name, while still working
        on older versions that just return a plain float.
        """
        if isinstance(result, dict):
            key = getattr(evaluator, "primary_metric", None)
            if key and key in result:
                return result[key]
            # Fall back to the first numeric value if primary_metric isn't
            # present under that exact name for some reason.
            return next(v for v in result.values() if isinstance(v, (int, float)))
        return result

    print(f"\nLoading base model: {BASE_MODEL}")
    model = SentenceTransformer(BASE_MODEL)

    # --- BEFORE fine-tuning: baseline accuracy, for the comparison ----------
    print("\nEvaluating BASE model (before fine-tuning)...")
    base_score = _score(evaluator(model))
    print(f"Base model triplet accuracy: {base_score:.4f}")

    # --- Fine-tune -------------------------------------------------------
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
    train_loss = losses.MultipleNegativesRankingLoss(model)

    print(f"\nFine-tuning for {EPOCHS} epochs on {len(train_examples)} positive pairs...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=EPOCHS,
        warmup_steps=int(len(train_dataloader) * 0.1),
        output_path=OUTPUT_DIR,
        show_progress_bar=True,
    )

    # --- AFTER fine-tuning: same eval set, for the comparison ---------------
    print("\nEvaluating FINE-TUNED model (after fine-tuning)...")
    finetuned_score = _score(evaluator(model))
    print(f"Fine-tuned model triplet accuracy: {finetuned_score:.4f}")

    print(f"\n{'='*60}")
    print(f"RESULT: {base_score:.4f} -> {finetuned_score:.4f} "
          f"({'+' if finetuned_score >= base_score else ''}{(finetuned_score - base_score):.4f})")
    print(f"Fine-tuned model saved to: {OUTPUT_DIR}/")
    print(f"{'='*60}")
    print("\nTo use this model in candidates.py, no code change needed - just set:")
    print(f'    export CANDIDATES_EMBEDDING_MODEL="{Path(OUTPUT_DIR).resolve()}"')
    print("before running the pipeline (candidates.py reads this env var - see its "
          "CANDIDATES_EMBEDDING_MODEL constant). The embedding cache is keyed by "
          "model name too, so switching back to the base model later won't serve "
          "this model's vectors by mistake.")


if __name__ == "__main__":
    main()