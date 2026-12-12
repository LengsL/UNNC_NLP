"""Development-only diagnostics for the frozen RNML experiment protocol."""

import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import Dataset, config as hf_config
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parents[1]
AUDIT = PROJECT / "Analysis" / "RNML_Post_Experiment_Audit.ipynb"
SEED = 42
SEEDS = (42, 123, 456)
C = 10.0
PAIR_LIMIT = 20
BOOTSTRAPS = 4000
PERMUTATION_SEEDS = (1042,)
POOLINGS = ("first", "mean")
FORWARD_BATCH = 64
MAX_LENGTH = 128
_PROBE_FIT_SECONDS = 0.0


def hashes():
    files = [AUDIT, *(PROJECT / "notebooks").glob("*.ipynb")]
    return {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def read_arrow(name, *_):
    """Read existing HF builder shards without requesting cache locks or network."""
    folders = {"PolyAI/banking77": ("PolyAI___banking77", "banking77"),
               "DeepPavlov/clinc150": ("DeepPavlov___clinc150", "clinc150")}
    folder, slug = folders[name]
    splits = ("train", "test") if slug == "banking77" else ("train", "validation", "test")
    result = {}
    for split in splits:
        path, = (Path(hf_config.HF_DATASETS_CACHE) / folder).glob(
            f"default/*/*/{slug}-{split}.arrow")
        result[split] = Dataset.from_file(str(path))
    return result


def audit_tools():
    """Load verified audit code cells and extend the rebuild return with Pool/graph.

    The original split builder alone handles legacy Test integrity. Its Test
    table is never exposed to the diagnostic stages.
    """
    os.environ.setdefault("RNML_PROJECT", str(PROJECT))
    notebook = json.loads(AUDIT.read_text(encoding="utf-8-sig"))
    scope = {}
    for index in (2, 3, 8):
        tree = ast.parse("".join(notebook["cells"][index]["source"]))
        if index == 2:
            rebuild, = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "rebuild"]
            add = ast.parse("return dict(pool=pool, random_graph=random_graph)").body[0]
            assert isinstance(rebuild.body[-1], ast.Return) and isinstance(rebuild.body[-1].value, ast.Call)
            rebuild.body[-1].value.keywords.extend(add.value.keywords)
        if index == 8:
            tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.fix_missing_locations(tree), str(AUDIT), "exec"), scope)
    scope["load_dataset"] = read_arrow
    return scope


def protocol_contexts(audit):
    contexts = {dataset: audit["rebuild"](dataset) for dataset in audit["DESIGN"]}
    for dataset, ctx in contexts.items():
        pool = ctx["pool"].copy().reset_index(drop=True)
        raw = sorted(pool.label.unique())
        pool["true_class_id"] = pool.label.map(dict(zip(raw, range(len(raw)))))
        pool["true_intent"] = np.asarray(ctx["intents"])[pool.true_class_id]
        for frame in (pool, ctx["val"]):
            verify_frame(frame, dataset)
        assert set(pool.source_id).isdisjoint(ctx["val"].source_id)
        assert set(pool.text_sha256).isdisjoint(ctx["val"].text_sha256)
        ctx["pool"] = pool
    return contexts


def verify_frame(frame, dataset):
    import re
    prefix = "banking77_train_" if dataset == "BANKING77" else "clinc_train_"
    if dataset == "CLINC150":
        assert frame.source_id.str.match(r"clinc_(train|validation)_\d+$").all()
    else:
        assert frame.source_id.str.startswith(prefix).all()
    assert frame.source_id.is_unique
    assert frame.text_sha256.tolist() == [
        hashlib.sha256(re.sub(r"\s+", " ", text).strip().casefold().encode()).hexdigest()
        for text in frame.text]
    assert not frame.true_class_id.isna().any()


def load_encoder(device=None):
    import torch
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer, RobertaModel
    config = try_to_load_from_cache("roberta-base", "config.json")
    if not isinstance(config, str):
        raise FileNotFoundError("The harness roberta-base config is absent from the local cache.")
    snapshot = Path(config).parent
    model, info = RobertaModel.from_pretrained(
        snapshot, add_pooling_layer=False, local_files_only=True,
        use_safetensors=True, output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    assert model.config.hidden_size == 768
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    model = model.requires_grad_(False).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    resources = dict(model="roberta-base", revision=snapshot.name, device=device,
                     gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                     torch=torch.__version__, cuda=torch.version.cuda,
                     tokenizer="dynamic right padding, truncation at 128, raw harness text")
    return model, tokenizer, resources


def pool_hidden(hidden, mask):
    return (hidden[:, 0], (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.isfinite(norms).all() and (norms > 0).all()
    return x / norms


def encode(frame, dataset, encoder, scope):
    import torch
    verify_frame(frame, dataset)
    model, tokenizer, info = encoder
    assert not model.training and not any(parameter.requires_grad for parameter in model.parameters())
    assert tokenizer.padding_side == "right"
    device = info["device"]
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    tokenized = tokenizer(frame.text.tolist(), truncation=True, max_length=MAX_LENGTH)
    order = np.argsort([len(row) for row in tokenized["input_ids"]], kind="stable")
    arrays = {name: np.empty((len(frame), 768), dtype=np.float32) for name in POOLINGS}
    batch_size = FORWARD_BATCH
    start_index = 0
    while start_index < len(order):
        idx = order[start_index:start_index + batch_size]
        try:
            batch = tokenizer.pad([{key: rows[i] for key, rows in tokenized.items()} for i in idx],
                                  padding=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
                assert not hidden.requires_grad and hidden.grad_fn is None
                for name, value in zip(POOLINGS, pool_hidden(hidden, batch["attention_mask"])):
                    arrays[name][idx] = value.cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 8:
                raise
            batch_size //= 2
            torch.cuda.empty_cache()
            continue
        start_index += len(idx)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    for array in arrays.values():
        assert array.shape == (len(frame), 768) and np.isfinite(array).all()
        unit(array)
    meta = dict(info, dataset=dataset, scope=scope, samples=len(frame),
                hidden=768, batch_size=batch_size, inference_s=elapsed,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda" else None)
    print(f"{dataset} {scope}: {len(frame)} encoded in {elapsed:.2f}s, device={device}", flush=True)
    return arrays, meta



def diagnostic_split(pool):
    from sklearn.model_selection import StratifiedGroupKFold
    labels = pool.true_class_id.to_numpy()
    groups = pool.text_sha256.to_numpy()
    ids = np.arange(len(pool))
    if len(set(groups)) == len(groups):
        train, held = train_test_split(ids, test_size=.20, random_state=SEED, stratify=labels)
    else:
        train, held = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                           .split(ids, labels, groups))
    train, held = np.sort(train), np.sort(held)
    assert_partition(pool, train, held)
    assert set(labels[train]) == set(labels[held]) == set(labels)
    return train, held


def assert_partition(frame, train, held):
    assert len(train) + len(held) == len(frame)
    for column in ("source_id", "text_sha256"):
        assert set(frame.iloc[train][column]).isdisjoint(frame.iloc[held][column])


def logistic(x, y):
    global _PROBE_FIT_SECONDS
    start = perf_counter()
    model = LogisticRegression(C=C, max_iter=350, tol=1e-4, solver="lbfgs",
                               random_state=SEED)
    with threadpool_limits(limits=6, user_api="blas"):
        model.fit(x, y)
    _PROBE_FIT_SECONDS += perf_counter() - start
    assert model.n_iter_.max() < model.max_iter, "Probe failed its convergence check"
    return model


def lexical(text, labels, held_text):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                                 max_features=12000, token_pattern=r"(?u)\b\w+\b")
    model = logistic(vectorizer.fit_transform(text), labels)
    return model.predict(vectorizer.transform(held_text))


def confusion_oof(discovery):
    from sklearn.model_selection import StratifiedGroupKFold
    truth = discovery.true_class_id.to_numpy()
    text = discovery.text.to_numpy()
    groups = discovery.text_sha256.to_numpy()
    if len(set(groups)) == len(groups):
        folds = StratifiedKFold(3, shuffle=True, random_state=SEED).split(text, truth)
    else:
        folds = StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(text, truth, groups)
    pred = np.full(len(truth), -1)
    fold_ids = np.full(len(truth), -1)
    for k, (fit, eval_) in enumerate(folds):
        assert_partition(discovery, fit, eval_)
        assert (fold_ids[eval_] == -1).all() and set(truth[fit]) == set(truth)
        pred[eval_] = lexical(text[fit], truth[fit], text[eval_])
        fold_ids[eval_] = k
    assert (fold_ids >= 0).all() and (pred >= 0).all()
    return discovery[["source_id", "text_sha256", "true_class_id"]].assign(
        fold=fold_ids, predicted_class_id=pred)


def centroids(x, y):
    labels = np.unique(y)
    return labels, unit(np.stack([x[y == label].mean(axis=0) for label in labels]))


def prep(train, held, mode):
    if mode == "raw":
        return train, unit(held)
    if mode == "l2":
        return unit(train), unit(held)
    assert mode == "centered"
    center = train.mean(0)
    return unit(train - center), unit(held - center)


def score(truth, pred):
    return dict(accuracy=accuracy_score(truth, pred),
                macro_f1=f1_score(truth, pred, average="macro", zero_division=0),
                balanced_acc=balanced_accuracy_score(truth, pred), n=len(truth))


def freq_length(frame, classes):
    values = frame.text.str.split().str.len()
    mean_length = values.groupby(frame.true_class_id).mean().reindex(range(classes)).to_numpy()
    frequency = np.bincount(frame.true_class_id, minlength=classes)
    return frequency, mean_length


def matched_target(source, target, allowed, frequency, length, used):
    candidates = [int(c) for c in np.flatnonzero(allowed) if c not in (source, target)
                  and tuple(sorted((source, c))) not in used]
    if not candidates:
        return None
    def distance(c):
        return (abs(np.log(frequency[c] / frequency[target])) +
                abs(np.log(length[c] / length[target])), c)
    return min(candidates, key=distance)


def select_pool_pairs(oof, frequency, length):
    classes = len(frequency)
    counts = confusion_matrix(oof.true_class_id, oof.predicted_class_id, labels=range(classes))
    np.fill_diagonal(counts, 0)
    directions = sorted(zip(*np.where(counts >= 2)),
                        key=lambda ab: (-counts[ab], -counts[ab[::-1]], *ab))
    chosen, used = [], set()
    for a, b in directions:
        pair = tuple(sorted((a, b)))
        if pair in used:
            continue
        chosen.append((int(a), int(b)))
        used.add(pair)
        if len(chosen) == PAIR_LIMIT:
            break
    rows = []
    for a, b in chosen:
        allowed = (counts[a] + counts[:, a]) == 0
        c = matched_target(a, b, allowed, frequency, length, used)
        rows.append(dict(source=a, target=b, control=c, oof_events=int(counts[a, b]),
                         reverse_events=int(counts[b, a]),
                         frequency_gap=None if c is None else int(frequency[c]-frequency[b]),
                         length_gap=None if c is None else float(length[c]-length[b])))
        if c is not None:
            used.add(tuple(sorted((a, c))))
    return rows, counts


def permuted_labels(y, seed):
    p = np.random.default_rng(seed).permutation(y)
    np.testing.assert_array_equal(np.bincount(p), np.bincount(y))
    return p


def binary_eval(x_train, x_eval, y_train, y_eval, fit, test, a, b):
    tr = np.isin(y_train, (a, b))
    te = np.isin(y_eval, (a, b))
    train, held, train_y, held_y = x_train[tr], x_eval[te], y_train[tr], y_eval[te]
    model = logistic(train, train_y)
    prob = model.predict_proba(held)[:, np.flatnonzero(model.classes_ == b)[0]]
    pred = model.predict(held)
    classes, centers = centroids(train, train_y)
    sims = held @ centers.T
    near = classes[sims.argmax(axis=1)]
    gap = sims[:, 1] - sims[:, 0]
    metrics = dict(score(held_y, pred), roc_auc=roc_auc_score(held_y == b, prob),
                   centroid_ba=balanced_accuracy_score(held_y, near),
                   train_n=len(train_y), held_min=int(min((held_y == a).sum(), (held_y == b).sum())),
                   lr_errors=int((pred != held_y).sum()),
                   centroid_errors=int((near != held_y).sum()),
                   corrected=int(((near != held_y) & (pred == held_y)).sum()),
                   regressed=int(((near == held_y) & (pred != held_y)).sum()))
    metrics["delta_ba"] = metrics["balanced_acc"] - metrics["centroid_ba"]
    outputs = dict(held_idx=test[te], pred=pred, centroid=near, gap=gap,
                   centroid_cosine=float(centers[0] @ centers[1]))
    assert not np.intersect1d(fit[tr], test[te]).size
    return metrics, outputs


def pool_analysis(pool, arrays):
    """Only this Pool argument and matching Pool array rows reach fit operations."""
    start = perf_counter()
    initial_fit_time = _PROBE_FIT_SECONDS
    y = pool.true_class_id.to_numpy()
    classes = np.unique(y)
    fit, held = diagnostic_split(pool)
    train, test = pool.iloc[fit], pool.iloc[held]
    oof = confusion_oof(train)
    freq, length = freq_length(train, len(classes))
    pairs, oof_counts = select_pool_pairs(oof, freq, length)
    assert set(oof.source_id) == set(train.source_id)
    assert set(oof.source_id).isdisjoint(test.source_id)
    # Freeze the immutable discovery output before the first held-out prediction.
    pair_digest = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
    pred_map = {"P0 TF-IDF LR": lexical(train.text, y[fit], test.text)}
    multiclass, local, disagreement, variances = [], [], [], []
    lengths = pool.text.str.split().str.len().to_numpy()
    for pooling, features in arrays.items():
        x_train, x_eval = prep(features[fit], features[held], "centered")
        labels, centers = centroids(x_train, y[fit])
        label_key = f"P{1 if pooling == 'first' else 2} {pooling} LR"
        pred_map[label_key] = logistic(x_train, y[fit]).predict(x_eval)
        pred_map[f"P3 {pooling} centroid"] = labels[(x_eval @ centers.T).argmax(1)]
        for seed in PERMUTATION_SEEDS:
            pred_map[f"P4 {pooling} permuted {seed}"] = logistic(
                x_train, permuted_labels(y[fit], seed)).predict(x_eval)
        for row in pairs:
            a, b, c = (row[k] for k in ("source", "target", "control"))
            for group, target in (("confusion", b), ("control", c)):
                if target is None:
                    continue
                stats, outputs = binary_eval(x_train, x_eval, y[fit], y[held], fit, held, a, target)
                local.append(dict(row, pooling=pooling, group=group,
                                  evaluated_target=target, **stats))
                if group == "confusion":
                    changed = outputs["pred"] != outputs["centroid"]
                    held_rows = outputs["held_idx"]
                    jointly_correct = (outputs["pred"] == outputs["centroid"]) & (outputs["pred"] == y[held_rows])
                    for index in np.flatnonzero(changed):
                        ix = held_rows[index]
                        eligible = np.flatnonzero(jointly_correct & (y[held_rows] == y[ix]))
                        peer = min(eligible, key=lambda j: (abs(lengths[held_rows[j]]-lengths[ix]),
                                                            held_rows[j]), default=None)
                        sign = 1 if y[ix] == max(a, target) else -1
                        disagreement.append(dict(pool_index=int(ix), pooling=pooling,
                            source=a, target=target, probe=int(outputs["pred"][index]),
                            centroid=int(outputs["centroid"][index]),
                            prototype_margin=float(outputs["gap"][index] * sign),
                            centroid_cosine=outputs["centroid_cosine"],
                            matched_correct_index=int(held_rows[peer]) if peer is not None else None,
                            matched_correct_margin=float(outputs["gap"][peer] * sign) if peer is not None else None))
        for mode in ("raw", "l2", "centered"):
            reference, eval_ = prep(features[fit], features[held], mode)
            _, estimates = centroids(reference, y[fit])
            sims = eval_ @ estimates.T
            for label in classes:
                use = y[held] == label
                variances.append(dict(pooling=pooling, mode=mode, intent_id=int(label),
                    n=int(use.sum()), dispersion=float((1-sims[use, label]).mean()),
                    own_hit=float((sims[use].argmax(1) == label).mean())))
    matrices = {}
    for name, pred in pred_map.items():
        multiclass.append(dict(probe=name, **score(y[held], pred)))
        matrices[name] = confusion_matrix(y[held], pred, labels=classes)
    hold_rows = test[["source_id", "text_sha256", "true_class_id"]].copy()
    for name, values in pred_map.items():
        hold_rows[name] = values
    return dict(multiclass=pd.DataFrame(multiclass), matrices=matrices,
                local=pd.DataFrame(local), disagreement=disagreement,
                held_predictions=hold_rows.reset_index(drop=True), oof=oof, counts=oof_counts,
                centroid_pool=pd.DataFrame(variances), pair_digest=pair_digest,
                train=len(train), held=len(test), elapsed_s=perf_counter()-start,
                fit_s=_PROBE_FIT_SECONDS-initial_fit_time)


def stability(truth, preds, hashes_, k):
    support = np.bincount(truth, minlength=k)
    error = preds != truth[:, None]
    all_wrong = error.all(1)
    consistent = all_wrong & (preds == preds[:, [0]]).all(1)
    sources = {}
    per_seed = np.zeros((len(SEEDS), k, k), dtype=int)
    for s, pred in enumerate(preds.T):
        for i in np.flatnonzero(error[:, s]):
            a, b = int(truth[i]), int(pred[i])
            per_seed[s, a, b] += 1
            sources.setdefault((a, b), set()).add(int(i))
    rows = []
    for a, b in zip(*np.where(~np.eye(k, dtype=bool))):
        ix = np.array(sorted(sources.get((a, b), ())), dtype=int)
        counts = per_seed[:, a, b]
        same = ix[consistent[ix] & (preds[ix, 0] == b)]
        rows.append(dict(source=int(a), target=int(b), count_42=counts[0],
                         count_123=counts[1], count_456=counts[2], support=support[a],
                         events=int(counts.sum()), seed_occurrence=int((counts > 0).sum()),
                         rate=counts.mean()/support[a], unique_source_ids=len(ix),
                         independent_texts=len(set(hashes_[ix])),
                         wrong_all_seeds=len(set(hashes_[ix[all_wrong[ix]]])),
                         same_wrong_source_ids=len(same),
                         same_wrong_texts=len(set(hashes_[same])),
                         weak=bool((counts > 0).all()), strong=bool(len(same) >= 2),
                         bidirectional=bool((b, a) in sources)))
    df = pd.DataFrame(rows)
    assert df.events.sum() == error.sum()
    df["status"] = np.select([df.strong, df.weak, df.events > 0],
                             ["Strong stable", "Weak stable only", "Non-stable observed"],
                             default="No observed confusion")
    return df, sources, all_wrong, consistent


def rank_matrix(graph):
    k, size = graph.shape
    ranks = np.zeros((k, k), dtype=int)
    ranks[np.arange(k)[:, None], graph] = np.arange(1, size + 1)
    return ranks


def direction_totals(pairs):
    edges = set(map(tuple, pairs[["source", "target"]].to_numpy()))
    bilateral = sum((b, a) in edges for a, b in edges) // 2
    unilateral = len(edges) - 2 * bilateral
    return dict(directed=len(edges), unordered=bilateral+unilateral,
                unilateral=unilateral, bilateral=bilateral,
                bilateral_share=bilateral/(bilateral+unilateral) if edges else np.nan)


def coverage(frame, ranks, sources, hashes_, consistent):
    def share(num, denom):
        return num / denom if denom else np.nan
    selected = ranks[frame.source, frame.target] > 0
    selected_pairs = set(map(tuple, frame.loc[selected, ["source", "target"]].to_numpy()))
    all_ix = set().union(*sources.values())
    cov_ix = set().union(*(sources[ab] for ab in selected_pairs if ab in sources))
    event_n = frame.events.sum()
    stable_pairs = frame.loc[frame.weak]
    stable_edges = frame.loc[frame.weak & selected]
    stable_total = set().union(*(sources[ab] for ab in zip(stable_pairs.source, stable_pairs.target)))
    stable_covered = set().union(*(sources[ab] for ab in zip(stable_edges.source, stable_edges.target)))
    hash_count = lambda ids: len(set(hashes_[sorted(ids)]))
    return dict(stable_covered=int((frame.weak & selected).sum()), stable_pairs=int(frame.weak.sum()),
                stable_recall=share((frame.weak & selected).sum(), frame.weak.sum()),
                strong_covered=int((frame.strong & selected).sum()), strong_pairs=int(frame.strong.sum()),
                strong_recall=share((frame.strong & selected).sum(), frame.strong.sum()),
                all_pairs_covered=int((selected & (frame.events > 0)).sum()),
                observed_pairs=int((frame.events > 0).sum()),
                text_covered=hash_count(cov_ix), text_total=hash_count(all_ix),
                text_coverage=share(hash_count(cov_ix), hash_count(all_ix)),
                stable_text_covered=hash_count(stable_covered), stable_text_total=hash_count(stable_total),
                stable_text_coverage=share(hash_count(stable_covered), hash_count(stable_total)),
                consistent_text_covered=hash_count(i for i in cov_ix if consistent[i]),
                consistent_text_total=hash_count(np.flatnonzero(consistent)),
                event_covered=int(frame.loc[selected, "events"].sum()), event_total=int(event_n),
                weighted=share(frame.loc[selected, "events"].sum(), event_n),
                graph_edges_no_confusion=int((selected & (frame.events == 0)).sum()))


def validation_confusion(ctx, runs, dataset):
    from scipy.stats import spearmanr
    val = ctx["val"]
    truth = val.true_class_id.to_numpy()
    hashes_ = val.text_sha256.to_numpy()
    preds = np.column_stack([runs[(dataset, "standard_lora", seed)]["pred"] for seed in SEEDS])
    rnml = np.column_stack([runs[(dataset, "student_proposed", seed)]["pred"] for seed in SEEDS])
    k = len(ctx["intents"])
    frame, sources, all_wrong, consistent = stability(truth, preds, hashes_, k)
    rank, rnd_rank = (rank_matrix(ctx[key]) for key in ("graph", "random_graph"))
    frame = frame.assign(rank=rank[frame.source, frame.target], random_rank=rnd_rank[frame.source, frame.target],
                         source_intent=np.asarray(ctx["intents"])[frame.source],
                         target_intent=np.asarray(ctx["intents"])[frame.target])
    cover_rows, ranks = [], []
    directions = [dict(group=group, **direction_totals(frame.loc[keep]))
                  for group, keep in (("observed", frame.events > 0),
                                      ("weak incl strong", frame.weak), ("strong", frame.strong))]
    for name, matrix in (("TF-IDF", rank), ("Matched random", rnd_rank)):
        cover_rows.append(dict(graph=name, **coverage(frame, matrix, sources, hashes_, consistent)))
        rank_values = matrix[frame.source, frame.target]
        directions.append(dict(group=name, **direction_totals(frame.loc[rank_values > 0])))
        for r in range(1, 6):
            group = frame[rank_values == r]
            ranks.append(dict(graph=name, rank=r, edges=len(group), events=int(group.events.sum()),
                              observed=int((group.events > 0).sum()), stable=int(group.weak.sum()),
                              mean_rate=group.rate.mean(),
                              spearman_rank_rate=spearmanr(rank_values[rank_values > 0],
                                                          frame.rate[rank_values > 0]).statistic))
    sensitivity = []
    for threshold in (1, 2, 3):
        for group, membership in (("weak incl strong", frame.weak), ("strong", frame.strong)):
            for name, matrix in (("TF-IDF", rank), ("Matched random", rnd_rank)):
                subset = frame[membership & (frame.independent_texts >= threshold)]
                hits = (matrix[subset.source, subset.target] > 0).sum()
                sensitivity.append(dict(group=group, graph=name, min_texts=threshold,
                                        pairs=len(subset), covered=int(hits),
                                        recall=hits/len(subset) if len(subset) else np.nan))
    top = frame[frame.weak & (frame["rank"] == 0)].sort_values(
        ["same_wrong_texts", "independent_texts", "events", "source", "target"],
        ascending=[False, False, False, True, True])
    matrix = np.zeros((k, k), dtype=int)
    matrix[frame.source, frame.target] = frame.events
    diag = np.bincount(truth, weights=(preds == truth[:, None]).sum(1), minlength=k)
    np.fill_diagonal(matrix, diag)
    return dict(pairs=frame, summary=pd.DataFrame(cover_rows), ranks=pd.DataFrame(ranks),
                missed=top, directions=pd.DataFrame(directions), sensitivity=pd.DataFrame(sensitivity),
                matrix=matrix, sources=sources, preds=preds, rnml=rnml,
                all_wrong=all_wrong, consistent=consistent, rank=rank)


def match_geometry(ctx, confusion):
    pool, pairs = ctx["pool"], confusion["pairs"]
    k = len(ctx["intents"])
    freq, length = freq_length(pool, k)
    counts = confusion["matrix"].copy()
    np.fill_diagonal(counts, 0)
    anchors = pairs.loc[pairs.weak | ((pairs["rank"] > 0) & (pairs.events == 0))].copy()
    anchors["group"] = np.select([anchors.weak & (anchors["rank"] > 0), anchors.weak],
                                 ["G1", "G2"], default="G3")
    used = {tuple(sorted((a, b))) for a, b in zip(anchors.source, anchors.target)}
    matches = []
    for row in anchors.sort_values(["group", "source", "target"]).itertuples():
        a, b = row.source, row.target
        allowed = (counts[a] + counts[:, a] == 0) & (confusion["rank"][a] == 0)
        c = matched_target(a, b, allowed, freq, length, used)
        matches.append(dict(group=row.group, source=a, target=b, control=c,
                            strong=row.strong, frequency_gap=None if c is None else int(freq[c]-freq[b]),
                            length_gap=None if c is None else float(length[c]-length[b])))
        if c is not None:
            used.add(tuple(sorted((a, c))))
    matches = pd.DataFrame(matches)
    controls = matches.dropna(subset=["control"])[["source", "control"]].rename(columns={"control": "target"})
    controls = controls.astype(int).assign(group="G4", strong=False)
    groups = pd.concat([anchors[["source", "target", "group", "strong"]], controls], ignore_index=True)
    return groups, matches


def vertex_contrast(differences, endpoints, classes):
    """Fixed-pair class multiplier bootstrap with equal source-class weighting."""
    values = np.asarray(differences, dtype=float)
    endpoints = np.asarray(endpoints, dtype=int)
    if not len(values):
        return dict(n=0, sources=0, difference=np.nan, dz=np.nan, lo=np.nan, hi=np.nan,
                    bootstrap_p=np.nan)
    sources = np.unique(endpoints[:, 0])
    by_source = np.array([values[endpoints[:, 0] == s].mean() for s in sources])
    point = by_source.mean()
    sd = by_source.std(ddof=1) if len(by_source) > 1 else 0
    result = dict(n=len(values), sources=len(sources), difference=point,
                  dz=point/sd if sd else np.nan, lo=np.nan, hi=np.nan, bootstrap_p=np.nan)
    if len(sources) < 5:
        return result
    weights = np.random.default_rng(SEED).exponential(1, size=(BOOTSTRAPS, classes))
    numerator = np.zeros(BOOTSTRAPS)
    denominator = np.zeros(BOOTSTRAPS)
    for source in sources:
        mask = endpoints[:, 0] == source
        idx = endpoints[mask, 1:]
        # A class participates once in each matched unit even when an endpoint is repeated.
        role_weight = np.ones((BOOTSTRAPS, len(idx)))
        for col in range(idx.shape[1]):
            unique = (idx[:, col] != source)
            if col:
                unique &= (idx[:, :col] != idx[:, [col]]).all(1)
            role_weight[:, unique] *= weights[:, idx[unique, col]]
        mean = (role_weight @ values[mask]) / role_weight.sum(1)
        numerator += weights[:, source] * mean
        denominator += weights[:, source]
    draws = numerator / denominator
    result["lo"], result["hi"] = np.quantile(draws, [.025, .975])
    result["bootstrap_p"] = (1 + (np.abs(draws-point) >= abs(point)).sum()) / (BOOTSTRAPS+1)
    return result


def geometry(ctx, conf, pool_repr, val_repr):
    pool_y = ctx["pool"].true_class_id.to_numpy()
    y = ctx["val"].true_class_id.to_numpy()
    k = len(ctx["intents"])
    groups, matches = match_geometry(ctx, conf)
    stats, matched_effects, disp, margins, sample_scores, pair_stats = [], [], [], [], {}, []
    for pooling in POOLINGS:
        for mode in ("raw", "l2", "centered"):
            train, valid = prep(pool_repr[pooling], val_repr[pooling], mode)
            labels, centers = centroids(train, pool_y)
            assert np.array_equal(labels, np.arange(k))
            similarities = centers @ centers.T
            sims = valid @ centers.T
            sample_scores[pooling, mode] = (sims, similarities)
            normalized_train = unit(train)
            sums = np.stack([normalized_train[pool_y == a].sum(0) for a in labels])
            ns = np.bincount(pool_y)
            means = sums / ns[:, None]
            for a in labels:
                keep = y == a
                within = (sums[a] @ sums[a] - ns[a]) / (ns[a] * (ns[a]-1))
                disp.append(dict(pooling=pooling, mode=mode, class_id=a,
                                 within_pairwise=within, dispersion=(1-sims[keep, a]).mean(),
                                 own_hit=(sims[keep].argmax(1) == a).mean(), validation_n=int(keep.sum())))
            for row in groups.itertuples():
                a, b = row.source, row.target
                src, tgt = y == a, y == b
                source_margin = sims[src, a] - sims[src, b]
                target_margin = sims[tgt, b] - sims[tgt, a]
                # Stable selection is directional. Balanced centroid accuracy scores both sides.
                ba = ((source_margin > 0).mean() + (target_margin > 0).mean()) / 2
                pair_stats.append(dict(pooling=pooling, mode=mode, group=row.group, strong=row.strong,
                                       source=a, target=b, centroid=float(similarities[a, b]),
                                       between_pairwise=float(means[a] @ means[b]), centroid_ba=ba,
                                       source_margin=source_margin.mean()))
                for idx, value in zip(np.flatnonzero(src), source_margin):
                    margins.append((pooling, mode, row.group, bool(row.strong), int(idx), float(value)))
            for group, subgroup in matches.groupby("group", sort=True):
                slices = {"all": subgroup}
                if group in ("G1", "G2"):
                    slices.update(strong=subgroup[subgroup.strong], weak_only=subgroup[~subgroup.strong])
                for stability_name, sub in slices.items():
                    valid_matches = sub.dropna(subset=["control"]).copy()
                    valid_matches["pair_low"] = valid_matches[["source", "target"]].min(axis=1)
                    valid_matches["pair_high"] = valid_matches[["source", "target"]].max(axis=1)
                    uvw = valid_matches.drop_duplicates(["pair_low", "pair_high"])[
                        ["source", "target", "control"]].to_numpy(dtype=int)
                    source, target, control = uvw.T
                    values = similarities[source, target] - similarities[source, control]
                    result = vertex_contrast(values, uvw, k)
                    matched_effects.append(dict(pooling=pooling, mode=mode, group=group,
                        stability=stability_name, directed_total=len(sub), directed_matched=len(valid_matches),
                        **result))
    margin_rows = pd.DataFrame(margins, columns=["pooling", "mode", "group", "strong", "row", "margin"])
    pair_rows = pd.DataFrame(pair_stats)
    for (pooling, mode, group), rows in pair_rows.groupby(["pooling", "mode", "group"]):
        strata = {"all": rows}
        if group in ("G1", "G2"):
            strata.update(strong=rows[rows.strong], weak_only=rows[~rows.strong])
        for name, part in strata.items():
            directed_n = len(part)
            part = part.assign(low=part[["source","target"]].min(axis=1),
                               high=part[["source","target"]].max(axis=1)).drop_duplicates(["low","high"])
            if name == "all":
                mm = margin_rows.query("pooling == @pooling and mode == @mode and group == @group")
            else:
                is_strong = name == "strong"
                mm = margin_rows.query("pooling == @pooling and mode == @mode and group == @group and strong == @is_strong")
            mv = mm.groupby("row").margin.mean()
            col = part.centroid
            stats.append(dict(pooling=pooling, mode=mode, group=group, stability=name,
                directed_n=directed_n, unique_pairs=len(part), centroid_avg=col.mean(),
                centroid_median=col.median(), centroid_sd=col.std(),
                centroid_iqr=col.quantile(.75)-col.quantile(.25),
                between_pairwise=part.between_pairwise.mean(), centroid_ba=part.centroid_ba.mean(),
                margin_avg=mv.mean(), margin_median=mv.median(), margin_n=len(mv)))
    return dict(groups=groups, matches=matches, summary=pd.DataFrame(stats),
                effects=pd.DataFrame(matched_effects), dispersion=pd.DataFrame(disp),
                margins=margin_rows, scores=sample_scores, pair_stats=pair_rows)


def summarize_local(result, intents, confusion):
    table = result["local"]
    rows = []
    for name, group in table.groupby("pooling", sort=False):
        selected = group[group.group == "confusion"]
        control = group[group.group == "control"]
        endpoints = selected[["source", "target"]].to_numpy()
        gap = vertex_contrast(selected.delta_ba, endpoints, len(intents))
        paired = selected.merge(control, on=["source", "target"], suffixes=("_case", "_control"))
        control_endpoints = paired[["source", "target", "evaluated_target_control"]].to_numpy()
        contrast = vertex_contrast(paired.balanced_acc_case-paired.balanced_acc_control,
                                   control_endpoints, len(intents))
        rows.append(dict(pooling=name, pairs=len(selected), controls=len(control),
                         ba=selected.balanced_acc.mean(), macro_f1=selected.macro_f1.mean(),
                         control_ba=control.balanced_acc.mean(), auc=selected.roc_auc.mean(),
                         control_auc=control.roc_auc.mean(), centroid_ba=selected.centroid_ba.mean(),
                         delta_ba=selected.delta_ba.mean(), source_delta=gap["difference"],
                         delta_lo=gap["lo"], delta_hi=gap["hi"],
                         matched_source_delta=contrast["difference"],
                         matched_lo=contrast["lo"], matched_hi=contrast["hi"],
                         held_pair_n_min=selected.n.min(), held_pair_n_max=selected.n.max(),
                         min_per_side=selected.held_min.min(),
                         low_support_pairs=int((selected.held_min < 10).sum()),
                         corrected=int(selected.corrected.sum()), regressed=int(selected.regressed.sum())))
    left = set(map(tuple, table.loc[table.group == "confusion", ["source", "target"]].to_numpy()))
    val = confusion["pairs"]
    weak = set(map(tuple, val.loc[val.weak, ["source", "target"]].to_numpy()))
    observed = set(map(tuple, val.loc[val.events > 0, ["source", "target"]].to_numpy()))
    left_u, weak_u = ({tuple(sorted(ab)) for ab in v} for v in (left, weak))
    overlap = dict(pool_pairs=len(left), val_stable=len(weak), directed_stable_overlap=len(left & weak),
                   directed_observed_overlap=len(left & observed), undirected_stable_overlap=len(left_u & weak_u),
                   directed_jaccard=len(left & weak)/len(left | weak),
                   undirected_jaccard=len(left_u & weak_u)/len(left_u | weak_u))
    return pd.DataFrame(rows), overlap


def margin_error_association(ctx, conf, geom):
    truth = ctx["val"].true_class_id.to_numpy()
    always_correct = (conf["preds"] == truth[:, None]).all(1)
    idx = np.flatnonzero(conf["consistent"])
    rivals = conf["preds"][idx, 0]
    rows = []
    for pooling in POOLINGS:
        sims, _ = geom["scores"][pooling, "l2"]
        values, endpoints, error_margins, correct_margins = [], [], [], []
        for a, b in sorted(set(zip(truth[idx], rivals))):
            err = idx[(truth[idx] == a) & (rivals == b)]
            correct = np.flatnonzero(always_correct & (truth == a))
            if len(correct):
                err_margin = (sims[err, a] - sims[err, b]).mean()
                correct_margin = (sims[correct, a] - sims[correct, b]).mean()
                values.append(err_margin-correct_margin)
                endpoints.append((a, b))
                error_margins.append(err_margin)
                correct_margins.append(correct_margin)
        rows.append(dict(pooling=pooling, error_margin=np.mean(error_margins),
                         correct_margin=np.mean(correct_margins),
                         **vertex_contrast(values, endpoints, len(ctx["intents"]))))
    return pd.DataFrame(rows)


REVIEW_GROUPS = ("Stable confusion", "Stable graph hit", "Stable graph miss",
                 "High centroid similarity without observed confusion", "RNML correction",
                 "RNML regression", "LoRA seed disagreement", "Centroid vs local probe",
                 "Matched correct sample")


def review_candidates(dataset, ctx, conf, geom, probing):
    val, pool, intents = ctx["val"], ctx["pool"], ctx["intents"]
    y = val.true_class_id.to_numpy()
    lora, rnml = conf["preds"], conf["rnml"]
    sims, cosine = geom["scores"]["first", "l2"]
    pair_rows = conf["pairs"].set_index(["source", "target"])
    correct = np.flatnonzero((lora == y[:, None]).all(1))
    rng = np.random.default_rng(SEED)
    records = {}

    def add(frame, i, scope, groups, rival, reported):
        row = frame.iloc[i]
        a = int(row.true_class_id)
        key = row.source_id
        if key not in records:
            records[key] = dict(dataset=dataset, source_id=key, split=scope,
                original_text=row.text, true_intent=row.true_intent, text_sha256=row.text_sha256,
                lora_by_seed=dict(zip(map(str, SEEDS), [intents[j] for j in lora[i]])) if scope == "Validation" else None,
                rnml_by_seed=dict(zip(map(str, SEEDS), [intents[j] for j in rnml[i]])) if scope == "Validation" else None,
                groups=[], evidence=[], student_error_category=None, student_reasoning=None,
                student_confidence=None)
        entry = records[key]
        entry["groups"] = sorted(set(entry["groups"]).union(groups))
        evidence = dict(direction=f"{intents[a]} -> {intents[rival]}", **reported)
        if evidence not in entry["evidence"]:
            entry["evidence"].append(evidence)

    def add_val(i, b, groups):
        a = y[i]
        if a == b:
            return
        row = pair_rows.loc[(a, b)]
        peer = correct[y[correct] == a]
        peer_id = None
        if len(peer):
            chosen = min(peer, key=lambda j: (abs(len(val.iloc[j].text.split())-len(val.iloc[i].text.split())),
                                              val.iloc[j].source_id))
            peer_id = val.iloc[chosen].source_id
            add(val, chosen, "Validation", [REVIEW_GROUPS[-1]], b,
                dict(independent_error_texts=int(row.independent_texts), rank=int(conf["rank"][a, b]),
                     first_centroid_cosine=float(cosine[a,b]),
                     first_prototype_margin=float(sims[chosen,a]-sims[chosen,b])))
        add(val, i, "Validation", groups, b,
            dict(independent_error_texts=int(row.independent_texts), rank=int(conf["rank"][a, b]),
                 first_centroid_cosine=float(cosine[a,b]), first_prototype_margin=float(sims[i,a]-sims[i,b]),
                 matched_correct_id=peer_id, sample_same_wrong_all_seeds=bool(conf["consistent"][i])))

    for (a, b), indices in conf["sources"].items():
        if pair_rows.loc[(a, b), "weak"]:
            for i in sorted(indices):
                add_val(i, b, [REVIEW_GROUPS[0], REVIEW_GROUPS[1 if conf["rank"][a,b] else 2]])
    for i, a in enumerate(y):
        for j, b in enumerate(lora[i]):
            r = rnml[i, j]
            if b != a and r == a:
                add_val(i, b, [REVIEW_GROUPS[4]])
            if b == a and r != a:
                add_val(i, r, [REVIEW_GROUPS[5]])
            if b != a and len(set(lora[i])) > 1:
                add_val(i, b, [REVIEW_GROUPS[6]])
    contrast = geom["groups"].query("group == 'G3'").copy()
    contrast["cos"] = cosine[contrast.source, contrast.target]
    for pair in contrast.sort_values(["cos", "source", "target"], ascending=[False, True, True]).head(10).itertuples():
        options = correct[y[correct] == pair.source]
        if len(options):
            add_val(int(rng.choice(options)), pair.target, [REVIEW_GROUPS[3]])
    oof = probing["oof"]
    for row in probing["disagreement"]:
        i, a, b = (row[col] for col in ("pool_index", "source", "target"))
        actual = int(pool.iloc[i].true_class_id)
        rival = b if a == actual else a
        matched = row["matched_correct_index"]
        correct_id = pool.iloc[matched].source_id if matched is not None else None
        add(pool, i, "Pool held-out", [REVIEW_GROUPS[7]], rival,
            dict(rank=int(conf["rank"][actual, rival]),
                 oof_errors=int(probing["counts"][actual, rival]), oof_discovery_n=len(oof),
                 pool_centered_prototype_margin=row["prototype_margin"], pooling=row["pooling"],
                 pool_centered_centroid_cosine=row["centroid_cosine"],
                 probe_prediction=intents[row["probe"]], centroid_prediction=intents[row["centroid"]],
                 matched_correct_id=correct_id))
        if matched is not None:
            add(pool, matched, "Pool held-out", [REVIEW_GROUPS[-1]], rival,
                dict(rank=int(conf["rank"][actual, rival]), pooling=row["pooling"],
                     pool_centered_prototype_margin=row["matched_correct_margin"],
                     pool_centered_centroid_cosine=row["centroid_cosine"],
                     probe_prediction=intents[actual], centroid_prediction=intents[actual]))
    return list(records.values())


def review_sample(all_candidates, size=40):
    rng = np.random.default_rng(SEED)
    pools = {}
    datasets = sorted({row["dataset"] for row in all_candidates})
    for group in REVIEW_GROUPS:
        for dataset in datasets:
            candidates = [row for row in all_candidates if row["dataset"] == dataset and group in row["groups"]]
            pools[dataset, group] = list(rng.permutation(np.arange(len(candidates))))
            pools[dataset, group] = [candidates[i] for i in pools[dataset, group]]
    selected, seen, quota = [], set(), Counter()
    while len(selected) < size:
        initial = len(selected)
        for (dataset, group), options in pools.items():
            if len(selected) == size:
                break
            while options:
                row = options.pop()
                key = (dataset, row["source_id"])
                if key not in seen:
                    seen.add(key)
                    selected.append(dict(row, sampling_group=group))
                    quota[dataset, group] += 1
                    break
        if len(selected) == initial:
            break
    audit = [dict(dataset=d, group=g, available=sum(r["dataset"] == d and g in r["groups"]
                        for r in all_candidates), selected=quota[d,g]) for d,g in pools]
    return pd.DataFrame(selected), pd.DataFrame(audit)


def plot_confusion(conf, intents, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    ranks = conf["ranks"].pivot(index="rank", columns="graph", values="events")
    ranks[["TF-IDF", "Matched random"]].plot.bar(ax=axes[0], color=["#145d75","#b4663c"], rot=0)
    axes[0].set(ylabel="Error events across three seeds", xlabel="Neighbor rank")
    offdiag = conf["matrix"].copy()
    np.fill_diagonal(offdiag, 0)
    top = np.argsort(-(offdiag.sum(1)+offdiag.sum(0)), kind="stable")[:12]
    im = axes[1].imshow(offdiag[np.ix_(top,top)], cmap="Blues", interpolation="none")
    axes[1].set(xticks=range(len(top)), yticks=range(len(top)), xlabel="Predicted class", ylabel="True class")
    axes[1].set_xticklabels(np.asarray(intents)[top], rotation=70, ha="right", fontsize=7)
    axes[1].set_yticklabels(np.asarray(intents)[top], fontsize=7)
    fig.colorbar(im, ax=axes[1], label="Error events")
    fig.suptitle(f"{title} | Standard LoRA Validation confusion")
    return fig


def plot_geometry(geom, dataset, ctx, conf):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.7), layout="constrained")
    groups = ("G1","G2","G3","G4")
    palette = ["#145d75","#3b8399","#b4663c","#d7ac70"]
    for ax, pooling in zip(axes[0,:2], POOLINGS):
        pairs = geom["pair_stats"].query("pooling == @pooling and mode == 'l2'").copy()
        pairs["a"] = pairs[["source","target"]].min(1)
        pairs["b"] = pairs[["source","target"]].max(1)
        pairs = pairs.drop_duplicates(["group","a","b"])
        ax.boxplot([pairs[pairs.group==g].centroid for g in groups], tick_labels=groups, showfliers=False)
        ax.set(title=f"{pooling.title()} token pooling" if pooling=="first" else "Mask-aware mean pooling",
               ylabel="Centroid cosine")
    for pooling,color in zip(POOLINGS,palette):
        dis = geom["dispersion"].query("pooling == @pooling and mode == 'l2'")
        axes[0,2].hist(dis.dispersion, bins=15, alpha=.6, color=color, label=pooling)
    axes[0,2].set(xlabel="Held-out within-class dispersion", ylabel="Classes")
    axes[0,2].legend()
    mm = geom["margins"].query("pooling == 'first' and mode == 'l2'").groupby(["group","row"]).margin.mean()
    for g,color in zip(groups,palette):
        axes[1,0].hist(mm.loc[g], bins=25, density=True, histtype="step", color=color, label=g)
    axes[1,0].axvline(0, color="gray", linewidth=1)
    axes[1,0].set(xlabel="First-token relative prototype margin", ylabel="Density")
    axes[1,0].legend()
    effects = geom["effects"].query("mode == 'l2' and stability == 'all'")
    for p, pooling in enumerate(POOLINGS):
        sub = effects[effects.pooling == pooling]
        x = np.arange(len(sub))+(p-.5)*.24
        axes[1,1].errorbar(x, sub.difference, yerr=[(sub.difference-sub.lo).clip(lower=0),
                           (sub.hi-sub.difference).clip(lower=0)], fmt="o", label=pooling)
        axes[1,1].set_xticks(np.arange(len(sub)), sub.group)
    axes[1,1].axhline(0,color="gray",linewidth=1)
    axes[1,1].set(ylabel="Matched cosine difference vs G4")
    axes[1,1].legend()
    strongest = conf["missed"].iloc[0] if len(conf["missed"]) else conf["pairs"].sort_values("events").iloc[-1]
    a, b = int(strongest.source), int(strongest.target)
    truth = ctx["val"].true_class_id.to_numpy()
    sim, _ = geom["scores"]["first", "l2"]
    for j, color in zip((a,b),palette):
        idx = truth == j
        axes[1,2].scatter(sim[idx,a], sim[idx,b], s=14, alpha=.7, color=color)
    limits = axes[1,2].get_xlim()
    axes[1,2].plot(limits,limits,color="gray",linewidth=1)
    axes[1,2].set(xlabel=f"Cosine to {ctx['intents'][a]}", ylabel=f"Cosine to {ctx['intents'][b]}",
                  title="Highest-supported missed pair")
    fig.suptitle(f"{dataset} | frozen RoBERTa and Pool centroids")
    return fig


def self_checks(audit):
    import torch
    checks = []
    truth = np.array([0,0,0,1,1,2])
    pred = np.array([[1,1,1],[1,1,1],[1,2,0],[0,1,1],[1,1,1],[2,2,2]])
    text_hash = np.array(["a","b","a","d","e","f"])
    rows, sources, wrong, consistent = stability(truth, pred, text_hash, 3)
    ab = rows.query("source == 0 and target == 1").iloc[0]
    assert ab.weak and ab.strong and ab.same_wrong_source_ids == 2
    assert ab.unique_source_ids == 3 and ab.independent_texts == 2 and ab.events == 7
    assert wrong.sum() == consistent.sum() == 2
    checks += ["04 stable counts", "05 independent text support"]
    graph = rank_matrix(np.array([[1],[2],[0]]))
    cov = coverage(rows, graph, sources, text_hash, consistent)
    assert cov["stable_recall"] == 1 and cov["event_covered"] == 7 and cov["event_total"] == 9
    assert cov["weighted"] == 7/9
    assert direction_totals(rows[rows.events > 0]) == dict(
        directed=3, unordered=2, unilateral=1, bilateral=1, bilateral_share=.5)
    checks += ["06 recall denominators", "07 directed and undirected counts"]
    hidden = torch.tensor([[[1., 2.], [3.,4.], [100.,100.]]])
    first, mean = pool_hidden(hidden, torch.tensor([[1,1,0]]))
    torch.testing.assert_close(first, torch.tensor([[1.,2.]]))
    torch.testing.assert_close(mean, torch.tensor([[2.,3.]]))
    np.testing.assert_allclose(unit(np.array([[3.,4.],[1.,0.]])), [[.6,.8],[1.,0.]])
    checks += ["09 padding mask", "10 L2 normalization"]
    x = np.array([[-2.,0.],[-3.,1.],[2.,0.],[3.,-1.]])
    y = np.array([0,0,1,1])
    train = np.array([0,2])
    held = np.array([1,3])
    ref, ev = prep(x[train], x[held], "centered")
    _, centers = centroids(ref, y[train])
    np.testing.assert_allclose(centers, [[-1.,0.],[1.,0.]])
    assert (logistic(ref, y[train]).predict(ev) == y[held]).all()
    assert set(train).isdisjoint(held)
    checks += ["11 training-only centroids", "15 synthetic probe"]
    p = permuted_labels(np.repeat(np.arange(3), 30), SEED)
    assert not np.array_equal(p, np.repeat(np.arange(3),30))
    checks += ["16 permutation frequencies"]
    ep = np.column_stack([np.arange(8), np.arange(1,9)])
    test = vertex_contrast(np.full(8, .125), ep, 9)
    np.testing.assert_allclose([test["difference"], test["lo"], test["hi"]], [.125]*3)
    first_boot = vertex_contrast(np.arange(8)/10, ep, 9)
    assert first_boot == vertex_contrast(np.arange(8)/10, ep, 9)
    assert first_boot["lo"] < first_boot["difference"] < first_boot["hi"]
    checks += ["17 class-dependent contrast and bootstrap"]
    dataset, variant, seed = key = sorted(audit["EXPECTED_KEYS"])[0]
    payload = dict(metadata=dict(dataset=dataset, configuration=dict(variant=variant, train_seed=seed)))
    entry = ("synthetic", payload)
    index = audit["matrix_index"]
    assert index([entry, entry], lambda k,_: k, {key})["completed_keys"] == {key}
    conflict = index([entry, ("altered", dict(payload, altered=True))], lambda k,_: k, {key})
    assert conflict["conflicting_keys"] == conflict["missing_keys"] == {key}
    checks += ["02 duplicate and conflict handling"]
    return checks


def validate_saved_records(audit, contexts):
    result = audit["audit_saved"](contexts)
    totals, status = audit["audit_totals"](result)
    published = sum(map(len, result["appearances"].values()))
    print(f"Historical evidence: {status}, {published} MIME appearances; "
          f"missing={len(result['missing_keys'])}, conflicts={len(result['conflicting_keys'])}")
    if result["issues"]:
        print(pd.DataFrame(result["issues"]).to_string(index=False))
    assert status == "COMPLETE" and totals.predictions.tolist() == [18000, 54000, 72000]
    formal = pd.DataFrame([dict(dataset=ds, method=audit["METHODS"][method], seed=seed,
                                accuracy=v["accuracy"], macro_f1=v["macro_f1"])
                           for (ds, method, seed), v in result["runs"].items()])
    return result["runs"], totals, formal


def mechanism_gate(dataset, conf, geom, local, geometry_error, multiclass, formal):
    g = conf["summary"].iloc[0]
    rnd = conf["summary"].iloc[1]
    probes = multiclass.set_index("probe")
    lexical_f1 = probes.loc["P0 TF-IDF LR", "macro_f1"]
    first_f1 = probes.loc["P1 first LR", "macro_f1"]
    mean_f1 = probes.loc["P2 mean LR", "macro_f1"]
    rnml_f1 = formal.query("dataset == @dataset and method == 'RNML'").macro_f1.mean()
    lora_f1 = formal.query("dataset == @dataset and method == 'LoRA'").macro_f1.mean()
    first_local = local.query("pooling == 'first'").iloc[0]
    mean_local = local.query("pooling == 'mean'").iloc[0]
    error = geometry_error.query("pooling == 'first'").iloc[0]
    disp = geom["dispersion"].query("mode == 'l2'").groupby("pooling").dispersion.mean()
    quantitative = [
        ("Original neighbor proxy is incomplete", "PARTIALLY SUPPORTED",
         f"TF-IDF {g.stable_covered}/{g.stable_pairs}, matched random {rnd.stable_covered}/{rnd.stable_pairs}; "
         f"all-error event recall {g.weighted:.3f} vs {rnd.weighted:.3f}.",
         "Coverage is measured for the three historical Standard LoRA seeds."),
        ("Insufficient within-class compactness in RNML", "INCONCLUSIVE",
         f"L2 centroid dispersion first/mean {disp['first']:.4f}/{disp['mean']:.4f}; first-token error-minus-correct "
         f"margin {error.difference:+.4f} [{error.lo:+.4f}, {error.hi:+.4f}].",
         "Frozen geometry has no trained RNML states and compactness has no external threshold."),
        ("Global centroid distance can miss local discrimination", "PARTIALLY SUPPORTED",
         f"Local balanced-accuracy LR minus centroid first/mean {first_local.delta_ba:+.3f}/{mean_local.delta_ba:+.3f}.",
         "Limited to selected Pool OOF pairs and the fixed linear/centroid readouts."),
        ("Limited extractable information in frozen features", "NOT SUPPORTED",
         f"Held-out macro-F1 TF-IDF/first/mean {lexical_f1:.3f}/{first_f1:.3f}/{mean_f1:.3f}.",
         "Probes measure decoding on this split; finer individual intents could remain difficult."),
        ("Semantic ambiguity or suspected annotation noise", "NOT TESTED",
         f"{int(g.consistent_text_total)} all-seed consistent error texts.",
         "Student semantic review is pending. Repeated errors have multiple possible causes."),
    ]
    directions = [
        ("A Task-driven Confusion Margin",
         f"{int(g.stable_pairs - g.stable_covered)}/{g.stable_pairs} stable directions missed.",
         f"TF-IDF still covers {g.weighted:.1%} of all error events; OOF and LoRA use different classifiers.",
         "Extra OOF graph, matched graph baseline and equal-budget training; medium to high.",
         "Conditional on student design; Pool-only graph discovery and matched training."),
        ("B Selective Prototype Regularisation",
         f"First-token error-minus-correct relative margin {error.difference:+.4f}.",
         f"Dispersion varies with pooling ({disp['first']:.4f}/{disp['mean']:.4f}); class multimodality and RNML geometry remain unmeasured.",
         "Need trained-representation or within-Pool multimodality evidence and a matched ablation; medium to high.",
         "Conditional; prototypes, typicality and preprocessing fitted in Pool."),
        ("C Confusion-pair Contrastive Learning",
         f"First/mean local LR advantage {first_local.delta_ba:+.1%}/{mean_local.delta_ba:+.1%}.",
         "Linear separability leaves a contrastive-training benefit uncertain; mechanism overlaps published intent approaches.",
         "Need sampled pair and ordinary SupCon controls with matched budget; high.",
         "Conditional; confusion pairs and positive/negative selections restricted to Pool."),
        ("D Task-adaptive Representation Learning",
         "Nearest-centroid readouts can lag the trained linear readouts.",
         f"Frozen mean LR already reaches {mean_f1:.1%} macro-F1; room for gain varies by dataset and intent.",
         "Need matched frozen/adapted encoder study and transfer ablations; highest.",
         "Conditional; adaptation data and selection must follow the frozen protocol."),
        ("E Keep RNML v1",
         f"Historical three-seed RNML minus LoRA macro-F1 {100*(rnml_f1-lora_f1):+.3f} pp.",
         f"{int(g.stable_pairs-g.stable_covered)} stable directions remain outside the graph.",
         "Student review and interpretation of current evidence; zero additional training.",
         "Compatible with this Decision Gate. Keep Validation observations exploratory."),
    ]
    return (pd.DataFrame(quantitative, columns=["hypothesis","status","measured","limit"]),
            pd.DataFrame(directions, columns=["direction","support","counterevidence_and_uncertainty",
                                               "preconditions_and_budget","compatibility_and_isolation"]))

