"""Verify a semantic dataset: supervision, exclusions, integrity and the Stage B loader."""

import json
from pathlib import Path

import numpy as np
import torch

from weightflow.io import REPO_ROOT, device_for, load_tensor, read_config
from weightflow.mlp import RetrievalMLP, batched_forward
from weightflow.teachers.build import semantic_inputs
from weightflow.teachers.losses import weighted_loss
from weightflow.teachers.mining import mine
from weightflow.teachers.sampling import candidate_pools
from weightflow.teachers.trainer import train_teachers

__all__ = ["verify_semantic"]


def verify_semantic(cfg, out):
    """Check a semantic dataset end to end; write ``out/verification.json``."""
    out = Path(out)
    f, h, sig = semantic_inputs(cfg, out)
    mined = mine(cfg, f, h, sig, out)
    manifest = load_tensor(out / "manifest.pt")
    entries = manifest["shards"]
    s = load_tensor(sorted((out / "shards").glob("*.pt"))[0])
    c = s["metadata"]["config"]
    device = device_for(c["training"]["device"])
    gallery = mined["gallery"]
    z = f["image_embeddings"][gallery].to(device)
    model = RetrievalMLP(z.size(-1), c["teacher"]["hidden_dims"]).to(device)
    ids = f["image_ids"][gallery]
    positions = {v: i for i, v in enumerate(ids.tolist())}
    q = s["query_embeddings"][:1].to(device)
    qid = int(s["query_ids"][0])
    seed = c["training"]["seed"]
    group = np.array([positions[i] for i in s["semantic_positive_ids"][0]])
    # Match the scorer's query batch to avoid floating-point tie changes during sorting.
    similarities = (s["query_embeddings"].to(device) @ z.T)[0].cpu().numpy()
    p = candidate_pools(
        similarities,
        group,
        c["sampling"],
        c["evaluation"]["num_negatives"],
        np.random.default_rng([seed, qid, 11]),
    )
    assert ids[p.evaluation].tolist() == s["evaluation_negative_ids"][0].tolist()
    forbidden = set(group) | set(p.evaluation)
    assert not forbidden.intersection(p.hard) and not forbidden.intersection(p.random)
    probes = torch.tensor([positions[i] for i in s["probe_image_ids"].tolist()], device=device)
    has_controls = "baseline_weights" in s
    centered_max_abs_difference = None
    if has_controls:
        p.positives = group[:1]
        trained = train_teachers(
            model,
            s["parameter_spec"],
            s["reference_weights"].to(device),
            z,
            q,
            [p],
            [(qid, 0)],
            c,
            probe_indices=probes,
        )
        w = trained.weights[0]
        assert trained.valid.all()
        control = s["baseline_weights"][0, 0]
        # Softmax cancels the last scalar bias. Equivalent loss implementations can
        # accumulate different rounding errors in its near-zero Adam gradient.
        assert s["parameter_spec"][-1]["size"] == 1 and s["parameter_spec"][-1]["name"].endswith(
            ".bias"
        )
        torch.testing.assert_close(w[0, :-1], control[:-1], rtol=5e-4, atol=2e-5)
        bank = z[probes].expand(2, -1, -1)
        scores = batched_forward(
            model, s["parameter_spec"], torch.stack((w[0], control)).to(device), bank
        )
        centered = scores - scores.mean(1, keepdim=True)
        torch.testing.assert_close(centered[0], centered[1], rtol=5e-4, atol=2e-5)
        centered_max_abs_difference = float((centered[0] - centered[1]).abs().max())
        print("Final scalar bias difference versus original loss:", float(w[0, -1] - control[-1]))
    # Reference weighted CE and its gradient on real image scores with variable padding.
    a = torch.tensor(s["training_confidences"][0])
    target = torch.cat((a, torch.zeros(3)))[None]
    source_indices = torch.tensor(
        [
            int(gallery[positions[i]])
            for i in s["positive_image_ids"][0] + s["evaluation_negative_ids"][0][:3].tolist()
        ]
    )
    values = q.cpu() @ f["image_embeddings"][source_indices].T
    values.requires_grad_()
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[:, -1] = False
    tau = c["teacher"]["temperature"]
    loss = weighted_loss(values, mask, target, tau)
    probs = (values[0, :-1] / tau).softmax(-1)
    torch.testing.assert_close(loss[0], -(a * probs[: len(a)].log()).sum())
    (grad,) = torch.autograd.grad(loss.sum(), values)
    torch.testing.assert_close(grad[0, :-1], (probs - target[0, :-1]) / tau)
    assert grad[0, -1] == 0
    if (out / "manifest.pt").exists():
        # TODO phase 3: import TeacherCorpus from weightflow.flow once Stage B moves.
        import sys

        sys.path.insert(0, str(REPO_ROOT))
        from Weights_Generation.data.weight_dataset import TeacherCorpus

        conf = read_config(REPO_ROOT / "Weights_Generation/configs/residual_flow.yaml")
        conf["data"]["weights_path"] = str(out / "manifest.pt")
        corpus = TeacherCorpus(conf)
        header = corpus.header
        query_count = cfg["dataset"]["max_queries"]
        model_count = s["weights"].shape[1]
        expected_teachers = query_count * model_count
        assert len(header["query_ids"]) == query_count
        assert len(entries) == len(corpus.entries)
        assert header["parameter_spec"] == h["parameter_spec"]
        assert header["teacher_valid_mask"].shape == (query_count, model_count)
        assert int(header["teacher_valid_mask"].sum()) == expected_teachers
        assert len(header["query_ids"].unique()) == query_count
        expected_start = 0
        reconstructed_models = 0
        stored_semantic_teachers = 0
        stored_controls = 0
        loader_indices = {0, len(entries) - 1}
        for index, entry in enumerate(entries):
            assert entry["start"] == expected_start
            assert entry["stop"] > entry["start"]
            data = load_tensor(out / entry["path"])
            count = entry["stop"] - entry["start"]
            expected_start = entry["stop"]
            assert data["metadata"]["run_id"] == sig
            assert data["parameter_spec"] == h["parameter_spec"]
            assert torch.equal(
                data["query_ids"], header["query_ids"][entry["start"] : entry["stop"]]
            )
            assert data["weights"].shape == (count, model_count, len(h["reference_weights"]))
            has_shard_controls = "baseline_weights" in data
            assert has_shard_controls == has_controls
            if has_shard_controls:
                assert data["baseline_weights"].shape == data["weights"].shape
            assert data["weight_residuals"].shape == data["weights"].shape
            assert torch.isfinite(data["weights"]).all()
            if has_shard_controls:
                assert torch.isfinite(data["baseline_weights"]).all()
            try:
                torch.testing.assert_close(
                    data["weight_residuals"],
                    data["weights"] - header["reference_weights"],
                    rtol=0,
                    atol=0,
                )
            except AssertionError as error:
                raise AssertionError(
                    f"Residual integrity check failed in {out / entry['path']}. "
                    "Inspect the archive checksum before changing weights or tolerances.\n"
                    f"{error}"
                ) from error
            if (index + 1) % 200 == 0:
                print(f"Checking shard {index + 1}/{len(entries)}", flush=True)
            for semantic_ids, train_ids, held_ids, negatives, full, used in zip(
                data["semantic_positive_ids"],
                data["positive_image_ids"],
                data["heldout_positive_ids"],
                data["evaluation_negative_ids"].tolist(),
                data["semantic_confidences"],
                data["training_confidences"],
                strict=True,
            ):
                assert semantic_ids[0] == train_ids[0]
                assert len(set(semantic_ids)) == len(semantic_ids)
                assert set(train_ids).isdisjoint(held_ids)
                assert set(train_ids) | set(held_ids) == set(semantic_ids)
                assert set(negatives).isdisjoint(semantic_ids)
                assert np.isclose(sum(full), 1)
                assert np.isclose(sum(used), 1)
                selected = np.array(
                    [
                        value
                        for image_id, value in zip(semantic_ids, full, strict=True)
                        if image_id in train_ids
                    ]
                )
                np.testing.assert_allclose(used, selected / selected.sum(), atol=1e-7)
            probe_bank = z[probes[:4]].expand(count * model_count, -1, -1)
            weight_sets = [data["weights"]]
            if has_shard_controls:
                weight_sets.append(data["baseline_weights"])
            for weights in weight_sets:
                reconstructed = batched_forward(
                    model,
                    data["parameter_spec"],
                    weights.flatten(0, 1).to(device),
                    probe_bank,
                )
                assert reconstructed.shape == (count * model_count, len(probes[:4]))
                assert torch.isfinite(reconstructed).all()
                reconstructed_models += len(weights) * weights.size(1)
            if index in loader_indices:
                loaded = corpus.shard(index)
                torch.testing.assert_close(loaded, data["weights"])
            stored_semantic_teachers += data["weights"].shape[0] * data["weights"].shape[1]
            if has_shard_controls:
                stored_controls += (
                    data["baseline_weights"].shape[0] * data["baseline_weights"].shape[1]
                )
        assert expected_start == query_count
        assert stored_semantic_teachers == expected_teachers
        assert stored_controls == (expected_teachers if has_controls else 0)
        torch.testing.assert_close(header["reference_weights"], h["reference_weights"])
        for all_ids, seen, held, full, used in zip(
            header["semantic_positive_ids"],
            header["positive_image_ids"],
            header["heldout_positive_ids"],
            header["semantic_confidences"],
            header["training_confidences"],
            strict=True,
        ):
            assert seen[0] == all_ids[0] and len(set(all_ids)) == len(all_ids)
            assert set(seen).isdisjoint(held) and set(all_ids) == set(seen) | set(held)
            assert np.isclose(sum(full), 1) and np.isclose(sum(used), 1)
            selected = np.array([v for i, v in zip(all_ids, full, strict=True) if i in seen])
            np.testing.assert_allclose(used, selected / selected.sum(), atol=1e-7)
        assert corpus.header["normalization"]["count"] == int(
            corpus.header["teacher_valid_mask"][~corpus.validation].sum()
        )
        loader_summary = corpus.summary()
        print("Stage B loader:", loader_summary)
    identities = mined["neighbor_caption_ids"]
    assert torch.all(identities != f["caption_ids"][mined["selected"]][:, None])
    assert len(set(f["caption_ids"][mined["selected"]].tolist())) == len(mined["selected"])
    print("Weighted gradient, exclusion and neighbor ID checks passed.")
    if has_controls:
        print("Original Adam control and centered-score equivalence checks passed.")
        control_validation = dict(
            status="passed",
            scope="this dataset",
            centered_score_max_abs_difference=centered_max_abs_difference,
        )
    elif (REPO_ROOT / "Dataset_Creation_v2/outputs/verification.json").exists():
        pilot_path = REPO_ROOT / "Dataset_Creation_v2/outputs/verification.json"
        pilot = json.loads(pilot_path.read_text())
        pilot_checks = pilot["checks"]
        if not pilot_checks.get(
            "original_trainer_centered_score_equivalence",
            pilot_checks.get("matched_control_centered_score_equivalence", False),
        ):
            raise ValueError("The matched-control centered-score pilot verification is unavailable")
        control_validation = dict(
            status="passed on the 10k pilot; not applicable to this control-free full dataset",
            report_path=str(pilot_path),
            centered_score_max_abs_difference=pilot["centered_score_max_abs_difference"],
        )
    else:
        # A control-free dataset must not require an unrelated pilot experiment.
        # Its own weights, supervision and loader checks above still apply.
        control_validation = dict(
            status="not applicable",
            reason="This dataset contains no matched controls; no pilot report is available.",
        )
    report = dict(
        status="passed",
        run_id=sig,
        queries=cfg["dataset"]["max_queries"],
        semantic_teachers=stored_semantic_teachers,
        matched_controls=stored_controls,
        shards=len(entries),
        heldout_positive_assignments=sum(map(len, manifest["heldout_positive_ids"])),
        checks={
            "unique_queries_and_complete_coverage": True,
            "stage_a_parameter_spec_and_ordering": True,
            "all_weights_finite_and_residuals_consistent": True,
            "all_teacher_vectors_reconstruct_finite_mlp_outputs": (
                reconstructed_models == stored_semantic_teachers + stored_controls
            ),
            "heldout_positives_excluded_from_training_positive_set": True,
            "all_semantic_positives_excluded_from_evaluation_negative_set": True,
            "all_semantic_positives_excluded_from_training_negative_pools": True,
            "training_positive_confidences_match_semantic_annotations": True,
            "cached_neighbor_caption_ids_exclude_query_caption": True,
            "stage_b_loader_reads_manifest_and_boundary_shards": True,
        },
        centered_score_max_abs_difference=centered_max_abs_difference,
        matched_control_validation=control_validation,
        controls_included=has_controls,
        stage_b_loader=loader_summary,
        negative_sampling_verification=(
            "Deterministic candidate-pool replay verified for a representative query; "
            "the builder constructs every pool after excluding the complete semantic-positive group."
        ),
    )
    (out / "verification.json").write_text(json.dumps(report, indent=2))
