"""Shard-wise loading keeps teachers and conditioning captions paired throughout."""

import json
import torch
from Weights_Generation.common import (
    batched_forward,
    digest,
    load_tensor,
    resolve,
    retrieval_model,
    save_tensor,
)
from weightflow.io import file_digest
from Weights_Generation.preprocessing.weight_alignment import align


class TeacherCorpus:
    def __init__(self, config):
        self.config = config
        self.path = resolve(config["data"]["weights_path"])
        self.header = h = load_tensor(self.path)
        self.spec = h["parameter_spec"]
        self.reference = h["reference_weights"]
        self.query = h["query_embeddings"]
        self.validation = h["validation_mask"]
        self.run_id = h["metadata"]["run_id"]
        self.entries = h.get("shards") if "weights" not in h else None
        if self.entries is None:
            self.entries = [
                dict(start=i, stop=min(i + 128, len(self.query)))
                for i in range(0, len(self.query), 128)
            ]
        ids = h["associated_image_ids"]
        # Karpathy restval contains official val2014 images. Use source IDs,
        # including the independent official val2017 list, before fitting anything.
        annotations = resolve(
            config["data"].get("karpathy_annotations")
            or h["metadata"]["config"]["dataset"]["annotations"]
        )
        if file_digest(annotations) != h["metadata"]["encoder"]["annotation_sha256"]:
            raise ValueError("Karpathy annotations differ from the encoder cache provenance")
        with annotations.open() as stream:
            eligible = {
                r["cocoid"]
                for r in json.load(stream)["images"]
                if r["split"] == "train" and r["filepath"] == "train2014"
            }
        with resolve(config["data"]["official_val2017_annotations"]).open() as stream:
            eligible.difference_update(r["id"] for r in json.load(stream)["images"])
        self.eligible = torch.tensor(
            [all(v in eligible for v in group) for group in h["positive_image_ids"]],
            dtype=torch.bool,
        )
        self.split_id = digest(sorted(eligible))
        self.mask = h["teacher_valid_mask"] & self.eligible[:, None]
        if set(ids[self.validation].tolist()).intersection(ids[~self.validation].tolist()):
            raise ValueError("An associated COCO image occurs in both Stage A partitions")
        if len(h["query_ids"].unique()) != len(self.query):
            raise ValueError("Duplicate query identifiers")
        self.probes = None
        self.alignment = config["alignment"]
        if self.alignment["enabled"]:
            if self.alignment["method"] != "git_rebasin" or self.alignment["max_iterations"] < 1:
                raise ValueError("Invalid alignment configuration")
            self.cache = resolve(self.alignment["cache"]) / digest(
                [self.run_id, self.split_id, self.alignment, self.spec]
            )
            self.probes = self.probe_embeddings(16)

    def probe_embeddings(self, count):
        if count < 1:
            raise ValueError("A positive probe count is required")
        cache = load_tensor(resolve(self.config["data"]["features_path"]))
        if cache["metadata"] != self.header["metadata"]["encoder"]:
            raise ValueError("Probe cache differs from Stage A encoder provenance")
        ids = self.header["associated_image_ids"][self.mask.any(1) & ~self.validation].unique()[
            :count
        ]
        order = cache["image_ids"].argsort()
        positions = order[torch.searchsorted(cache["image_ids"][order], ids)]
        if not torch.equal(cache["image_ids"][positions], ids):
            raise ValueError("Probe image IDs are missing from the cache")
        return cache["image_embeddings"][positions]

    def summary(self):
        return dict(
            queries=len(self.query),
            eligible_queries=int(self.eligible.sum()),
            excluded_official_split_queries=int((~self.eligible).sum()),
            text_dim=self.query.shape[1],
            parameters=len(self.reference),
            training_queries=int((~self.validation & self.eligible).sum()),
            validation_queries=int((self.validation & self.eligible).sum()),
            training_teachers=int(self.mask[~self.validation].sum()),
            validation_teachers=int(self.mask[self.validation].sum()),
            invalid=int((~self.header["teacher_valid_mask"]).sum()),
        )

    def shard(self, index, residual=False):
        e = self.entries[index]
        section = slice(e["start"], e["stop"])
        if "path" in e:
            s = load_tensor(self.path.parent / e["path"])
            if s["metadata"]["run_id"] != self.run_id or not torch.equal(
                s["query_ids"], self.header["query_ids"][section]
            ):
                raise ValueError(f"Incompatible Stage A shard {e['path']}")
            if residual and self.probes is None and "weight_residuals" in s:
                return s["weight_residuals"]
            w = s["weights"]
        else:
            if residual and self.probes is None and "weight_residuals" in self.header:
                return self.header["weight_residuals"][section]
            w = self.header["weights"][section]
        if self.probes is not None:
            path = self.cache / f"{e['start']:08d}.pt"
            if path.exists():
                w = load_tensor(path)["weights"]
            else:
                aligned = w.clone()
                good = self.mask[section]
                original = w[good]
                if len(original):
                    values = torch.stack(
                        [
                            align(v, self.reference, self.spec, self.alignment["max_iterations"])
                            for v in original
                        ]
                    )
                    with torch.random.fork_rng(devices=[]):
                        model = retrieval_model(self.spec)
                    probes = self.probes.expand(len(values), -1, -1)
                    torch.testing.assert_close(
                        batched_forward(model, self.spec, values, probes),
                        batched_forward(model, self.spec, original, probes),
                        rtol=2e-5,
                        atol=2e-5,
                    )
                    aligned[good] = values
                save_tensor({"weights": aligned}, path)
                w = aligned
        return w - self.reference if residual else w

    def batches(self, validation, batch_size, seed=None, group=8, residual=False):
        """Shuffle shards, then examples in bounded blocks. Include the final partial batch."""
        rng = torch.Generator().manual_seed(seed or 0)
        order = (
            list(range(len(self.entries)))
            if seed is None
            else torch.randperm(len(self.entries), generator=rng).tolist()
        )
        remaining_w = remaining_q = None
        for start in range(0, len(order), group):
            vectors, queries = [], []
            for index in order[start : start + group]:
                e = self.entries[index]
                sl = slice(e["start"], e["stop"])
                q, j = (self.mask[sl] & (self.validation[sl] == validation)[:, None]).nonzero(
                    as_tuple=True
                )
                if len(q):
                    vectors.append(self.shard(index, residual=residual)[q, j])
                    queries.append(self.query[q + e["start"]])
            if not vectors:
                continue
            w, q = torch.cat(vectors), torch.cat(queries)
            if seed is not None:
                perm = torch.randperm(len(w), generator=rng)
                w, q = w[perm], q[perm]
            if remaining_w is not None:
                w, q = torch.cat((remaining_w, w)), torch.cat((remaining_q, q))
            end = len(w) // batch_size * batch_size
            for i in range(0, end, batch_size):
                yield w[i : i + batch_size], q[i : i + batch_size]
            remaining_w, remaining_q = w[end:].clone(), q[end:].clone()
        if remaining_w is not None and len(remaining_w):
            yield remaining_w, remaining_q

    def samples(self, validation, count, seed, whole_queries=False):
        """Uniform sample from a partition; read each touched shard once."""
        mask = self.mask & (self.validation == validation)[:, None]
        rng = torch.Generator().manual_seed(seed)
        if whole_queries:
            eligible = mask.any(1).nonzero().flatten()
            rows = eligible[torch.randperm(len(eligible), generator=rng)[:count]]
            replicas = None
        else:
            eligible = mask.nonzero()
            pairs = eligible[torch.randperm(len(eligible), generator=rng)[:count]]
            rows, replicas = pairs.T
        if not len(rows):
            raise ValueError("Empty evaluation sample")
        ends = torch.tensor([e["stop"] for e in self.entries])
        shards = torch.bucketize(rows.contiguous(), ends, right=True)
        shape = (
            (len(rows), self.mask.shape[1], len(self.reference))
            if whole_queries
            else (len(rows), len(self.reference))
        )
        result = torch.empty(shape)
        for i in shards.unique().tolist():
            idx = (shards == i).nonzero().flatten()
            local = rows[idx] - self.entries[i]["start"]
            w = self.shard(i)
            result[idx] = w[local] if whole_queries else w[local, replicas[idx]]
        return rows, result
