"""Conservative visual groups, independent of the exact-duplicate gate."""
from collections import defaultdict

import numpy as np


class SimilarityIndex:
    """Hamming candidates from disjoint hash blocks, followed by an exact distance test."""
    def __init__(self, radius):
        self.radius = radius
        count = radius + 1
        self.blocks = [(64*i//count, 64*(i+1)//count - 64*i//count) for i in range(count)]
        self.groups = defaultdict(list)
        self.entries = []

    def keys(self, fingerprint):
        for offset, width in self.blocks:
            yield offset, (fingerprint >> offset) & ((1 << width)-1)

    def add(self, row):
        bits = row.get("phash")
        if bits is None:
            return
        vector = row.get("embedding")
        vector = np.asarray(vector, dtype=np.float32) if vector is not None else None
        keys = tuple(self.keys(bits))
        candidates = {index for key in keys for index in self.groups[key]}
        for index in sorted(candidates):
            old_bits, old_vector, previous = self.entries[index]
            if (bits ^ old_bits).bit_count() <= self.radius and (
                vector is None or old_vector is None or vector @ old_vector >= .97
            ):
                row["similar_to"] = previous["path"]
                row["duplicate_cluster"] = previous.setdefault("duplicate_cluster", previous["digest"][:16])
                # Keep a stable representative instead of chaining through progressively different shots.
                return
        index = len(self.entries)
        self.entries.append((bits, vector, row))
        for key in keys:
            self.groups[key].append(index)


def select_diverse(rows):
    """Reduce comparable near-identical frames, preserving different visible contexts."""
    winners = {}
    for row in rows:
        if row["status"] != "Selected" or not row.get("duplicate_cluster"):
            continue
        region = row.get("region")
        view = None
        if region:
            width = max(x for x, _ in region) - min(x for x, _ in region)
            height = max(y for _, y in region) - min(y for _, y in region)
            view = (round(width*6), round(height*6), row.get("camera"))
        key = (row["duplicate_cluster"], row.get("reference_id"), row.get("format"), row.get("light"),
               row.get("traffic"), view)
        previous = winners.get(key)
        if previous is None or row["score"] > previous["score"]:
            winner, alternate = row, previous
        else:
            winner, alternate = previous, row
        winners[key] = winner
        if alternate is not None:
            alternate["status"] = "Rejected"
            alternate["reason"] = f"Smart Diversity kept a stronger photo with similar framing and visible context: {winner['name']}."
