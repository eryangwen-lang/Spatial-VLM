import json
import math
import re

from swift.plugin import ORM, orms


def parse_bbox(text):
    try:
        text = text.strip()

        match = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```",
            text,
            flags=re.DOTALL | re.IGNORECASE
        )

        if match:
            text = match.group(1)

        obj = json.loads(text)

        if not isinstance(obj, dict) or set(obj) != {"bbox"}:
            return None

        bbox = obj["bbox"]

        if not isinstance(bbox, list) or len(bbox) != 4:
            return None

        if not all(
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            for v in bbox
        ):
            return None

        x1, y1, x2, y2 = bbox

        if not (0 <= x1 < x2 <= 1000 and
                0 <= y1 < y2 <= 1000):
            return None

        return bbox

    except (ValueError, TypeError, AttributeError, OverflowError):
        return None


def iou(a, b):
    inter_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0, min(a[3], b[3]) - max(a[1], b[1]))

    inter = inter_w * inter_h

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


class GroundingReward(ORM):

    def __call__(self, completions, solution, **kwargs):
        assert len(completions) == len(solution)

        rewards = []

        for completion, target in zip(completions, solution):
            pred = parse_bbox(completion)
            gt = parse_bbox(target)

            if gt is None:
                raise ValueError("Invalid ground truth")

            reward = (
                0.0 if pred is None
                else 0.9 * iou(pred, gt) + 0.1
            )

            rewards.append(reward)

        return rewards


orms["grounding_reward"] = GroundingReward
