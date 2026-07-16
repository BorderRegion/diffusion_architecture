from __future__ import annotations

from collections import defaultdict

from actions.schema import Action, ActionType, Bounds


def _can_merge_columns(action: Action) -> bool:
    if action.type != ActionType.PLACE_COLUMN or action.bounds is None:
        return False
    b = action.bounds
    return b.x0 == b.x1 and b.z0 == b.z1


def merge_column_runs(actions: list[Action], window: int = 256) -> list[Action]:
    """Merge adjacent column actions inside bounded windows.

    This is intentionally conservative: it only merges PLACE_COLUMN actions
    that share material/orientation/y-range and are adjacent along x for the
    same z. The operation can introduce overfill only if there are gaps; those
    gaps are not merged across.
    """

    out: list[Action] = []
    pending: list[Action] = []

    def flush() -> None:
        nonlocal pending
        if not pending:
            return
        groups: dict[tuple[int, str, int, int, int], list[Action]] = defaultdict(list)
        for action in pending:
            assert action.bounds is not None
            b = action.bounds
            groups[(int(action.material), action.orientation, b.y0, b.y1, b.z0)].append(action)
        for (_material, _orientation, _y0, _y1, _z0), items in groups.items():
            items.sort(key=lambda action: (action.bounds.x0 if action.bounds else 0))
            current = items[0]
            for item in items[1:]:
                assert current.bounds is not None and item.bounds is not None
                cb = current.bounds
                ib = item.bounds
                if ib.x0 == cb.x1 + 1:
                    current = Action(
                        current.type,
                        Bounds(cb.x0, ib.x1, cb.y0, cb.y1, cb.z0, cb.z1),
                        material=current.material,
                        orientation=current.orientation,
                        params=current.params,
                    )
                else:
                    out.append(current)
                    current = item
            out.append(current)
        pending = []

    for action in actions:
        if _can_merge_columns(action):
            pending.append(action)
            if len(pending) >= int(window):
                flush()
        else:
            flush()
            out.append(action)
    flush()
    return out
