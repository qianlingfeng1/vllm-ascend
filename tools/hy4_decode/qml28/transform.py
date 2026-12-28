"""P253 native SWA QML geometry for 28 AIC / 56 AIV with T <= 12 and 64 heads."""

from base import transform as specialize
from partition import partition

TAGS = ("front", "solo", "solo3", "flow", "stream", "carry", "pipe")


def once(src, before, after):
    if src.count(before) != 1:
        raise ValueError("Unexpected P253 source near " + before[:90])
    return src.replace(before, after)


def transform(src, tag):
    if tag not in TAGS:
        raise ValueError(tag)
    s = partition(specialize(src), simultaneous=True)
    s = once(
        s,
        "if get_block_num() == 32 and front.x.shape[0] <= 12:",
        "if get_block_num() == 28 and front.x.shape[0] <= 12:",
    )
    s = once(
        s, "core_begin=16,\n                    core_count=16,", "core_begin=16,\n                    core_count=12,"
    )
    if tag != "front":
        s = once(s, "((1, 2), (2, 2), (4 if Dn + Dr == 192 else 3, 1))", "((1, 3),)")
        s = once(
            s,
            "self.tail_group2.run_tail_impl(projection, cache, controls, x)",
            "self.tail_group1.run_tail_impl(projection, cache, controls, x)",
        )
    if tag in ("solo3", "flow", "stream", "carry", "pipe"):
        from hyper_qml_credits import early_qb

        s = early_qb(s, 3)
    if tag in ("flow", "stream", "carry", "pipe"):
        from hyper_qml_warm import schedule

        s = schedule(s, 2)
        s = once(s, "warm_head0 = warm_wkb[get_block_idx() * 2 + 0,", "warm_head0 = warm_wkb[get_block_idx(),")
        i = s.index("    def run_direct(", s.index("class _WkbProjection:"))
        j = s.index("    def run_direct_original(", i)
        part = s[i:j]
        assert part.count("local_head != 0") == 2
        s = s[:i] + part.replace("local_head != 0", "group_task != get_block_idx()") + s[j:]
    if tag in ("stream", "pipe"):
        s = stream(s)
    if tag in ("carry", "pipe"):
        s = carry(s)
    return s


def stream(s):
    # Each QR stripe has exactly four K panels. Preload [0,1,2] before QR is ready.
    # After consuming panel 0, fetch 3. After consuming 1 and 2, start the next stripe.
    # The next iteration enters with [0,1] in L1 and issues panel 2 first.
    from textwrap import dedent, indent

    a = s.index("class WqbCompactHeadProjection(")
    b = s.index("class _ProjectionGeometry:", a)
    block = s[a:b]
    marker = "                    if task != get_block_idx() or panel >= 3:\n"
    x = block.index(marker)
    y = block.index("                if panel > 0:", x)
    load = dedent(block[x + len(marker) : y])
    assert load.count("b_l1.next_write()") == 1
    first = once(load, "(stripe, panel),", "(stripe, 2),")
    next_panel = once(load, "(stripe, panel),", "(stripe, 3),")
    following = once(load, "(stripe, panel),", "(stripe + get_block_num(), panel - 3),")
    block = (
        block[:x]
        + """                if task != get_block_idx() and panel == 0:
"""
        + indent(first, " " * 20)
        + """                if panel == 2:
"""
        + indent(next_panel, " " * 20)
        + """                if panel >= 3 and task + get_block_num() < task_count:
"""
        + indent(following, " " * 20)
        + block[y:]
    )
    return s[:a] + block + s[b:]


def carry(s):
    # flow leaves [h.lo,h.hi] in a three-entry L1 ring. Issue exactly one panel
    # from h+28 before consuming each panel of h. The last group only drains.
    a = s.index("    def run_direct(", s.index("class _WkbProjection:"))
    b = s.index("    def run_direct_original(", a)
    block = s[a:b]
    i = block.index("                if group_task != get_block_idx():")
    j = block.index("                for column_tile in range(", i)
    assert block[i:j].count("b_l1.next_write()") == 1
    block = block[:i] + block[j:]
    i = block.index(
        "                    if group_task != get_block_idx() and column_tile + 1 < KV_ELEMENTS // self.tile_columns:"
    )
    j = block.index("                    resident_b = make_tensor_view(", i)
    part = block[i:j]
    assert part.count("b_l1.next_write()") == 1 and part.count("head_weight,") == 1
    part = once(
        part,
        "if group_task != get_block_idx() and column_tile + 1 < KV_ELEMENTS // self.tile_columns:",
        """if group_task + get_block_num() < N:
                        next_weight = wkb[head + get_block_num(), None, None].view((reduction, KV_ELEMENTS))""",
    )
    part = once(part, "head_weight,", "next_weight,")
    part = once(part, "(0, column_tile + 1),", "(0, column_tile),")
    return s[:a] + block[:i] + part + block[j:] + s[b:]
