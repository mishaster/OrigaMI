# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XMIX_MEM_TOGGLE: scheduler bookkeeping of Scheduler.resize_kv_tail.

CPU only: exercises grow/shrink of the block pool tail, which requests a
shrink preempts, the order they are put back into the waiting queue, the
one-step resume gap, that a resumed request re-prefills its prompt AND its
generated tokens, and (migrate=True) that in-use tail blocks are re-homed
into free base blocks with as few preemptions as possible.

    pytest tests/v1/core/test_kv_tail_resize.py -q
"""

import pytest

from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler

BLOCK = 16
TAIL_BLOCKS = 20
PROMPT = 100  # 7 blocks per request
BLOCKS_PER_REQ = 7


def _run_step(scheduler, output, sampled: int | None = 1):
    """Feed the scheduler a model output for `output`: one sampled token per
    scheduled request (or none when `sampled` is None)."""
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=[[sampled] if sampled is not None else []
                               for _ in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def _fill_past_base(base_blocks: int, num_requests: int,
                    enable_prefix_caching: bool = False):
    """Scheduler with `base_blocks` (block 0 is the null block), tail grown by
    TAIL_BLOCKS, then `num_requests` prompts of 7 blocks each admitted in one
    step. The free queue is ordered by block id, so request i holds ids
    [1 + 7i, 7 + 7i] and the last ones spill into the tail."""
    scheduler = create_scheduler(max_num_batched_tokens=8192, block_size=BLOCK,
                                 num_blocks=base_blocks,
                                 enable_prefix_caching=enable_prefix_caching)
    res = scheduler.resize_kv_tail(TAIL_BLOCKS)
    assert res["num_gpu_blocks"] == base_blocks + TAIL_BLOCKS
    assert res["preempted"] == [] and res["moves"] == []
    requests = create_requests(num_requests=num_requests, num_tokens=PROMPT,
                               max_tokens=64, block_size=BLOCK)
    for req in requests:
        scheduler.add_request(req)
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == num_requests
    _run_step(scheduler, output)  # every request now has one output token
    return scheduler, requests


def _ids(i: int) -> list[int]:
    return list(range(1 + BLOCKS_PER_REQ * i, 1 + BLOCKS_PER_REQ * (i + 1)))


# ── preempt-everyone path (migrate=False) ────────────────────────────────


def test_shrink_preempts_only_tail_owners_youngest_first():
    base = 30
    # 6 x 7 = 42 blocks: requests 0-3 sit in ids 1-28, request 4 in 29-35
    # (29 is base, 30-35 tail), request 5 in 36-42 (all tail).
    scheduler, requests = _fill_past_base(base, 6)
    old, young = requests[4], requests[5]
    pool = scheduler.kv_cache_manager.block_pool
    owners = scheduler.kv_cache_manager.requests_holding_blocks_from(base)
    assert owners == {old.request_id, young.request_id}

    res = scheduler.resize_kv_tail(-TAIL_BLOCKS)

    assert res["num_gpu_blocks"] == base
    assert pool.num_gpu_blocks == base
    assert scheduler.kv_cache_config.num_blocks == base
    assert res["moves"] == []
    # Victims are reported youngest first, i.e. in preemption order ...
    assert res["preempted"] == [young.request_id, old.request_id]
    # ... which leaves the OLDEST victim at the head of the waiting queue.
    assert list(scheduler.waiting) == [old, young]
    assert scheduler.running == requests[:4]
    # The scheduler's view of the survivors, for the workers' check.
    assert res["block_ids"] == {
        r.request_id: (_ids(i),) for i, r in enumerate(requests[:4])}
    for req in (old, young):
        assert req.status == RequestStatus.PREEMPTED
        assert req.num_computed_tokens == 0
        assert req.num_preemptions == 1
        # Generated tokens survive the preemption.
        assert len(req.output_token_ids) == 1
    for req in requests[:4]:
        assert req.status == RequestStatus.RUNNING
        assert req.num_preemptions == 0
    # Nothing references the dropped ids any more.
    assert not scheduler.kv_cache_manager.requests_holding_blocks_from(base)


def test_shrink_resume_gap_order_and_recompute_length():
    base = 30
    scheduler, requests = _fill_past_base(base, 6)
    old, young = requests[4], requests[5]
    # A second decode step so the victims carry two output tokens each.
    output = scheduler.schedule()
    _run_step(scheduler, output)
    assert all(len(r.output_token_ids) == 2 for r in requests)

    scheduler.resize_kv_tail(-TAIL_BLOCKS)
    assert list(scheduler.waiting) == [old, young]

    # Step 1 after the shrink: the one-step gap. The survivors run, the
    # victims are NOT resumed (the model runner still holds them in its
    # persistent batch and drops them as unscheduled on this step).
    output = scheduler.schedule()
    assert set(output.num_scheduled_tokens) == {r.request_id for r in requests[:4]}
    assert not output.scheduled_cached_reqs.resumed_req_ids
    _run_step(scheduler, output)

    # Give the memory back so both victims fit, then step 2 resumes them in
    # FCFS order: oldest first, appended after the survivors.
    scheduler.resize_kv_tail(TAIL_BLOCKS)
    output = scheduler.schedule()
    resumed = output.scheduled_cached_reqs.resumed_req_ids
    assert resumed == {old.request_id, young.request_id}
    assert scheduler.running == requests[:4] + [old, young]
    assert not scheduler.waiting
    # The re-prefill covers the prompt AND the two generated tokens: nothing
    # is regenerated, the whole sequence goes through prefill once.
    cached = output.scheduled_cached_reqs
    for req in (old, young):
        assert output.num_scheduled_tokens[req.request_id] == PROMPT + 2
        assert req.status == RequestStatus.RUNNING
        # schedule() already advanced the counter by what it scheduled: the
        # full sequence was taken in this one step.
        assert req.num_computed_tokens == PROMPT + 2
        assert list(req.output_token_ids) == [1, 1]
        # The sequence handed to the model runner is prompt + outputs.
        assert cached.all_token_ids[req.request_id] == (
            list(req.prompt_token_ids) + [1, 1])
        idx = cached.req_ids.index(req.request_id)
        assert cached.num_output_tokens[idx] == 2
        assert cached.new_block_ids[idx] is not None  # fresh block list
    for req in requests[:4]:
        assert output.num_scheduled_tokens[req.request_id] == 1


def test_shrink_without_owners_preempts_nothing():
    base = 30
    # 2 x 7 = 14 blocks, all inside the base part.
    scheduler, requests = _fill_past_base(base, 2)
    res = scheduler.resize_kv_tail(-TAIL_BLOCKS)
    assert res["num_gpu_blocks"] == base
    assert res["preempted"] == [] and res["moves"] == []
    assert scheduler.running == requests
    assert not scheduler.waiting
    # No gap is needed when nothing was preempted: the waiting loop runs.
    extra = create_requests(num_requests=1, num_tokens=PROMPT, max_tokens=64,
                            block_size=BLOCK, req_ids=["extra"])[0]
    scheduler.add_request(extra)
    output = scheduler.schedule()
    assert extra.request_id in output.num_scheduled_tokens


# ── migration path (migrate=True) ────────────────────────────────────────


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_shrink_migrates_instead_of_preempting(prefix_caching):
    base = 40
    # 6 x 7 = 42 blocks in ids 1-42: request 5 holds 36-42, of which 40, 41,
    # 42 are tail blocks (cut = 40). Finishing request 1 frees ids 8-14, so
    # there is room to re-home them.
    scheduler, requests = _fill_past_base(base, 6, prefix_caching)
    kvm = scheduler.kv_cache_manager
    pool = kvm.block_pool
    mover = requests[5]
    scheduler.finish_requests(requests[1].request_id,
                              RequestStatus.FINISHED_ABORTED)
    assert kvm.count_tail_in_use(base) == 3
    assert kvm.count_free_below(base) == BLOCKS_PER_REQ
    if prefix_caching:
        # Full blocks of a running request are cached: the hashes must follow
        # the data to the new ids.
        hashed = [b for b in kvm.coordinator.get_blocks(mover.request_id)[0]
                  if b.block_hash is not None]
        assert hashed  # 100 computed tokens -> blocks 36..41 are full

    res = scheduler.resize_kv_tail(-TAIL_BLOCKS, migrate=True)

    # Nobody is preempted ...
    assert res["preempted"] == []
    assert not scheduler.waiting
    assert scheduler.running == [requests[0]] + requests[2:]
    assert mover.status == RequestStatus.RUNNING
    assert mover.num_preemptions == 0
    assert mover.num_computed_tokens == PROMPT  # untouched: no recompute
    # ... the three tail blocks moved into the least recently freed base
    # blocks (free() releases a request's blocks last-first: 14, 13, 12, ...)
    assert res["moves"] == [(40, 14), (41, 13), (42, 12)]
    assert res["block_ids"][mover.request_id] == ([36, 37, 38, 39, 14, 13, 12],)
    assert kvm.request_block_ids(mover.request_id) == ([36, 37, 38, 39, 14, 13, 12],)
    for r in [requests[0]] + requests[2:5]:
        assert res["block_ids"][r.request_id] == (_ids(requests.index(r)),)
    assert pool.num_gpu_blocks == base
    assert not kvm.requests_holding_blocks_from(base)
    for _, dst in res["moves"]:
        blk = pool.blocks[dst]
        assert blk.ref_cnt == 1 and not blk.is_null
        if blk.block_hash is not None:
            assert pool.cached_block_hash_to_block.get_one_block(blk.block_hash) is blk
    # Remaining free base blocks: 8..11 (4 of the 7 freed by request 1).
    assert pool.get_num_free_blocks() == 4
    # No preemption, so no gap: the next step admits from the waiting queue
    # and the mover keeps decoding on its new blocks.
    extra = create_requests(num_requests=1, num_tokens=16, max_tokens=8,
                            block_size=BLOCK, req_ids=["extra"])[0]
    scheduler.add_request(extra)
    output = scheduler.schedule()
    assert extra.request_id in output.num_scheduled_tokens
    assert output.num_scheduled_tokens[mover.request_id] == 1
    assert mover.request_id not in output.scheduled_cached_reqs.resumed_req_ids
    _run_step(scheduler, output)
    assert len(mover.output_token_ids) == 2


def test_shrink_migrate_preempts_youngest_only_to_make_room():
    base = 40
    # 7 x 7 = 49 blocks in ids 1-49: request 5 holds 36-42 (40-42 tail),
    # request 6 holds 43-49 (all tail). Finishing request 0 frees 7 base
    # blocks: enough for request 5's three tail blocks but not for all ten,
    # so only the youngest owner (request 6) is preempted.
    scheduler, requests = _fill_past_base(base, 7)
    kvm = scheduler.kv_cache_manager
    kept, victim = requests[5], requests[6]
    scheduler.finish_requests(requests[0].request_id,
                              RequestStatus.FINISHED_ABORTED)
    assert kvm.count_tail_in_use(base) == 10
    assert kvm.count_free_below(base) == BLOCKS_PER_REQ

    res = scheduler.resize_kv_tail(-TAIL_BLOCKS, migrate=True)

    assert res["preempted"] == [victim.request_id]
    assert list(scheduler.waiting) == [victim]
    assert victim.status == RequestStatus.PREEMPTED
    assert len(victim.output_token_ids) == 1
    assert scheduler.running == requests[1:6]
    assert kept.status == RequestStatus.RUNNING
    assert res["moves"] == [(40, 7), (41, 6), (42, 5)]
    assert kvm.request_block_ids(kept.request_id) == ([36, 37, 38, 39, 7, 6, 5],)
    assert kvm.block_pool.num_gpu_blocks == base
    assert not kvm.requests_holding_blocks_from(base)
    # A preemption happened, so the one-step gap applies.
    output = scheduler.schedule()
    assert set(output.num_scheduled_tokens) == {r.request_id for r in requests[1:6]}
    assert not output.scheduled_cached_reqs.resumed_req_ids


def test_shrink_migrate_falls_back_to_preempting_when_no_room():
    base = 30
    # Same layout as the preempt-everyone test: the base part is full, so
    # both owners must go; the result is identical to migrate=False.
    scheduler, requests = _fill_past_base(base, 6)
    old, young = requests[4], requests[5]
    res = scheduler.resize_kv_tail(-TAIL_BLOCKS, migrate=True)
    assert res["preempted"] == [young.request_id, old.request_id]
    assert res["moves"] == []
    assert list(scheduler.waiting) == [old, young]
    assert scheduler.running == requests[:4]
    assert not scheduler.kv_cache_manager.requests_holding_blocks_from(base)
