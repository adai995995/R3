"""Backport per-request prefix-cache accounting for vLLM 0.8.4 V1."""

import logging
import time
from typing import Any, Optional

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore


logger = logging.getLogger(__name__)

_CACHE_STATE_ATTR = "_roll_request_cached_tokens"
_BATCH_STATE_ATTR = "_roll_request_batch_metadata"
_BATCH_COUNTER_ATTR = "_roll_scheduler_batch_id"
_LAST_SCHEDULE_ATTR = "_roll_last_schedule_token_counts"
_ENGINE_TIMING_ATTR = "_roll_request_engine_step_timing"
_PATCH_MARKER = "_roll_request_kv_metrics_patch"
_ENGINE_STEP_PATCH_MARKER = "_roll_engine_step_timing_patch"
_UTILITY_METHOD = "roll_pop_request_kv_metrics"
POP_ENGINE_TIMING_UTILITY = "roll_pop_request_engine_timing"
def record_scheduled_request_cached_tokens(
    scheduler: Any,
    scheduler_output: Any,
) -> None:
    """Record the exact initial computed-prefix length for new requests."""
    cached_tokens = getattr(scheduler, _CACHE_STATE_ATTR, None)
    if cached_tokens is None:
        cached_tokens = {}
        setattr(scheduler, _CACHE_STATE_ATTR, cached_tokens)

    new_requests = list(getattr(scheduler_output, "scheduled_new_reqs", ()))
    scheduled_request_data = {}
    requests = getattr(scheduler, "requests", {})
    for request_id, tokens in getattr(
        scheduler_output, "num_scheduled_tokens", {}
    ).items():
        request_id = str(request_id)
        scheduled_tokens = max(0, int(tokens))
        request = requests.get(request_id)
        # vLLM advances num_computed_tokens immediately before returning the
        # SchedulerOutput. Reconstruct its value at the start of this step.
        computed_before = max(
            0,
            int(getattr(request, "num_computed_tokens", scheduled_tokens))
            - scheduled_tokens,
        )
        prompt_tokens = int(
            getattr(request, "num_prompt_tokens", computed_before)
        )
        scheduled_request_data[request_id] = {
            "tokens": scheduled_tokens,
            "prefill_tokens": max(
                0,
                min(scheduled_tokens, prompt_tokens - computed_before),
            ),
        }
    setattr(scheduler, _LAST_SCHEDULE_ATTR, scheduled_request_data)
    if not new_requests:
        return
    batch_id = int(getattr(scheduler, _BATCH_COUNTER_ATTR, 0)) + 1
    setattr(scheduler, _BATCH_COUNTER_ATTR, batch_id)
    batch_metadata = getattr(scheduler, _BATCH_STATE_ATTR, None)
    if batch_metadata is None:
        batch_metadata = {}
        setattr(scheduler, _BATCH_STATE_ATTR, batch_metadata)

    for request in new_requests:
        cached_tokens[request.req_id] = max(
            0,
            int(request.num_computed_tokens),
        )
        batch_metadata[request.req_id] = {
            "scheduler_batch_id": batch_id,
            "scheduler_batch_size": len(new_requests),
        }


def pop_request_cached_tokens(engine_core: Any, request_id: str) -> Optional[int]:
    """Return and remove one request's initial cached-token measurement."""
    cached_tokens = getattr(engine_core.scheduler, _CACHE_STATE_ATTR, None)
    if cached_tokens is None:
        return None
    value = cached_tokens.pop(request_id, None)
    return None if value is None else int(value)


def pop_request_kv_metrics(engine_core: Any, request_id: str) -> dict[str, Any]:
    """Return one request's cache hit and actual scheduler-batch metadata."""
    cached_tokens = pop_request_cached_tokens(engine_core, request_id)
    batch_metadata = getattr(engine_core.scheduler, _BATCH_STATE_ATTR, None)
    batch = batch_metadata.pop(request_id, {}) if batch_metadata is not None else {}
    return {
        "cached_tokens": cached_tokens,
        "scheduler_batch_id": batch.get("scheduler_batch_id"),
        "scheduler_batch_size": batch.get("scheduler_batch_size"),
    }


def record_engine_step_timing(engine_core: Any, elapsed_seconds: float) -> None:
    """Attribute one deduplicated engine step by scheduled-token share."""
    scheduled = getattr(engine_core.scheduler, _LAST_SCHEDULE_ATTR, {})
    setattr(engine_core.scheduler, _LAST_SCHEDULE_ATTR, {})
    total_tokens = sum(int(item.get("tokens", 0)) for item in scheduled.values())
    if total_tokens <= 0:
        return

    timings = getattr(engine_core, _ENGINE_TIMING_ATTR, None)
    if timings is None:
        timings = {}
        setattr(engine_core, _ENGINE_TIMING_ATTR, timings)
    elapsed = max(0.0, float(elapsed_seconds))
    for request_id, item in scheduled.items():
        scheduled_tokens = int(item.get("tokens", 0))
        token_share = scheduled_tokens / total_tokens
        attributed = elapsed * token_share
        prefill_tokens = min(
            scheduled_tokens,
            max(0, int(item.get("prefill_tokens", 0))),
        )
        prefill_share = (
            prefill_tokens / scheduled_tokens if scheduled_tokens else 0.0
        )
        request_timing = timings.setdefault(
            request_id,
            {
                "engine_step_seconds_attributed": 0.0,
                "prefill_engine_step_seconds_attributed": 0.0,
                "decode_engine_step_seconds_attributed": 0.0,
                "scheduled_tokens": 0,
            },
        )
        request_timing["engine_step_seconds_attributed"] += attributed
        request_timing[
            "prefill_engine_step_seconds_attributed"
        ] += attributed * prefill_share
        request_timing[
            "decode_engine_step_seconds_attributed"
        ] += attributed * (1.0 - prefill_share)
        request_timing["scheduled_tokens"] += scheduled_tokens


def pop_request_engine_timing(
    engine_core: Any, request_id: str
) -> dict[str, Any]:
    """Return and remove token-share-attributed V1 engine-step timing."""
    timings = getattr(engine_core, _ENGINE_TIMING_ATTR, None)
    if timings is None:
        return {}
    return dict(timings.pop(str(request_id), {}))


def clear_request_cached_tokens(engine_core: Any, request_ids: list[str]) -> None:
    """Remove measurements for requests aborted before their first output."""
    cached_tokens = getattr(engine_core.scheduler, _CACHE_STATE_ATTR, None)
    if cached_tokens is not None:
        for request_id in request_ids:
            cached_tokens.pop(request_id, None)
    batch_metadata = getattr(engine_core.scheduler, _BATCH_STATE_ATTR, None)
    if batch_metadata is not None:
        for request_id in request_ids:
            batch_metadata.pop(request_id, None)
    timings = getattr(engine_core, _ENGINE_TIMING_ATTR, None)
    if timings is not None:
        for request_id in request_ids:
            timings.pop(request_id, None)


async def populate_request_cached_tokens(
    async_llm: Any,
    request_id: str,
    request_output: Any,
) -> None:
    """Populate RequestOutput.num_cached_tokens before its first yield."""
    try:
        request_metrics = await async_llm.engine_core.call_utility_async(
            _UTILITY_METHOD,
            request_id,
        )
    except Exception:
        if not getattr(async_llm, "_roll_kv_metric_warning_emitted", False):
            logger.warning(
                "Unable to fetch per-request cached-token metrics from "
                "the vLLM engine core.",
                exc_info=True,
            )
            async_llm._roll_kv_metric_warning_emitted = True
        return

    if not isinstance(request_metrics, dict):
        request_metrics = {"cached_tokens": request_metrics}
    cached_tokens = request_metrics.get("cached_tokens")
    if (
        getattr(request_output, "num_cached_tokens", None) is None
        and cached_tokens is not None
    ):
        request_output.num_cached_tokens = max(0, int(cached_tokens))
    batch_id = request_metrics.get("scheduler_batch_id")
    batch_size = request_metrics.get("scheduler_batch_size")
    request_output.roll_scheduler_batch_id = (
        None if batch_id is None else int(batch_id)
    )
    request_output.roll_scheduler_batch_size = (
        None if batch_size is None else max(1, int(batch_size))
    )


def _waiting_request_priority(request: Any) -> int:
    """Extract integer scheduling priority attached to a vLLM 0.8.4 V1 Request."""
    direct = getattr(request, "priority", None)
    if direct is not None and int(direct) != 0:
        return int(direct)
    sampling_params = getattr(request, "sampling_params", None)
    extra_args = getattr(sampling_params, "extra_args", None)
    if isinstance(extra_args, dict) and "_roll_priority" in extra_args:
        return int(extra_args["_roll_priority"])
    return 0


def reorder_waiting_queue_by_priority(scheduler: Any) -> None:
    """Stable-sort vLLM 0.8.4 V1 waiting queue by request priority (smaller first)."""
    waiting = getattr(scheduler, "waiting", None)
    if waiting is None or len(waiting) <= 1:
        return
    if not any(_waiting_request_priority(req) != 0 for req in waiting):
        return
    ordered = sorted(waiting, key=_waiting_request_priority)
    waiting.clear()
    waiting.extend(ordered)


def install_request_kv_metrics_patch() -> None:
    """Install the vLLM 0.8.4 V1 measurement hooks once per process."""
    if getattr(Scheduler.schedule, _PATCH_MARKER, False):
        return

    original_schedule = Scheduler.schedule
    original_abort_requests = EngineCore.abort_requests
    original_engine_step = EngineCore.step

    def schedule_with_request_kv_metrics(self, *args, **kwargs):
        reorder_waiting_queue_by_priority(self)
        scheduler_output = original_schedule(self, *args, **kwargs)
        record_scheduled_request_cached_tokens(self, scheduler_output)
        return scheduler_output

    def abort_requests_with_kv_cleanup(self, request_ids):
        result = original_abort_requests(self, request_ids)
        clear_request_cached_tokens(self, request_ids)
        return result

    def engine_step_with_timing(self, *args, **kwargs):
        started = time.perf_counter()
        output = original_engine_step(self, *args, **kwargs)
        record_engine_step_timing(self, time.perf_counter() - started)
        return output

    setattr(schedule_with_request_kv_metrics, _PATCH_MARKER, True)
    Scheduler.schedule = schedule_with_request_kv_metrics
    EngineCore.abort_requests = abort_requests_with_kv_cleanup
    setattr(engine_step_with_timing, _ENGINE_STEP_PATCH_MARKER, True)
    EngineCore.step = engine_step_with_timing
    setattr(EngineCore, _UTILITY_METHOD, pop_request_kv_metrics)
    setattr(EngineCore, POP_ENGINE_TIMING_UTILITY, pop_request_engine_timing)


__all__ = [
    "clear_request_cached_tokens",
    "install_request_kv_metrics_patch",
    "populate_request_cached_tokens",
    "pop_request_kv_metrics",
    "pop_request_cached_tokens",
    "pop_request_engine_timing",
    "record_engine_step_timing",
    "record_scheduled_request_cached_tokens",
    "POP_ENGINE_TIMING_UTILITY",
]
