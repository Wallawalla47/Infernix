from tools.bench.ttft.diagnostics import REQUEST_LOG_SCHEMA_VERSION, _global_runtime_observations


def test_shared_units_and_publication_subsets():
    events = [
        dict(event="throughput", server_instance_id="test", schema_version=REQUEST_LOG_SCHEMA_VERSION,
             host_work=dict(units=dict(prefill=5 + i, prefill_shared=3 - i, control=i),
                            detail_subset_seconds=dict(stats_publication=0.5, stats_publication_wait=0.125,
                                                       stats_publication_copy=0.0625)))
        for i in range(2)
    ]
    host = _global_runtime_observations(events)["host_work"]
    assert host["units"] == dict(prefill=11, prefill_shared=5, control=1)
    assert host["detail_subset_seconds"] == dict(stats_publication=1, stats_publication_wait=0.25,
                                                 stats_publication_copy=0.125)
    del events[0]["host_work"]["units"]["prefill_shared"]
    del events[1]["host_work"]["detail_subset_seconds"]["stats_publication_wait"]
    legacy = _global_runtime_observations(events)["host_work"]
    assert legacy["units"]["prefill_shared"] is None
    assert legacy["detail_subset_seconds"]["stats_publication_wait"] is None
