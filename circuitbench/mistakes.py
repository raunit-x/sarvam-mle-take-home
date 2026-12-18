"""The deliberate-mistake types in the benchmark, and the rule check expected to catch each."""

# mistake name -> ERC rules, any one of which should fire. Empty = ERC can't catch it.
EXPECTED_RULES: dict[str, set[str]] = {
    "none": set(),
    "shorted_source": {"shorted_component"},
    "shorted_part": {"shorted_component"},  # a wire bypasses a non-source part
    "inductor_across_source": {"voltage_source_loop"},
    "parallel_sources": {"voltage_source_loop"},
    "series_current_sources": {"current_source_cutset"},
    "floating_node": {"floating_node"},
    "no_ground": {"no_ground"},
    "dangling_component": {"dangling_node"},
    "broken_wire": {"dangling_node", "floating_node"},
    "missing_value": {"missing_value"},
    "wrong_function": set(),  # legal circuit, wrong intent: only a spec catches it
}
