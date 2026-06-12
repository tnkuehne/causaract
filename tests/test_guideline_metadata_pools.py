from causaract.guideline_metadata.pools import _normalize_mesh_descriptor


def test_normalize_mesh_descriptor_strips_qualifier_and_major_topic_marker() -> None:
    assert _normalize_mesh_descriptor("Heart Failure* / therapy") == "heart failure"
    assert _normalize_mesh_descriptor("Heart Failure") == "heart failure"
