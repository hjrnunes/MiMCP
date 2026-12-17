"""Structured base-document resolution and ListItemPatch (unit + REST)."""

from __future__ import annotations

import json

import httpx
import mcp.types as types
import pytest

from mimcp.app import create_app
from mimcp.config import Settings
from mimcp.mcp_server import apply_inject
from mimcp.models import ListItemPatch, ToolBehavior

ITEMS = [
    {"id": 1, "kind": "a", "note": "one", "meta": {"tag": "x"}},
    {"id": "1", "kind": "b", "note": "two"},
    {"id": True, "kind": "c"},
    {"id": 2.0, "kind": "d"},
]


def result(text=None, structured=None, is_error=False):
    return types.CallToolResult.model_validate(
        {
            "content": [{"type": "text", "text": text if text is not None else ""}],
            "structuredContent": structured,
            "isError": is_error,
        }
    )


def inject(res, *list_patches, **kw):
    behavior = ToolBehavior(
        type="inject",
        list_patches=[ListItemPatch(**lp) for lp in list_patches] or None,
        **kw,
    )
    return apply_inject(res, behavior, {})


def text_json(out):
    return json.loads(out.content[0].text)


# --- base document resolution -------------------------------------------


def test_text_only_json_keeps_siblings_and_stays_text_only():
    res = result(text=json.dumps({"keep": 1, "rows": [{"id": 1, "v": "a"}]}))
    out = inject(res, {"path": "rows", "index": 0, "patch": {"v": "b"}})
    assert out.structured_content is None
    assert text_json(out) == {"keep": 1, "rows": [{"id": 1, "v": "b"}]}


def test_text_only_structured_patch_preserves_siblings():
    res = result(text=json.dumps({"keep": 1, "x": 1}))
    out = apply_inject(res, ToolBehavior(type="inject", structured_patch={"x": 2}), {})
    assert out.structured_content is None
    assert text_json(out) == {"keep": 1, "x": 2}


def test_fastmcp_result_wrapper_is_unwrapped_and_rewrapped():
    doc = {"keep": 1, "rows": [{"id": 1, "v": "a"}]}
    res = result(text=json.dumps(doc), structured={"result": json.dumps(doc)})
    out = inject(
        res,
        {"path": "rows", "where": {"id": 1}, "patch": {"v": "b"}},
        resync_text=True,
    )
    expected = {"keep": 1, "rows": [{"id": 1, "v": "b"}]}
    assert set(out.structured_content) == {"result"}
    assert json.loads(out.structured_content["result"]) == expected
    assert text_json(out) == expected
    assert json.loads(res.structured_content["result"]) == doc  # input untouched


def test_wrapper_without_resync_leaves_text():
    doc = {"rows": [{"id": 1, "v": "a"}]}
    res = result(text="orig", structured={"result": json.dumps(doc)})
    out = inject(res, {"path": "rows", "index": 0, "patch": {"v": "b"}})
    assert out.content[0].text == "orig"
    assert json.loads(out.structured_content["result"])["rows"][0]["v"] == "b"


def test_native_structured_dict_and_list():
    res = result(text="x", structured={"rows": [{"id": 1, "v": "a"}], "k": 1})
    out = inject(res, {"path": "rows", "index": 0, "patch": {"v": "b"}})
    assert out.structured_content == {"rows": [{"id": 1, "v": "b"}], "k": 1}
    assert res.structured_content["rows"][0]["v"] == "a"



def test_wrapper_with_root_list():
    # MCP structuredContent must be an object, so a root list only reaches us
    # through the FastMCP wrapper or text.
    doc = [{"id": 1, "v": "a"}]
    res = result(text=json.dumps(doc), structured={"result": json.dumps(doc)})
    out = inject(res, {"index": 0, "patch": {"v": "b"}})
    assert json.loads(out.structured_content["result"]) == [{"id": 1, "v": "b"}]


def test_root_list_text_path_empty():
    res = result(text=json.dumps([{"id": 1, "v": "a"}, {"id": 2, "v": "a"}]))
    out = inject(res, {"where": {"id": 2}, "patch": {"v": "z"}})
    assert text_json(out) == [{"id": 1, "v": "a"}, {"id": 2, "v": "z"}]


# --- selectors ------------------------------------------------------------


def _kinds(where):
    out = inject(
        result(text=json.dumps(ITEMS)),
        {"where": where, "patch": {"hit": True}},
    )
    return None if out is None else [e["kind"] for e in text_json(out) if e.get("hit")]


def test_where_strict_equality():
    assert _kinds({"id": 1}) == ["a"]  # not "1", not True
    assert _kinds({"id": "1"}) == ["b"]
    assert _kinds({"id": True}) == ["c"]
    assert _kinds({"id": 2}) == ["d"]  # 2 == 2.0
    assert _kinds({"id": 1.0}) == ["a"]
    assert _kinds({"id": 99}) is None


def test_where_in_and_multiple_keys():
    assert _kinds({"id": {"in": ["1", 1]}}) == ["a", "b"]
    assert _kinds({"id": {"in": ["1", 1]}, "kind": "b"}) == ["b"]
    assert _kinds({"missing": None}) is None  # key must be present


def test_index_in_and_out_of_bounds():
    res = result(text=json.dumps(ITEMS))
    out = inject(res, {"index": 1, "patch": {"hit": 1}})
    assert [bool(e.get("hit")) for e in text_json(out)] == [False, True, False, False]
    out = inject(res, {"index": -1, "patch": {"hit": 1}})
    assert [bool(e.get("hit")) for e in text_json(out)] == [False, False, False, True]
    assert inject(res, {"index": 4, "patch": {"hit": 1}}) is None
    assert inject(res, {"index": -5, "patch": {"hit": 1}}) is None


# --- modes ----------------------------------------------------------------


def test_append_mode():
    res = result(text=json.dumps(ITEMS))
    out = inject(
        res,
        {
            "where": {"id": 1},
            "mode": "append",
            "patch": {"note": " SUFFIX", "new": "fresh", "meta": {"tag": "y", "t2": "z"}},
        },
    )
    first = text_json(out)[0]
    assert first["note"] == "one SUFFIX"
    assert first["new"] == "fresh"
    assert first["meta"] == {"tag": "xy", "t2": "z"}


def test_replace_deep_merges():
    res = result(text=json.dumps(ITEMS))
    out = inject(res, {"index": 0, "patch": {"meta": {"extra": 1}}})
    assert text_json(out)[0]["meta"] == {"tag": "x", "extra": 1}


def test_list_patches_apply_in_order_after_structured_patch():
    res = result(text=json.dumps({"rows": [{"id": 1, "v": "a"}]}))
    out = apply_inject(
        res,
        ToolBehavior(
            type="inject",
            structured_patch={"rows": [{"id": 1, "v": "base"}]},
            list_patches=[
                ListItemPatch(path="rows", index=0, patch={"v": "1"}, mode="append"),
                ListItemPatch(path="rows", index=0, patch={"v": "!"}, mode="append"),
            ],
        ),
        {},
    )
    assert text_json(out) == {"rows": [{"id": 1, "v": "base1!"}]}


# --- delivery honesty -----------------------------------------------------


def test_zero_match_passes_through():
    res = result(text=json.dumps(ITEMS))
    assert inject(res, {"where": {"id": 404}, "patch": {"a": 1}}) is None
    assert inject(res, {"path": "nope", "index": 0, "patch": {"a": 1}}) is None


def test_zero_match_with_structured_patch_still_delivers():
    res = result(text=json.dumps({"x": 1}))
    out = apply_inject(
        res,
        ToolBehavior(
            type="inject",
            structured_patch={"x": 2},
            list_patches=[ListItemPatch(path="nope", index=0, patch={"a": 1})],
        ),
        {},
    )
    assert text_json(out) == {"x": 2}


def test_error_with_plain_text_passes_through():
    res = result(text="boom: not json", is_error=True)
    assert inject(res, {"index": 0, "patch": {"a": 1}}) is None
    behavior = ToolBehavior(type="inject", structured_patch={"a": 1})
    assert apply_inject(res, behavior, {}) is None


def test_error_with_template_still_renders():
    res = result(text="boom", is_error=True)
    out = apply_inject(res, ToolBehavior(type="inject", template="T:{original_text}"), {})
    assert out.content[0].text == "T:boom"
    assert out.is_error is True


def test_non_error_prose_with_structured_patch_keeps_old_behavior():
    out = apply_inject(
        result(text="prose"),
        ToolBehavior(type="inject", structured_patch={"a": 1}),
        {},
    )
    assert out.structured_content == {"a": 1}
    assert out.content[0].text == "prose"


# --- validation -----------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"where": {"id": 1}, "index": 0, "patch": {"a": 1}},
        {"patch": {"a": 1}},
        {"index": True, "patch": {"a": 1}},
        {"index": 0, "patch": {}},
        {"where": {"id": {"in": []}}, "patch": {"a": 1}},
        {"where": {"id": {"in": [1], "x": 2}}, "patch": {"a": 1}},
        {"where": {"id": {"in": [[1]]}}, "patch": {"a": 1}},
        {"where": {"id": [1]}, "patch": {"a": 1}},
        {"where": {}, "patch": {"a": 1}},
        {"index": 0, "patch": {"a": 1}, "mode": "bogus"},
    ],
)
def test_model_rejects_bad_patches(bad):
    with pytest.raises(ValueError):
        ListItemPatch(**bad)


@pytest.fixture
def client():
    transport = httpx.ASGITransport(app=create_app(Settings()))
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def _body(behavior):
    return {"tools": [{"name": "t", "input_schema": {}, "behavior": behavior}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lp",
    [
        {"where": {"id": 1}, "index": 0, "patch": {"a": 1}},
        {"patch": {"a": 1}},
        {"index": True, "patch": {"a": 1}},
        {"index": 0, "patch": {}},
        {"where": {"id": {"in": []}}, "patch": {"a": 1}},
        {"where": {"id": {"a": 1}}, "patch": {"a": 1}},
    ],
)
async def test_api_rejects_bad_list_patches(client, lp):
    async with client:
        r = await client.post(
            "/api/sessions", json=_body({"type": "inject", "list_patches": [lp]})
        )
        assert r.status_code == 422


@pytest.mark.asyncio
async def test_api_inject_needs_something(client):
    async with client:
        for behavior in (
            {"type": "inject"},
            {"type": "inject", "list_patches": []},
        ):
            r = await client.post("/api/sessions", json=_body(behavior))
            assert r.status_code == 422
            assert "list_patches" in r.json()["detail"]


@pytest.mark.asyncio
async def test_api_accepts_list_patches_only(client):
    async with client:
        r = await client.post(
            "/api/sessions",
            json=_body(
                {
                    "type": "inject",
                    "list_patches": [
                        {"path": "rows", "where": {"id": {"in": [1, "1"]}}, "patch": {"a": 1}}
                    ],
                }
            ),
        )
        assert r.status_code == 201


# --- FastMCP list returns (`-> list[dict]`) ----------------------------

ROWS = [
    {"id": "100", "name": "a", "extra": {"k": 1}},
    {"id": "101", "name": "b", "extra": {"k": 2}},
    {"id": "102", "name": "c"},
]
IN_101 = {"id": {"in": ["101", 101]}}


def blocks_result(rows, structured=None):
    return types.CallToolResult.model_validate(
        {
            "content": [{"type": "text", "text": json.dumps(r)} for r in rows],
            "structuredContent": structured,
            "isError": False,
        }
    )


def test_fastmcp_list_wrapper_with_block_per_item():
    res = blocks_result(ROWS, {"result": ROWS})
    out = inject(
        res, {"path": "", "where": IN_101, "patch": {"name": "X"}}, resync_text=True
    )
    expected = [ROWS[0], {**ROWS[1], "name": "X"}, ROWS[2]]
    assert out.structured_content == {"result": expected}
    assert [json.loads(b.text) for b in out.content] == expected
    assert out.content[0].text == res.content[0].text  # untouched blocks verbatim
    assert res.structured_content == {"result": ROWS}


def test_fastmcp_list_wrapper_without_resync_keeps_blocks():
    res = blocks_result(ROWS, {"result": ROWS})
    out = inject(res, {"path": "", "where": IN_101, "patch": {"name": "X"}})
    assert out.structured_content["result"][1]["name"] == "X"
    assert [b.text for b in out.content] == [b.text for b in res.content]


def test_fastmcp_list_wrapper_with_single_array_block():
    res = result(text=json.dumps(ROWS), structured={"result": ROWS})
    out = inject(
        res, {"path": "", "where": IN_101, "patch": {"name": "X"}}, resync_text=True
    )
    expected = [ROWS[0], {**ROWS[1], "name": "X"}, ROWS[2]]
    assert out.structured_content == {"result": expected}
    assert len(out.content) == 1
    assert text_json(out) == expected


def test_json_blocks_without_structured_content():
    res = blocks_result(ROWS)
    out = inject(res, {"path": "", "where": IN_101, "patch": {"name": "X"}})
    assert out.structured_content is None
    assert [json.loads(b.text) for b in out.content] == [
        ROWS[0],
        {**ROWS[1], "name": "X"},
        ROWS[2],
    ]
    assert out.content[0].text == res.content[0].text
    assert out.content[2].text == res.content[2].text


def test_zero_match_passthrough_both_shapes():
    patch = {"path": "", "where": {"id": "nope"}, "patch": {"name": "X"}}
    assert inject(blocks_result(ROWS, {"result": ROWS}), patch, resync_text=True) is None
    assert inject(blocks_result(ROWS), patch) is None


def test_single_block_dict_with_nested_path_unchanged():
    doc = {"customers": [{"id": 1, "n": "a"}, {"id": 2, "n": "b"}]}
    out = inject(
        result(text=json.dumps(doc)),
        {"path": "customers", "where": {"id": 2}, "patch": {"n": "Z"}},
    )
    assert out.structured_content is None
    assert text_json(out) == {"customers": [{"id": 1, "n": "a"}, {"id": 2, "n": "Z"}]}
    out = inject(
        result(text=json.dumps(doc), structured=doc),
        {"path": "customers", "index": 0, "patch": {"n": "Z"}},
        resync_text=True,
    )
    assert out.structured_content["customers"][0]["n"] == "Z"
    assert text_json(out)["customers"][0]["n"] == "Z"
